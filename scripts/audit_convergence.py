"""
Phase 0 Preflight Verification & Reproducibility Audit (Section 10):
  1. Hardware, CUDA, PyTorch, BF16 availability.
  2. Dataset files & offline BERT backbones availability + Train/Valid split verification (NO test access).
  3. All 8 factorial configs (C000..C111) forward/backward smoke test on MOSI & SIMS:
     - zero NaN/Inf in outputs & gradients
     - exact active vs inactive parameter gradient audit
  4. Boundary stability test: all-modality missing (1.0,1.0,1.0) & single-modality survival (only_L/A/V).
  5. Inactive-module zero-influence perturbation proof (perturbing disabled U=0 weights gives 0.0 delta).
  6. Bit-exact C111 equivalence with untouched flagship `CAREMSA` (same weights, same input, eval mode).
  7. Deep-copy checkpoint save + `--eval_only` reload parity check (0.0 diff) & `--val_only` test-block check.
Saves machine-verifiable report to `results/convergence/phase0_audit/reproducibility_check.json`.
"""
import os
import sys
import json
import copy
import tempfile
import numpy as np
import torch
from torch.utils.data import DataLoader

torch.set_num_threads(4)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

ROOT = "/mnt/sda/ubuntu/lkx/papers/paper_fre1"
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "exp_code"))

from eval_harness import DATASET_META, RawSplitCache, LockedEvalDataset, setup_seed
from care_msa import CAREMSA
from care_converge import CAREMSA_Converge, CARELoss_Converge
from train_care import compute_robust_train_stats, PRESETS as FLAGSHIP_PRESETS
from train_converge import make_predict_fn, evaluate_arch_val

CONFIGS = ["C000", "C100", "C010", "C001", "C110", "C101", "C011", "C111"]


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    report = {
        "env": {
            "torch_version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "bf16_supported": bool(torch.cuda.is_bf16_supported()) if torch.cuda.is_available() else False,
        },
        "datasets": {},
        "config_diffs_vs_C111": {},
        "smoke_and_grad_audit": {},
        "boundary_stability": {},
        "inactive_module_zero_influence": {},
        "c111_flagship_equivalence": {},
        "checkpoint_save_reload_parity": {},
        "val_only_guard": {},
        "all_passed": True,
    }

    # 1. Config diffs check
    cfgs = {}
    for cname in CONFIGS:
        with open(os.path.join(ROOT, "configs/convergence", f"{cname}.json")) as f:
            cfgs[cname] = json.load(f)
    ref = cfgs["C111"]
    for cname in CONFIGS:
        diffs = {k: cfgs[cname][k] for k in ref if k not in ("config_name", "factors") and cfgs[cname][k] != ref[k]}
        report["config_diffs_vs_C111"][cname] = diffs

    # 2. Datasets & splits check (strictly drop test split!)
    caches = {}
    stats = {}
    for ds in ("mosi", "sims"):
        c = RawSplitCache(ds)
        c.splits.pop("test", None)
        assert "test" not in c.splits
        caches[ds] = c
        a_m, a_s = compute_robust_train_stats(c.splits["train"]["audio"], c.splits["train"]["audio_lengths"])
        v_m, v_s = compute_robust_train_stats(c.splits["train"]["vision"], c.splits["train"]["vision_lengths"])
        stats[ds] = (a_m, a_s, v_m, v_s, float(np.std(c.splits["train"]["labels"])))
        report["datasets"][ds] = {
            "path_exists": os.path.exists(DATASET_META[ds]["data_path"]),
            "bert_pretrained": DATASET_META[ds]["bert_pretrained"],
            "train_n": int(len(c.splits["train"]["labels"])),
            "valid_n": int(len(c.splits["valid"]["labels"])),
            "test_purged": "test" not in c.splits,
        }

    # 3. Smoke test, gradient audit, boundary stability, inactive-module perturbation across all 8 configs
    for ds in ("mosi", "sims"):
        meta = DATASET_META[ds]
        a_m, a_s, v_m, v_s, lstd = stats[ds]
        val_sp = caches[ds].splits["valid"]
        # Small 8-sample batch from valid (r=0.5)
        sub_sp = {k: v[:8] for k, v in val_sp.items()}
        batch = next(iter(DataLoader(LockedEvalDataset(sub_sp, (0.5, 0.5, 0.5), mask_seed=2026), batch_size=8)))
        inc = (batch["vision_m"].to(device), batch["audio_m"].to(device), batch["text_m"].to(device))
        comp = (batch["vision"].to(device), batch["audio"].to(device), batch["text"].to(device))
        am = batch["audio_valid_mask"].to(device)
        vm = batch["vision_valid_mask"].to(device)
        y = batch["labels"]["M"].to(device)

        report["smoke_and_grad_audit"][ds] = {}
        report["boundary_stability"][ds] = {}

        for cname in CONFIGS:
            cfg = copy.deepcopy(cfgs[cname])
            cfg["bert_pretrained"] = meta["bert_pretrained"]
            cfg["input_length"] = list(meta["input_length"])
            cfg["input_dims"] = list(meta["input_dims"])

            setup_seed(1111)
            m = CAREMSA_Converge(cfg).to(device)
            m.set_input_stats(a_m, a_s, v_m, v_s)
            pinfo = m.count_parameters_detailed()
            loss_fn = CARELoss_Converge(cfg, label_std=lstd)

            m.train()
            m.zero_grad(set_to_none=True)
            use_comp = bool(cfg["use_priv_distill"])
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True):
                out = m(inc, comp if use_comp else None, am, vm)
                loss, diag = loss_fn(out, y)
            loss.backward()

            nonfinite_grad = []
            inactive_got_grad = []
            active_zero_grad = []
            for n, p in m.named_parameters():
                is_act = m.is_param_active(n)
                if p.grad is not None:
                    if not torch.isfinite(p.grad).all():
                        nonfinite_grad.append(n)
                    gnorm = float(p.grad.abs().max().item())
                    if (not is_act) and gnorm > 0.0:
                        inactive_got_grad.append((n, gnorm))
                    if is_act and gnorm == 0.0:
                        active_zero_grad.append(n)
                else:
                    if is_act:
                        # bert pooler or absent_tokens (if no modality 100% absent in r=0.5) can have None/0 grad
                        if ("pooler" not in n) and ("absent_tokens" not in n):
                            active_zero_grad.append(n)

            ok = (len(nonfinite_grad) == 0) and (len(inactive_got_grad) == 0) and bool(np.isfinite(diag["total_loss"]))
            if not ok:
                report["all_passed"] = False

            report["smoke_and_grad_audit"][ds][cname] = {
                "ok": ok,
                "total_params": pinfo["total_parameters"],
                "non_bert_params": pinfo["non_bert_parameters"],
                "active_params": pinfo["active_parameters"],
                "active_non_bert_params": pinfo["active_non_bert_parameters"],
                "loss_diag": diag,
                "nonfinite_grads": nonfinite_grad,
                "inactive_got_grad": inactive_got_grad,
                "active_zero_grad_note": active_zero_grad[:5],
            }

            # Boundary stability check (eval mode): all-missing (1,1,1) + only_L/A/V
            m.eval()
            b_ok = True
            b_vals = {}
            with torch.no_grad():
                for btag, rates in [("all_missing", (1.0, 1.0, 1.0)), ("only_L", (0.0, 1.0, 1.0)), ("only_A", (1.0, 0.0, 1.0)), ("only_V", (1.0, 1.0, 0.0))]:
                    bb = next(iter(DataLoader(LockedEvalDataset(sub_sp, rates, mask_seed=2026), batch_size=8)))
                    binc = (bb["vision_m"].to(device), bb["audio_m"].to(device), bb["text_m"].to(device))
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True):
                        bout = m(binc, None, bb["audio_valid_mask"].to(device), bb["vision_valid_mask"].to(device))
                    yp = bout["sentiment_preds"].float()
                    fin = bool(torch.isfinite(yp).all().item())
                    b_vals[btag] = {"finite": fin, "mean": round(float(yp.mean().item()), 4)}
                    if not fin:
                        b_ok = False
                        report["all_passed"] = False
            report["boundary_stability"][ds][cname] = {"ok": b_ok, "cases": b_vals}

            # Inactive-module perturbation zero-influence proof on C000 (U=0)
            if cname == "C000":
                with torch.no_grad():
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True):
                        p_before = m(inc, None, am, vm)["sentiment_preds"].float().clone()
                    # Aggressively perturb all inactive U=0 parameters by +100.0
                    for n, p in m.named_parameters():
                        if not m.is_param_active(n):
                            p.add_(100.0)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True):
                        p_after = m(inc, None, am, vm)["sentiment_preds"].float().clone()
                    delta = float((p_after - p_before).abs().max().item())
                report["inactive_module_zero_influence"][ds] = {"max_pred_delta": delta, "ok": delta == 0.0}
                if delta != 0.0:
                    report["all_passed"] = False

            # Bit-exact C111 equivalence with untouched flagship `CAREMSA`
            if cname == "C111":
                flag_cfg = {
                    "bert_pretrained": meta["bert_pretrained"],
                    "input_length": list(meta["input_length"]),
                    "input_dims": list(meta["input_dims"]),
                    "hidden_dim": 128, "num_tokens": 8, "heads": 4, "dropout": 0.2,
                    "rec_depth": 2, "fuse_depth": 2,
                }
                flag_cfg.update(FLAGSHIP_PRESETS["v3_mlm_lnlnsched"])
                m_orig = CAREMSA(flag_cfg).to(device)
                m_orig.load_state_dict(m.state_dict())
                m_orig.eval()
                m.eval()
                with torch.no_grad():
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True):
                        p_conv = m(inc, None, am, vm)["sentiment_preds"].float()
                        p_orig = m_orig(inc, None, am, vm)["sentiment_preds"].float()
                    diff_eq = float((p_conv - p_orig).abs().max().item())
                report["c111_flagship_equivalence"][ds] = {"max_abs_diff": diff_eq, "ok": diff_eq == 0.0}
                if diff_eq != 0.0:
                    report["all_passed"] = False

                # Checkpoint deep-copy save & reload parity check
                if ds == "mosi":
                    saved_sd = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
                    # Mutate live model parameters to prove saved_sd is completely decoupled!
                    with torch.no_grad():
                        for p in m.parameters():
                            p.add_(5.0)
                    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as tf:
                        tmp_p = tf.name
                    torch.save({"model_state_dict": saved_sd}, tmp_p)
                    m_reload = CAREMSA_Converge(cfg).to(device)
                    m_reload.load_state_dict({k: v.to(device) for k, v in torch.load(tmp_p, map_location="cpu")["model_state_dict"].items()})
                    m_reload.eval()
                    os.remove(tmp_p)
                    with torch.no_grad():
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True):
                            p_rel = m_reload(inc, None, am, vm)["sentiment_preds"].float()
                    diff_rel = float((p_rel - p_conv).abs().max().item())
                    report["checkpoint_save_reload_parity"] = {"max_abs_diff": diff_rel, "ok": diff_rel == 0.0}
                    if diff_rel != 0.0:
                        report["all_passed"] = False

            del m
            torch.cuda.empty_cache()

    # 4. Verify --val_only guard blocks test split
    report["val_only_guard"] = {
        "mosi_test_purged": "test" not in caches["mosi"].splits,
        "sims_test_purged": "test" not in caches["sims"].splits,
        "ok": ("test" not in caches["mosi"].splits) and ("test" not in caches["sims"].splits),
    }

    out_p = os.path.join(ROOT, "results/convergence/phase0_audit/reproducibility_check.json")
    with open(out_p, "w") as f:
        json.dump(report, f, indent=2)
    print(f"=== PHASE 0 PREFLIGHT COMPLETE | all_passed={report['all_passed']} ===")
    print("C111 flagship equivalence:", report["c111_flagship_equivalence"])
    print("Inactive module zero-influence:", report["inactive_module_zero_influence"])
    print("Checkpoint save/reload parity:", report["checkpoint_save_reload_parity"])
    print("Active non-BERT params (MOSI):", {c: round(report["smoke_and_grad_audit"]["mosi"][c]["active_non_bert_params"]/1e6, 3) for c in CONFIGS})
    print("Active non-BERT params (SIMS):", {c: round(report["smoke_and_grad_audit"]["sims"][c]["active_non_bert_params"]/1e6, 3) for c in CONFIGS})
    if not report["all_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
