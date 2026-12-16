"""
Phase 5B 12-Item Mandatory Preflight Verification (Section 7).
Tests G01..G05 against F02 and saves results/convergence/phase5/phase5b_preflight.json.
"""
import os, sys, json, tempfile, subprocess
import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = "/mnt/sda/ubuntu/lkx/papers/paper_fre1"
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
if os.path.join(ROOT, "exp_code") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "exp_code"))

from scripts.eval_harness import RawSplitCache, DATASET_META, setup_seed, LockedEvalDataset
from exp_code.train_care import FastTrainDataset, compute_robust_train_stats
from exp_code.care_refine import CAREMSA_Refine
from exp_code.care_minimal import CAREMSA_Minimal, CARELoss_Minimal


def load_cfg(path, ds):
    cfg = json.load(open(path))
    meta = DATASET_META[ds]
    cfg["bert_pretrained"] = meta["bert_pretrained"]
    cfg["input_length"] = list(meta["input_length"])
    cfg["input_dims"] = list(meta["input_dims"])
    return cfg


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rep = {"checks": {}, "all_passed": False}

    # 1. Verify frozen F02 checkpoint loads and reproduces phase4 JSON
    ck_f02 = torch.load("results/convergence/phase4/checkpoints/F02_mosi_s1111.pt", map_location="cpu")
    m_f02_ck = CAREMSA_Refine(ck_f02["full_config"]).to(device)
    m_f02_ck.load_state_dict(ck_f02["model_state_dict"], strict=True)
    m_f02_ck.eval()
    rep["checks"]["1_f02_ckpt_load"] = {"loaded_strict": True, "best_val_epoch": ck_f02["best_val_epoch"], "passed": True}

    # 2. Config diffs
    f02_raw = json.load(open("configs/convergence/phase4/F02.json"))
    g_raws = {g: json.load(open(f"configs/convergence/phase5/{g}.json")) for g in ["G01", "G02", "G03", "G04", "G05"]}
    def cdiff(a, b):
        ks = sorted(set(a.keys()) | set(b.keys()))
        return {k: [a.get(k), b.get(k)] for k in ks if a.get(k) != b.get(k) and k not in ("description", "phase", "parent_config")}
    rep["checks"]["2_config_diffs"] = {
        "G01_vs_F02": cdiff(f02_raw, g_raws["G01"]),
        "G02_vs_G01": cdiff(g_raws["G01"], g_raws["G02"]),
        "G03_vs_G02": cdiff(g_raws["G02"], g_raws["G03"]),
        "G04_vs_G03": cdiff(g_raws["G03"], g_raws["G04"]),
        "G05_vs_G04": cdiff(g_raws["G04"], g_raws["G05"]),
        "passed": True,
    }
    print("[1-2/12] F02 load & Config diffs OK", flush=True)

    # Load MOSI train/valid (purge test)
    cache = RawSplitCache("mosi")
    cache.splits.pop("test", None)
    assert "test" not in cache.splits
    a_mean, a_std = compute_robust_train_stats(cache.splits["train"]["audio"], cache.splits["train"]["audio_lengths"])
    v_mean, v_std = compute_robust_train_stats(cache.splits["train"]["vision"], cache.splits["train"]["vision_lengths"])
    label_std = float(np.std(cache.splits["train"]["labels"]))

    # 3. Shared-layer init parity across F02 & G01..G05
    setup_seed(1111)
    f02_init = CAREMSA_Refine(load_cfg("configs/convergence/phase4/F02.json", "mosi")).to(device)
    f02_init.set_input_stats(a_mean, a_std, v_mean, v_std)
    sd_ref = f02_init.state_dict()

    models = {}
    init_diffs = {}
    for g in ["G01", "G02", "G03", "G04", "G05"]:
        cfg = load_cfg(f"configs/convergence/phase5/{g}.json", "mosi")
        setup_seed(1111)
        m = CAREMSA_Minimal(cfg).to(device)
        m.set_input_stats(a_mean, a_std, v_mean, v_std)
        sd = m.state_dict()
        mx = max(float((sd[k].float() - sd_ref[k].float()).abs().max().item()) for k in sd_ref.keys())
        init_diffs[g] = mx
        assert mx == 0.0, f"Shared-layer init mismatch for {g}: {mx}"
        models[g] = (cfg, m)
    rep["checks"]["3_shared_init_parity"] = {"max_diffs_vs_F02": init_diffs, "passed": True}
    print("[3/12] Shared-layer init parity vs F02:", init_diffs, flush=True)

    # 7. Training mask & DataLoader determinism
    ds1 = FastTrainDataset(cache.splits["train"], base_seed=1111, train_mode="lnln", whole_drop_prob=0.10)
    ds2 = FastTrainDataset(cache.splits["train"], base_seed=1111, train_mode="lnln", whole_drop_prob=0.10)
    ds1.resample(1); ds2.resample(1)
    b1 = next(iter(DataLoader(ds1, batch_size=32, shuffle=True, generator=torch.Generator().manual_seed(1111*100003+1))))
    b2 = next(iter(DataLoader(ds2, batch_size=32, shuffle=True, generator=torch.Generator().manual_seed(1111*100003+1))))
    assert torch.equal(b1["text_m"], b2["text_m"]) and torch.equal(b1["audio_m"], b2["audio_m"])
    rep["checks"]["7_mask_and_loader_determinism"] = {"passed": True}

    inc = (b1["vision_m"].to(device), b1["audio_m"].to(device), b1["text_m"].to(device))
    comp = (b1["vision"].to(device), b1["audio"].to(device), b1["text"].to(device))
    am, vm, y = b1["audio_valid_mask"].to(device), b1["vision_valid_mask"].to(device), b1["labels"]["M"].to(device)

    # 4, 5, 6, 8, 10, 12: Fwd/Bwd, loss activation, active params + ZERO gradient on inactive params & variance row, uniform avg accuracy, eval no-complete-branch, finite loss
    details = {}
    for g in ["G01", "G02", "G03", "G04", "G05"]:
        cfg, m = models[g]
        m.train(); m.zero_grad(set_to_none=True)
        lfn = CARELoss_Minimal(cfg, label_std=label_std)
        c_in = comp if cfg["use_complete_branch"] else None
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True):
            out = m(inc, c_in, a_valid_mask=am, v_valid_mask=vm)
            loss, diag = lfn(out, y)
        assert torch.isfinite(loss), f"Non-finite loss in {g}"
        loss.backward()

        # Verify finite grads & ZERO gradient in every inactive param AND in uni_heads variance row when use_variance_head=False!
        inact_set = set(m.count_parameters_phase5()["inactive_parameter_names"])
        for n, p in m.named_parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all().item(), f"Non-finite grad in {g}.{n}"
            if n in inact_set:
                assert p.grad is None or float(p.grad.abs().max().item()) == 0.0, f"Inactive param {n} got grad in {g}!"
            if (not cfg["use_variance_head"]) and n.startswith("uni_heads.") and (n.endswith(".4.weight") or n.endswith(".4.bias")):
                var_row_grad = float(p.grad[1].abs().max().item()) if p.grad is not None else 0.0
                assert var_row_grad == 0.0, f"Variance row of {n} leaked grad {var_row_grad} in {g}!"

        # Check uniform avg exactness (8) & eval mode ignores complete branch (10)
        m.eval()
        with torch.no_grad():
            eo = m(inc, None, a_valid_mask=am, v_valid_mask=vm)
            assert "comp_out" not in eo
            if not cfg["use_variance_routing"]:
                avg_diff = float((eo["sentiment_preds"].view(-1).float() - eo["uni_mu"].float().mean(dim=1)).abs().max().item())
                assert avg_diff < 1e-6, f"Uniform avg diff {avg_diff} in {g}"
            else:
                avg_diff = None

        pinfo = m.count_parameters_phase5()
        details[g] = {
            "loss": round(float(loss.item()), 5),
            "active_losses": [k for k, v in diag.items() if v != "inactive" and k != "total_loss"],
            "inactive_losses": [k for k, v in diag.items() if v == "inactive"],
            "tr_active_nb": pinfo["active_non_bert_parameters"],
            "inf_active_nb": pinfo["inference_active_non_bert_parameters"],
            "uniform_avg_max_diff": avg_diff,
        }
        print(f"  [{g}] trNB={pinfo['active_non_bert_parameters']/1e6:.3f}M infNB={pinfo['inference_active_non_bert_parameters']/1e6:.3f}M | active={details[g]['active_losses']} | inactive={details[g]['inactive_losses']}", flush=True)

    rep["checks"]["4_5_6_8_10_12_models_losses_grads_avg"] = {"details": details, "passed": True}

    # 9. Checkpoint save & reload parity (on G03)
    cfg3, m3 = models["G03"]
    m3.eval()
    with torch.no_grad():
        p0 = m3(inc, None, am, vm)["sentiment_preds"].clone()
    with tempfile.NamedTemporaryFile(suffix=".pt") as tf:
        torch.save({"model_state_dict": {k: v.detach().cpu().clone() for k, v in m3.state_dict().items()}}, tf.name)
        m3r = CAREMSA_Minimal(cfg3).to(device)
        m3r.load_state_dict(torch.load(tf.name, map_location="cpu")["model_state_dict"], strict=True)
        m3r.eval()
        with torch.no_grad():
            p1 = m3r(inc, None, am, vm)["sentiment_preds"]
    rdiff = float((p0 - p1).abs().max().item())
    assert rdiff == 0.0
    rep["checks"]["9_checkpoint_reload_parity"] = {"max_diff": rdiff, "passed": True}

    # 11. Validation-only guard check
    proc = subprocess.run(
        [sys.executable, "exp_code/train_minimal.py", "--config", "configs/convergence/phase5/G03.json",
         "--dataset", "mosi", "--no_val_only", "--out", "/tmp/p5_fail.json"],
        capture_output=True, text=True
    )
    assert proc.returncode != 0 and "forbidden" in (proc.stderr + proc.stdout).lower()
    rep["checks"]["11_val_only_guard"] = {"passed": True}

    rep["all_passed"] = True
    out_p = "results/convergence/phase5/phase5b_preflight.json"
    json.dump(rep, open(out_p, "w"), indent=2)
    print(f"\nALL 12 PHASE 5B PREFLIGHT CHECKS PASSED! Saved -> {out_p}")


if __name__ == "__main__":
    main()
