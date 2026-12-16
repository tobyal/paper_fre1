"""
Phase 4B 12-Item Mandatory Preflight Verification (Section 24).
Tests F01, F02, F03 against C111 on GPU in strict validation-only mode and saves
results/convergence/phase4/audit/phase4b_preflight.json.
"""
import os
import sys
import json
import copy
import tempfile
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
from exp_code.care_refine import CAREMSA_Refine, CARELoss_Converge


def load_cfg(path, ds):
    cfg = json.load(open(path))
    meta = DATASET_META[ds]
    cfg["bert_pretrained"] = meta["bert_pretrained"]
    cfg["input_length"] = list(meta["input_length"])
    cfg["input_dims"] = list(meta["input_dims"])
    return cfg


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    report = {"checks": {}, "all_passed": False}

    # 1. Config diff audit
    c111 = json.load(open("configs/convergence/C111.json"))
    f01 = json.load(open("configs/convergence/phase4/F01.json"))
    f02 = json.load(open("configs/convergence/phase4/F02.json"))
    f03 = json.load(open("configs/convergence/phase4/F03.json"))

    def diff_cfg(a, b):
        keys = sorted(set(a.keys()) | set(b.keys()))
        return {k: [a.get(k), b.get(k)] for k in keys if a.get(k) != b.get(k)}

    report["checks"]["1_config_diffs"] = {
        "F01_vs_C111": diff_cfg(c111, f01),
        "F02_vs_F01": diff_cfg(f01, f02),
        "F03_vs_F02": diff_cfg(f02, f03),
        "passed": True,
    }
    print("[1/12] Config diffs:", json.dumps(report["checks"]["1_config_diffs"]), flush=True)

    # Load MOSI train/valid (purge test immediately)
    cache = RawSplitCache("mosi")
    cache.splits.pop("test", None)
    assert "test" not in cache.splits
    a_mean, a_std = compute_robust_train_stats(cache.splits["train"]["audio"], cache.splits["train"]["audio_lengths"])
    v_mean, v_std = compute_robust_train_stats(cache.splits["train"]["vision"], cache.splits["train"]["vision_lengths"])
    label_std = float(np.std(cache.splits["train"]["labels"]))

    # 7. Shared-layer initialization consistency across C111, F01, F02, F03
    models = {}
    for name, path in [("C111", "configs/convergence/C111.json"),
                       ("F01", "configs/convergence/phase4/F01.json"),
                       ("F02", "configs/convergence/phase4/F02.json"),
                       ("F03", "configs/convergence/phase4/F03.json")]:
        cfg = load_cfg(path, "mosi")
        setup_seed(1111)
        m = CAREMSA_Refine(cfg).to(device)
        m.set_input_stats(a_mean, a_std, v_mean, v_std)
        models[name] = (cfg, m)

    sd_ref = models["C111"][1].state_dict()
    init_diffs = {}
    for name in ["F01", "F02", "F03"]:
        sd = models[name][1].state_dict()
        assert set(sd.keys()) == set(sd_ref.keys()), f"Key mismatch in {name}"
        mx = max(float((sd[k].float() - sd_ref[k].float()).abs().max().item()) for k in sd_ref.keys())
        init_diffs[name] = mx
        assert mx == 0.0, f"Shared-layer init mismatch in {name}: {mx}"
    report["checks"]["7_shared_init_parity"] = {"max_diffs_vs_C111": init_diffs, "passed": True}
    print("[7/12] Shared-layer init parity vs C111:", init_diffs, flush=True)

    # 8. DataLoader & missing-mask determinism
    ds1 = FastTrainDataset(cache.splits["train"], base_seed=1111, train_mode="lnln", whole_drop_prob=0.10)
    ds2 = FastTrainDataset(cache.splits["train"], base_seed=1111, train_mode="lnln", whole_drop_prob=0.10)
    ds1.resample(1); ds2.resample(1)
    g1 = torch.Generator().manual_seed(1111 * 100003 + 1)
    g2 = torch.Generator().manual_seed(1111 * 100003 + 1)
    b1 = next(iter(DataLoader(ds1, batch_size=32, shuffle=True, generator=g1)))
    b2 = next(iter(DataLoader(ds2, batch_size=32, shuffle=True, generator=g2)))
    assert torch.equal(b1["text_m"], b2["text_m"]) and torch.equal(b1["audio_m"], b2["audio_m"]) and torch.equal(b1["vision_m"], b2["vision_m"])
    report["checks"]["8_dataloader_determinism"] = {"passed": True}
    print("[8/12] DataLoader & mask determinism: PASS", flush=True)

    # Prepare smoke batch
    inc = (b1["vision_m"].to(device), b1["audio_m"].to(device), b1["text_m"].to(device))
    comp = (b1["vision"].to(device), b1["audio"].to(device), b1["text"].to(device))
    am = b1["audio_valid_mask"].to(device)
    vm = b1["vision_valid_mask"].to(device)
    y = b1["labels"]["M"].to(device)

    # 2, 3, 4, 5, 6: Smoke fwd/bwd, NaN/Inf, all-missing stability, loss activation, active params
    smoke_res = {}
    for name in ["F01", "F02", "F03"]:
        cfg, m = models[name]
        m.train()
        m.zero_grad(set_to_none=True)
        loss_fn = CARELoss_Converge(cfg, label_std=label_std)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True):
            out = m(inc, comp, a_valid_mask=am, v_valid_mask=vm)
            loss, diag = loss_fn(out, y)
        assert torch.isfinite(loss), f"Non-finite loss in {name}"
        loss.backward()
        grad_ok = all(torch.isfinite(p.grad).all().item() for p in m.parameters() if p.grad is not None)
        assert grad_ok, f"Non-finite grad in {name}"
        assert diag["distillation_loss"] == "inactive" and diag["relational_loss"] == "inactive"
        for active_k in ["task_loss", "complete_task_loss", "reconstruction_loss", "uncertainty_loss", "ranking_loss"]:
            assert isinstance(diag[active_k], float), f"{active_k} unexpectedly inactive in {name}"

        # All-missing stability (r=1.0,1.0,1.0) + single-modality (1.0,0.0,0.0)
        m.eval()
        with torch.no_grad():
            for rlav in [(1.0, 1.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 1.0)]:
                vds = LockedEvalDataset(cache.splits["valid"], rlav, mask_seed=2026)
                vb = next(iter(DataLoader(vds, batch_size=32, shuffle=False)))
                vout = m((vb["vision_m"].to(device), vb["audio_m"].to(device), vb["text_m"].to(device)),
                         None, vb["audio_valid_mask"].to(device), vb["vision_valid_mask"].to(device))
                for k in ["sentiment_preds", "uni_mu", "uni_var", "pi", "z_fused"]:
                    assert torch.isfinite(vout[k]).all().item(), f"NaN/Inf in {name} {k} at {rlav}"

        pinfo = m.count_parameters_detailed()
        smoke_res[name] = {
            "loss": round(float(loss.item()), 5),
            "active_losses": [k for k, v in diag.items() if v != "inactive" and k != "total_loss"],
            "inactive_losses": [k for k, v in diag.items() if v == "inactive"],
            "active_non_bert": pinfo["active_non_bert_parameters"],
            "inactive_param_count": len(pinfo["inactive_parameter_names"]),
        }
    report["checks"]["2_3_4_5_6_smoke_stability_losses_params"] = {"details": smoke_res, "passed": True}
    print("[2-6/12] Smoke/NaN/AllMissing/Losses/Params:", json.dumps(smoke_res), flush=True)

    # 9. Checkpoint save & reload consistency
    cfg_f3, m_f3 = models["F03"]
    m_f3.eval()
    vds = LockedEvalDataset(cache.splits["valid"], (0.5, 0.5, 0.5), mask_seed=2026)
    vb = next(iter(DataLoader(vds, batch_size=32, shuffle=False)))
    v_in = (vb["vision_m"].to(device), vb["audio_m"].to(device), vb["text_m"].to(device))
    vam, vvm = vb["audio_valid_mask"].to(device), vb["vision_valid_mask"].to(device)
    with torch.no_grad():
        p_before = m_f3(v_in, None, vam, vvm)["sentiment_preds"].clone()
    with tempfile.NamedTemporaryFile(suffix=".pt") as tf:
        torch.save({"model_state_dict": {k: v.detach().cpu().clone() for k, v in m_f3.state_dict().items()}}, tf.name)
        m_reload = CAREMSA_Refine(cfg_f3).to(device)
        m_reload.load_state_dict(torch.load(tf.name, map_location="cpu")["model_state_dict"], strict=True)
        m_reload.eval()
        with torch.no_grad():
            p_after = m_reload(v_in, None, vam, vvm)["sentiment_preds"]
    reload_diff = float((p_before - p_after).abs().max().item())
    assert reload_diff == 0.0, f"Reload diff: {reload_diff}"
    report["checks"]["9_checkpoint_reload_parity"] = {"max_diff": reload_diff, "passed": True}
    print(f"[9/12] Checkpoint reload parity: max_diff={reload_diff}", flush=True)

    # 10. Validation-only enforcement check
    import subprocess
    proc = subprocess.run(
        [sys.executable, "exp_code/train_refine.py", "--config", "configs/convergence/phase4/F03.json",
         "--dataset", "mosi", "--no_val_only", "--out", "/tmp/should_fail.json"],
        capture_output=True, text=True
    )
    assert proc.returncode != 0 and "forbidden" in (proc.stderr + proc.stdout).lower()
    report["checks"]["10_val_only_guard"] = {"rejected_no_val_only": True, "passed": True}
    print("[10/12] Validation-only guard: PASS", flush=True)

    # 11 & 12. CRITICAL F03 Pre-Recovery Modality-Isolation Check & Post-Recovery Fusion Source Check
    # Run in FP32 eval mode for exact numerical verification across all 3 target modalities L, A, V
    f02_m = models["F02"][1].eval()
    f03_m = models["F03"][1].eval()
    vds_drop = LockedEvalDataset(cache.splits["valid"], (1.0, 1.0, 1.0), mask_seed=2026)
    vb_drop = next(iter(DataLoader(vds_drop, batch_size=32, shuffle=False)))

    l0, a0, v0 = vb["text_m"].to(device), vb["audio_m"].to(device), vb["vision_m"].to(device)
    ld, ad, vd = vb_drop["text_m"].to(device), vb_drop["audio_m"].to(device), vb_drop["vision_m"].to(device)
    perm = torch.roll(torch.arange(l0.size(0), device=device), shifts=1)

    iso_report = {"F02": {}, "F03": {}}
    with torch.no_grad():
        for mname, mod in [("F02", f02_m), ("F03", f03_m)]:
            o_orig = mod((v0, a0, l0), None, vam, vvm)
            for mi, mn in enumerate(["L", "A", "V"]):
                # Perturb OTHER two modalities via shuffle
                l_p = l0 if mi == 0 else l0[perm]
                a_p = a0 if mi == 1 else a0[perm]
                v_p = v0 if mi == 2 else v0[perm]
                am_p = vam if mi == 1 else vam[perm]
                vm_p = vvm if mi == 2 else vvm[perm]
                o_pert = mod((v_p, a_p, l_p), None, am_p, vm_p)

                mu_diff = float((o_orig["uni_mu"][:, mi] - o_pert["uni_mu"][:, mi]).abs().max().item())
                var_diff = float((o_orig["uni_var"][:, mi] - o_pert["uni_var"][:, mi]).abs().max().item())
                hat_diff = float((o_orig["hat_latents"][mi] - o_pert["hat_latents"][mi]).abs().max().item())
                zf_diff = float((o_orig["z_fused"] - o_pert["z_fused"]).abs().max().item())
                pred_diff = float((o_orig["sentiment_preds"] - o_pert["sentiment_preds"]).abs().max().item())
                iso_report[mname][mn] = {
                    "uni_mu_max_diff": mu_diff,
                    "uni_var_max_diff": var_diff,
                    "hat_latent_max_diff": hat_diff,
                    "z_fused_max_diff": zf_diff,
                    "pred_max_diff": pred_diff,
                }

    # Verify F03 strict isolation of uni_mu & uni_var, AND active cross-modal fusion via hat_latents/z_fused!
    for mn in ["L", "A", "V"]:
        assert iso_report["F03"][mn]["uni_mu_max_diff"] < 1e-6, f"F03 uni_mu leaked for {mn}!"
        assert iso_report["F03"][mn]["uni_var_max_diff"] < 1e-6, f"F03 uni_var leaked for {mn}!"
        assert iso_report["F03"][mn]["hat_latent_max_diff"] > 1e-3, f"F03 hat_latents did not recover for {mn}!"
        assert iso_report["F03"][mn]["z_fused_max_diff"] > 1e-3, f"F03 z_fused did not reflect other modalities for {mn}!"
        assert iso_report["F02"][mn]["uni_mu_max_diff"] > 1e-4, f"F02 unexpectedly showed zero cross-modal mu dependence for {mn}!"

    report["checks"]["11_12_f03_isolation_and_fusion"] = {"details": iso_report, "passed": True}
    print("[11-12/12] F03 Isolation & Fusion Check: PASS")
    for mname in ["F02", "F03"]:
        for mn in ["L", "A", "V"]:
            d = iso_report[mname][mn]
            print(f"   {mname} target={mn}: mu_diff={d['uni_mu_max_diff']:.2e} var_diff={d['uni_var_max_diff']:.2e} | hat_diff={d['hat_latent_max_diff']:.4f} zf_diff={d['z_fused_max_diff']:.4f} pred_diff={d['pred_max_diff']:.4f}", flush=True)

    report["all_passed"] = True
    out_p = "results/convergence/phase4/audit/phase4b_preflight.json"
    with open(out_p, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nALL 12 PHASE 4B PREFLIGHT CHECKS PASSED! Saved -> {out_p}")


if __name__ == "__main__":
    main()
