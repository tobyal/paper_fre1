"""
Phase 4A Audit #4: Validation Scale-Aware Noise Diagnostic (Strictly Validation-Only).
- Uses ONLY training-split robust feature std (`a_std`, `v_std` from `compute_robust_train_stats`,
  identical to the model's `use_input_norm` buffers).
- Injects Gaussian noise PRE-normalization scaled by `sigma * feat_std` STRICTLY on actually observed
  audio/vision positions (`obs_a == True` / `obs_v == True`), keeping unobserved/padded frames exact 0.0.
- Explicitly asserts `obs_a_after == obs_a_before` and `obs_v_after == obs_v_before` on every batch!
- Evaluates sigma in [0.0, 0.1, 0.3, 0.5, 1.0] at fixed missing rate r=0.5 (mask_seeds=[2026, 2027])
  across 3 noise modes (Audio-only, Vision-only, Audio+Vision) on C000, P2A_C100_plain, C111, P2B_C011_comp_rec.
"""
import os
import sys
import csv
import json
import time
import numpy as np
from scipy import stats
import torch
from torch.utils.data import DataLoader

ROOT = "/mnt/sda/ubuntu/lkx/papers/paper_fre1"
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scripts.eval_harness import RawSplitCache, LockedEvalDataset
from exp_code.care_converge import CAREMSA_Converge
from exp_code.train_converge import compute_robust_train_stats

OUT_DIR = os.path.join(ROOT, "results/convergence/phase4/noise")
CKPT_DIR = os.path.join(ROOT, "results/convergence/checkpoints")
os.makedirs(OUT_DIR, exist_ok=True)

MODELS = ["C000", "P2A_C100_plain", "C111", "P2B_C011_comp_rec"]
UNC_MODELS = {"C111", "P2B_C011_comp_rec"}
SEEDS = [1111, 1112, 1113, 1114, 1115]
SIGMAS = [0.0, 0.1, 0.3, 0.5, 1.0]
MODES = ["Audio-only", "Vision-only", "Audio+Vision"]
MASK_SEEDS = [2026, 2027]
FIXED_R = 0.5


@torch.no_grad()
def eval_scale_aware_noise(model, valid_split, a_std_t, v_std_t, mode, sigma, mask_seed, device, batch_size=64):
    ds = LockedEvalDataset(valid_split, (FIXED_R, FIXED_R, FIXED_R), mask_seed=mask_seed, noise_std=0.0)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    g_cpu = torch.Generator()
    g_cpu.manual_seed(mask_seed * 10007 + int(round(sigma * 100)) * 31 + MODES.index(mode))

    preds, ys = [], []
    vars_list, pis_list = [], []
    mask_preserved_all = True

    for batch in loader:
        l = batch["text_m"].to(device)
        a = batch["audio_m"].to(device)
        v = batch["vision_m"].to(device)
        am = batch["audio_valid_mask"].to(device)
        vm = batch["vision_valid_mask"].to(device)
        y = batch["labels"]["M"].numpy().reshape(-1)

        # Compute exact original observable masks before noise injection
        obs_a_before = (a.abs().sum(dim=-1) > 1e-7) & (am > 0.5)
        obs_v_before = (v.abs().sum(dim=-1) > 1e-7) & (vm > 0.5)

        if sigma > 0.0:
            if mode in ("Audio-only", "Audio+Vision"):
                eps_a = torch.randn(a.shape, generator=g_cpu, dtype=torch.float32).to(device)
                a = a + obs_a_before.unsqueeze(-1).float() * eps_a * a_std_t.view(1, 1, -1) * sigma
                # Keep unobserved positions strictly 0.0
                a = a * obs_a_before.unsqueeze(-1).to(a.dtype)
            if mode in ("Vision-only", "Audio+Vision"):
                eps_v = torch.randn(v.shape, generator=g_cpu, dtype=torch.float32).to(device)
                v = v + obs_v_before.unsqueeze(-1).float() * eps_v * v_std_t.view(1, 1, -1) * sigma
                v = v * obs_v_before.unsqueeze(-1).to(v.dtype)

        # Verify zero mask corruption!
        obs_a_after = (a.abs().sum(dim=-1) > 1e-7) & (am > 0.5)
        obs_v_after = (v.abs().sum(dim=-1) > 1e-7) & (vm > 0.5)
        if not (torch.equal(obs_a_before, obs_a_after) and torch.equal(obs_v_before, obs_v_after)):
            mask_preserved_all = False

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True):
            o = model((v, a, l), complete_input=None, a_valid_mask=am, v_valid_mask=vm)
        preds.append(o["sentiment_preds"].float().cpu().numpy().reshape(-1))
        ys.append(y)
        vars_list.append(o["uni_var"].float().cpu().numpy())
        pis_list.append(o["pi"].float().cpu().numpy())

    pred_all = np.concatenate(preds)
    y_all = np.concatenate(ys)
    var_all = np.concatenate(vars_list)
    pi_all = np.concatenate(pis_list)

    mae = float(np.mean(np.abs(pred_all - y_all)))
    corr = float(stats.pearsonr(pred_all, y_all).statistic) if np.std(pred_all) > 1e-12 else 0.0
    return {
        "mae": mae,
        "corr": corr,
        "var_L": float(np.mean(var_all[:, 0])),
        "var_A": float(np.mean(var_all[:, 1])),
        "var_V": float(np.mean(var_all[:, 2])),
        "pi_L": float(np.mean(pi_all[:, 0])),
        "pi_A": float(np.mean(pi_all[:, 1])),
        "pi_V": float(np.mean(pi_all[:, 2])),
        "mask_preserved": mask_preserved_all,
    }


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    meta = {"injection_point": "pre_normalization_observed_only_scaled_by_train_robust_std", "fixed_r": FIXED_R, "mask_seeds": MASK_SEEDS}

    for ds_name in ["mosi", "sims"]:
        cache = RawSplitCache(ds_name)
        cache.splits.pop("test", None)
        assert "test" not in cache.splits
        valid_split = cache.splits["valid"]
        _, a_std = compute_robust_train_stats(cache.splits["train"]["audio"], cache.splits["train"]["audio_lengths"])
        _, v_std = compute_robust_train_stats(cache.splits["train"]["vision"], cache.splits["train"]["vision_lengths"])
        a_std_t = torch.from_numpy(a_std).float().to(device)
        v_std_t = torch.from_numpy(v_std).float().to(device)
        print(f"\n[NOISE] Dataset={ds_name} | a_std_med={float(np.median(a_std)):.4f} v_std_med={float(np.median(v_std)):.4f}", flush=True)

        for mname in MODELS:
            has_unc = mname in UNC_MODELS
            # Collect per (mode, sigma) across seeds
            res_map = {(mode, sg): [] for mode in MODES for sg in SIGMAS}
            for seed in SEEDS:
                ck = torch.load(os.path.join(CKPT_DIR, f"{mname}_{ds_name}_s{seed}.pt"), map_location="cpu")
                model = CAREMSA_Converge(ck["full_config"]).to(device)
                model.load_state_dict(ck["model_state_dict"], strict=True)
                model.eval()
                # Confirm checkpoint buffers match train robust stats
                assert torch.allclose(model.a_std.float(), a_std_t, atol=1e-4), "a_std buffer mismatch!"
                assert torch.allclose(model.v_std.float(), v_std_t, atol=1e-4), "v_std buffer mismatch!"

                for mode in MODES:
                    for sg in SIGMAS:
                        ms_res = [eval_scale_aware_noise(model, valid_split, a_std_t, v_std_t, mode, sg, ms, device) for ms in MASK_SEEDS]
                        assert all(x["mask_preserved"] for x in ms_res), "Observation mask altered by noise!"
                        avg = {k: float(np.mean([x[k] for x in ms_res])) for k in ms_res[0].keys() if k != "mask_preserved"}
                        res_map[(mode, sg)].append(avg)

                del model
                torch.cuda.empty_cache()

            for mode in MODES:
                base_maes = [x["mae"] for x in res_map[(mode, 0.0)]]
                base_corrs = [x["corr"] for x in res_map[(mode, 0.0)]]
                for sg in SIGMAS:
                    cur = res_map[(mode, sg)]
                    maes = [x["mae"] for x in cur]
                    corrs = [x["corr"] for x in cur]
                    deg = [maes[i] - base_maes[i] for i in range(len(SEEDS))]
                    cdrop = [base_corrs[i] - corrs[i] for i in range(len(SEEDS))]
                    row = {
                        "dataset": ds_name,
                        "model": mname,
                        "noise_mode": mode,
                        "sigma": sg,
                        "mae_mean": round(float(np.mean(maes)), 5),
                        "mae_std": round(float(np.std(maes, ddof=1)), 5),
                        "mae_degradation": round(float(np.mean(deg)), 5),
                        "mae_deg_pct": round(float(np.mean(deg) / np.mean(base_maes) * 100.0), 3),
                        "corr_mean": round(float(np.mean(corrs)), 5),
                        "corr_drop": round(float(np.mean(cdrop)), 5),
                        "var_A": round(float(np.mean([x["var_A"] for x in cur])), 4) if has_unc else "N/A",
                        "var_V": round(float(np.mean([x["var_V"] for x in cur])), 4) if has_unc else "N/A",
                        "pi_L": round(float(np.mean([x["pi_L"] for x in cur])), 4),
                        "pi_A": round(float(np.mean([x["pi_A"] for x in cur])), 4),
                        "pi_V": round(float(np.mean([x["pi_V"] for x in cur])), 4),
                    }
                    rows.append(row)
                # Print concise summary for Audio+Vision at sigma=0.0, 0.5, 1.0
                if mode == "Audio+Vision":
                    r0 = [r for r in rows if r["dataset"] == ds_name and r["model"] == mname and r["noise_mode"] == mode and r["sigma"] == 0.0][0]
                    r5 = [r for r in rows if r["dataset"] == ds_name and r["model"] == mname and r["noise_mode"] == mode and r["sigma"] == 0.5][0]
                    r1 = [r for r in rows if r["dataset"] == ds_name and r["model"] == mname and r["noise_mode"] == mode and r["sigma"] == 1.0][0]
                    print(
                        f"  {ds_name} {mname:18s} | A+V Noise: s=0.0:{r0['mae_mean']:.4f} | s=0.5:{r5['mae_mean']:.4f} ({r5['mae_degradation']:+.4f}, {r5['mae_deg_pct']:+.2f}%) | "
                        f"s=1.0:{r1['mae_mean']:.4f} ({r1['mae_degradation']:+.4f}, {r1['mae_deg_pct']:+.2f}%) | piL(0->1):{r0['pi_L']:.3f}->{r1['pi_L']:.3f} varA:{r0['var_A']}->{r1['var_A']} varV:{r0['var_V']}->{r1['var_V']}",
                        flush=True,
                    )

    csv_path = os.path.join(OUT_DIR, "scale_aware_noise_summary.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(OUT_DIR, "scale_aware_noise_summary.json"), "w") as f:
        json.dump({"meta": meta, "rows": rows}, f, indent=2)
    print(f"\n[NOISE] DONE in {time.time()-t0:.1f}s -> {csv_path}")


if __name__ == "__main__":
    main()
