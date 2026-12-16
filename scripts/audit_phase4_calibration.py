"""
Phase 4A Audit #1: Uncertainty Calibration Audit (Strictly Validation-Only).
Evaluates trained uncertainty heads ONLY (C111, C011, P2B_C011_comp_rec) across
MOSI and CH-SIMS (all 5 seeds 1111..1115) on valid split:
  - 10 missing rates (0.0..0.9) x 2 mask seeds (2026, 2027)
  - 6 validation stress-test complete-drop cases (only_L/A/V, drop_L/A/V) x 2 mask seeds
Properly accounts for train_label_std scaling: var_orig = uni_var * (label_std ** 2).
"""
import os
import sys
import csv
import json
import math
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

OUT_DIR = os.path.join(ROOT, "results/convergence/phase4/calibration")
CKPT_DIR = os.path.join(ROOT, "results/convergence/checkpoints")
os.makedirs(OUT_DIR, exist_ok=True)

RATES = [round(0.1 * i, 1) for i in range(10)]
STRESS_CASES = {
    "only_L": (0.0, 1.0, 1.0),
    "only_A": (1.0, 0.0, 1.0),
    "only_V": (1.0, 1.0, 0.0),
    "drop_V": (0.0, 0.0, 1.0),
    "drop_A": (0.0, 1.0, 0.0),
    "drop_L": (1.0, 0.0, 0.0),
}
MASK_SEEDS = [2026, 2027]
MODELS = ["C111", "C011", "P2B_C011_comp_rec"]
SEEDS = [1111, 1112, 1113, 1114, 1115]
MOD_NAMES = ["L", "A", "V"]
Z_LEVELS = {50: 0.67448975, 80: 1.28155157, 90: 1.64485363, 95: 1.95996398}


def safe_spearman(x, y):
    if len(x) < 5 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float("nan")
    return float(stats.spearmanr(x, y).statistic)


def safe_pearson(x, y):
    if len(x) < 5 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float("nan")
    return float(stats.pearsonr(x, y).statistic)


def compute_aurc(abs_err, unc):
    order = np.argsort(unc, kind="mergesort")
    err_sorted = abs_err[order]
    cum_risk = np.cumsum(err_sorted) / np.arange(1, len(err_sorted) + 1)
    return float(np.mean(cum_risk))


def compute_pairwise_ranking(abs_err_3, score_3, tol):
    # abs_err_3, score_3: (N, 3)
    wins = 0.0
    total = 0
    for i in range(3):
        for j in range(3):
            if i == j:
                continue
            valid = (abs_err_3[:, i] + tol) < abs_err_3[:, j]
            n_v = int(np.sum(valid))
            if n_v == 0:
                continue
            total += n_v
            gt = score_3[valid, i] > score_3[valid, j]
            eq = np.isclose(score_3[valid, i], score_3[valid, j], atol=1e-7)
            wins += float(np.sum(gt)) + 0.5 * float(np.sum(eq))
    return (wins / total if total > 0 else float("nan")), total


def compute_top1_branch(abs_err_3, score_3, tol):
    # Among samples where best branch beats second-best by > tol
    s_err = np.sort(abs_err_3, axis=1)
    valid = (s_err[:, 1] - s_err[:, 0]) > tol
    n_v = int(np.sum(valid))
    if n_v == 0:
        return float("nan"), 0
    best_true = np.argmin(abs_err_3[valid], axis=1)
    # Break ties in score_3 with 1/k credit
    sc = score_3[valid]
    max_sc = np.max(sc, axis=1, keepdims=True)
    is_max = np.isclose(sc, max_sc, atol=1e-7)
    picked_true = is_max[np.arange(n_v), best_true]
    n_tied = np.sum(is_max, axis=1)
    acc = float(np.mean(np.where(picked_true, 1.0 / n_tied, 0.0)))
    return acc, n_v


@torch.no_grad()
def run_inference_on_dataset(model, valid_split, rates_lav, mask_seed, device, batch_size=64):
    ds = LockedEvalDataset(valid_split, rates_lav, mask_seed=mask_seed, noise_std=0.0)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    out_lists = {k: [] for k in ["y", "mu", "var", "logvar", "pi", "comp", "pred", "y_syn", "y_cons", "gate"]}
    for batch in loader:
        v = batch["vision_m"].to(device)
        a = batch["audio_m"].to(device)
        l = batch["text_m"].to(device)
        am = batch["audio_valid_mask"].to(device)
        vm = batch["vision_valid_mask"].to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True):
            o = model((v, a, l), complete_input=None, a_valid_mask=am, v_valid_mask=vm)
            if model.use_cons_gate and model.use_evidential:
                gate_in = torch.cat([o["z_fused"], o["pi"], o["comp"]], dim=-1)
                g = torch.sigmoid(model.cons_gate(gate_in)).squeeze(-1)
            else:
                g = torch.zeros(l.size(0), device=device)
        out_lists["y"].append(batch["labels"]["M"].numpy().reshape(-1))
        out_lists["mu"].append(o["uni_mu"].float().cpu().numpy())
        out_lists["var"].append(o["uni_var"].float().cpu().numpy())
        out_lists["logvar"].append(o["uni_logvar"].float().cpu().numpy())
        out_lists["pi"].append(o["pi"].float().cpu().numpy())
        out_lists["comp"].append(o["comp"].float().cpu().numpy())
        out_lists["pred"].append(o["sentiment_preds"].float().cpu().numpy().reshape(-1))
        out_lists["y_syn"].append(o["y_syn"].float().cpu().numpy().reshape(-1))
        out_lists["y_cons"].append(o["y_cons"].float().cpu().numpy().reshape(-1))
        out_lists["gate"].append(g.float().cpu().numpy().reshape(-1))
    return {k: np.concatenate(v, axis=0) for k, v in out_lists.items()}


def summarize_block(y, mu, var_norm, pi, comp, pred, y_syn, y_cons, gate, label_std, rate_arr=None):
    # y: (N,), mu/var_norm/pi/comp: (N, 3)
    var_orig = var_norm * (label_std ** 2)
    std_orig = np.sqrt(var_orig)
    abs_err = np.abs(mu - y[:, None])
    sq_err = (mu - y[:, None]) ** 2
    tol = 0.05 * label_std

    # 8.1 Variance distribution (normalized space + original space)
    vn_flat = var_norm.reshape(-1)
    vo_flat = var_orig.reshape(-1)
    ae_flat = abs_err.reshape(-1)
    se_flat = sq_err.reshape(-1)

    dist_stats = {
        "var_norm_mean": float(np.mean(vn_flat)),
        "var_norm_median": float(np.median(vn_flat)),
        "var_norm_std": float(np.std(vn_flat)),
        "var_norm_p5": float(np.percentile(vn_flat, 5)),
        "var_norm_p25": float(np.percentile(vn_flat, 25)),
        "var_norm_p75": float(np.percentile(vn_flat, 75)),
        "var_norm_p95": float(np.percentile(vn_flat, 95)),
        "floor_le_0051": float(np.mean(vn_flat <= 0.051)),
        "floor_le_0060": float(np.mean(vn_flat <= 0.060)),
        "floor_le_0100": float(np.mean(vn_flat <= 0.100)),
        "ceil_ge_9990": float(np.mean(vn_flat >= 9.990)),
        "var_orig_mean": float(np.mean(vo_flat)),
        "var_orig_median": float(np.median(vo_flat)),
    }

    # 8.2 Error-uncertainty association (overall + fixed-rate stratified)
    assoc = {
        "spearman_var_abs_overall": safe_spearman(vo_flat, ae_flat),
        "spearman_var_sq_overall": safe_spearman(vo_flat, se_flat),
        "pearson_logvar_logsq_overall": safe_pearson(np.log(vo_flat + 1e-12), np.log(se_flat + 1e-8)),
    }
    if rate_arr is not None:
        uniq_r = sorted(set(rate_arr.tolist()))
        sp_abs_r, sp_sq_r, pr_log_r, aurc_r = [], [], [], []
        for rv in uniq_r:
            idx = (rate_arr == rv)
            vo_r = var_orig[idx].reshape(-1)
            ae_r = abs_err[idx].reshape(-1)
            se_r = sq_err[idx].reshape(-1)
            sp_abs_r.append(safe_spearman(vo_r, ae_r))
            sp_sq_r.append(safe_spearman(vo_r, se_r))
            pr_log_r.append(safe_pearson(np.log(vo_r + 1e-12), np.log(se_r + 1e-8)))
            aurc_r.append(compute_aurc(ae_r, vo_r))
        assoc["spearman_var_abs_fixed_r_mean"] = float(np.nanmean(sp_abs_r))
        assoc["spearman_var_sq_fixed_r_mean"] = float(np.nanmean(sp_sq_r))
        assoc["pearson_logvar_logsq_fixed_r_mean"] = float(np.nanmean(pr_log_r))
        assoc["aurc_fixed_r_mean"] = float(np.nanmean(aurc_r))

    # Per-modality association & variance
    per_mod = {}
    for mi, mn in enumerate(MOD_NAMES):
        vn_m = var_norm[:, mi]
        vo_m = var_orig[:, mi]
        ae_m = abs_err[:, mi]
        se_m = sq_err[:, mi]
        pm = {
            "branch_mae": float(np.mean(ae_m)),
            "var_norm_mean": float(np.mean(vn_m)),
            "var_norm_median": float(np.median(vn_m)),
            "floor_le_0051": float(np.mean(vn_m <= 0.051)),
            "floor_le_0060": float(np.mean(vn_m <= 0.060)),
            "floor_le_0100": float(np.mean(vn_m <= 0.100)),
            "spearman_var_abs_overall": safe_spearman(vo_m, ae_m),
            "aurc_overall": compute_aurc(ae_m, vo_m),
            "nll_orig": float(np.mean(0.5 * (np.log(2.0 * math.pi * vo_m) + se_m / vo_m))),
        }
        if rate_arr is not None:
            sp_r = [safe_spearman(var_orig[rate_arr == rv, mi], abs_err[rate_arr == rv, mi]) for rv in sorted(set(rate_arr.tolist()))]
            pm["spearman_var_abs_fixed_r_mean"] = float(np.nanmean(sp_r))
        per_mod[mn] = pm

    # 8.3 Reliability ranking accuracy vs completeness-only & random
    pw_pi, n_pairs = compute_pairwise_ranking(abs_err, pi, tol)
    pw_invvar, _ = compute_pairwise_ranking(abs_err, -var_norm, tol)
    pw_comp, _ = compute_pairwise_ranking(abs_err, comp, tol)
    top1_pi, n_top1 = compute_top1_branch(abs_err, pi, tol)
    top1_invvar, _ = compute_top1_branch(abs_err, -var_norm, tol)
    top1_comp, _ = compute_top1_branch(abs_err, comp, tol)

    ranking = {
        "pairwise_pi": pw_pi,
        "pairwise_invvar": pw_invvar,
        "pairwise_comp_only": pw_comp,
        "pairwise_random": 0.50,
        "n_valid_pairs": n_pairs,
        "top1_pi": top1_pi,
        "top1_invvar": top1_invvar,
        "top1_comp_only": top1_comp,
        "top1_random": 1.0 / 3.0,
        "n_valid_top1": n_top1,
    }

    # 8.4 Probabilistic calibration in original label space (var_orig)
    nll_orig = float(np.mean(0.5 * (np.log(2.0 * math.pi * vo_flat) + se_flat / vo_flat)))
    nll_norm = float(np.mean(0.5 * (np.log(2.0 * math.pi * vn_flat) + (se_flat / (label_std ** 2)) / vn_flat)))
    aurc_overall = compute_aurc(ae_flat, vo_flat)
    aurc_oracle = compute_aurc(ae_flat, ae_flat)
    cov_stats = {
        "gaussian_nll_orig": nll_orig,
        "gaussian_nll_norm": nll_norm,
        "aurc_overall": aurc_overall,
        "aurc_oracle": aurc_oracle,
        "e_aurc": aurc_overall - aurc_oracle,
    }
    for pct, z in Z_LEVELS.items():
        half_w = z * std_orig.reshape(-1)
        cov = float(np.mean(ae_flat <= half_w))
        mpiw = float(np.mean(2.0 * half_w))
        cov_stats[f"cov_{pct}"] = cov
        cov_stats[f"mpiw_{pct}"] = mpiw
        cov_stats[f"cov_err_{pct}"] = cov - (pct / 100.0)

    fusion = {
        "fused_mae": float(np.mean(np.abs(pred - y))),
        "y_syn_mae": float(np.mean(np.abs(y_syn - y))),
        "y_cons_mae": float(np.mean(np.abs(y_cons - y))),
        "branch_avg_mae": float(np.mean(ae_flat)),
        "cons_gate_mean": float(np.mean(gate)),
        "cons_gate_std": float(np.std(gate)),
    }

    return {
        "variance_dist": dist_stats,
        "association": assoc,
        "ranking": ranking,
        "calibration": cov_stats,
        "fusion": fusion,
        "per_modality": per_mod,
    }


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_seed_results = []
    agg_rows = []
    full_json = {"by_dataset": {}, "stress_tests": {}}

    for ds_name in ["mosi", "sims"]:
        cache = RawSplitCache(ds_name)
        cache.splits.pop("test", None)
        assert "test" not in cache.splits
        valid_split = cache.splits["valid"]
        label_std = float(np.std(cache.splits["train"]["labels"]))
        print(f"\n[CALIB] Dataset={ds_name} | valid N={len(valid_split['labels'])} | train_label_std={label_std:.6f}", flush=True)

        full_json["by_dataset"][ds_name] = {}
        full_json["stress_tests"][ds_name] = {}
        npz_payload = {}

        for mname in MODELS:
            seed_blocks = []
            stress_blocks = {c: [] for c in STRESS_CASES}
            for seed in SEEDS:
                ckpt_path = os.path.join(CKPT_DIR, f"{mname}_{ds_name}_s{seed}.pt")
                ck = torch.load(ckpt_path, map_location="cpu")
                model = CAREMSA_Converge(ck["full_config"]).to(device)
                model.load_state_dict(ck["model_state_dict"], strict=True)
                model.eval()

                # Collect 10 rates x 2 mask seeds
                ys, mus, vns, pis, comps, preds, ysyns, yconss, gates, rarrs = [], [], [], [], [], [], [], [], [], []
                for ms in MASK_SEEDS:
                    for r in RATES:
                        res = run_inference_on_dataset(model, valid_split, (r, r, r), ms, device)
                        ys.append(res["y"]); mus.append(res["mu"]); vns.append(res["var"])
                        pis.append(res["pi"]); comps.append(res["comp"]); preds.append(res["pred"])
                        ysyns.append(res["y_syn"]); yconss.append(res["y_cons"]); gates.append(res["gate"])
                        rarrs.append(np.full(len(res["y"]), r, dtype=np.float32))
                y_all = np.concatenate(ys); mu_all = np.concatenate(mus); vn_all = np.concatenate(vns)
                pi_all = np.concatenate(pis); comp_all = np.concatenate(comps); pred_all = np.concatenate(preds)
                ysyn_all = np.concatenate(ysyns); ycons_all = np.concatenate(yconss); gate_all = np.concatenate(gates)
                r_all = np.concatenate(rarrs)

                blk = summarize_block(y_all, mu_all, vn_all, pi_all, comp_all, pred_all, ysyn_all, ycons_all, gate_all, label_std, r_all)
                blk["seed"] = seed
                seed_blocks.append(blk)

                # Save compact sample-level arrays for seed 1111 (and all seeds' mu/var/err/pi)
                pfx = f"{mname}_s{seed}"
                npz_payload[f"{pfx}_y"] = y_all.astype(np.float32)
                npz_payload[f"{pfx}_mu"] = mu_all.astype(np.float32)
                npz_payload[f"{pfx}_var_norm"] = vn_all.astype(np.float32)
                npz_payload[f"{pfx}_pi"] = pi_all.astype(np.float32)
                npz_payload[f"{pfx}_comp"] = comp_all.astype(np.float32)
                npz_payload[f"{pfx}_pred"] = pred_all.astype(np.float32)
                npz_payload[f"{pfx}_gate"] = gate_all.astype(np.float32)
                npz_payload[f"{pfx}_rate"] = r_all.astype(np.float32)

                # 6 Validation Stress Tests
                for cname, rlav in STRESS_CASES.items():
                    s_res = [run_inference_on_dataset(model, valid_split, rlav, ms, device) for ms in MASK_SEEDS]
                    yc = np.concatenate([x["y"] for x in s_res])
                    muc = np.concatenate([x["mu"] for x in s_res])
                    vnc = np.concatenate([x["var"] for x in s_res])
                    pic = np.concatenate([x["pi"] for x in s_res])
                    compc = np.concatenate([x["comp"] for x in s_res])
                    predc = np.concatenate([x["pred"] for x in s_res])
                    ysync = np.concatenate([x["y_syn"] for x in s_res])
                    yconsc = np.concatenate([x["y_cons"] for x in s_res])
                    gatec = np.concatenate([x["gate"] for x in s_res])
                    sblk = summarize_block(yc, muc, vnc, pic, compc, predc, ysync, yconsc, gatec, label_std, None)
                    stress_blocks[cname].append(sblk)

                del model
                torch.cuda.empty_cache()

            # Aggregate 5-seed means & stds
            def avg_nested(blocks, sec, key):
                vals = [b[sec][key] for b in blocks]
                return float(np.nanmean(vals)), float(np.nanstd(vals, ddof=1))

            row = {
                "dataset": ds_name,
                "model": mname,
                "n_seeds": len(seed_blocks),
                "label_std": round(label_std, 6),
            }
            for sec, keys in [
                ("variance_dist", ["var_norm_mean", "var_norm_median", "var_norm_std", "var_norm_p5", "var_norm_p25", "var_norm_p75", "var_norm_p95", "floor_le_0051", "floor_le_0060", "floor_le_0100", "ceil_ge_9990", "var_orig_mean", "var_orig_median"]),
                ("association", ["spearman_var_abs_overall", "spearman_var_sq_overall", "pearson_logvar_logsq_overall", "spearman_var_abs_fixed_r_mean", "spearman_var_sq_fixed_r_mean", "pearson_logvar_logsq_fixed_r_mean", "aurc_fixed_r_mean"]),
                ("ranking", ["pairwise_pi", "pairwise_invvar", "pairwise_comp_only", "top1_pi", "top1_invvar", "top1_comp_only", "n_valid_pairs", "n_valid_top1"]),
                ("calibration", ["gaussian_nll_orig", "gaussian_nll_norm", "aurc_overall", "e_aurc", "cov_50", "cov_80", "cov_90", "cov_95", "mpiw_50", "mpiw_80", "mpiw_90", "mpiw_95", "cov_err_50", "cov_err_80", "cov_err_90", "cov_err_95"]),
                ("fusion", ["fused_mae", "y_syn_mae", "y_cons_mae", "branch_avg_mae", "cons_gate_mean"]),
            ]:
                for k in keys:
                    m, s = avg_nested(seed_blocks, sec, k)
                    row[f"{k}_mean"] = round(m, 5)
                    row[f"{k}_std"] = round(s, 5)
            agg_rows.append(row)

            # Per-modality 5-seed means
            per_mod_agg = {}
            for mn in MOD_NAMES:
                per_mod_agg[mn] = {}
                for k in seed_blocks[0]["per_modality"][mn].keys():
                    vals = [b["per_modality"][mn][k] for b in seed_blocks]
                    per_mod_agg[mn][k] = round(float(np.nanmean(vals)), 5)

            full_json["by_dataset"][ds_name][mname] = {
                "summary": row,
                "per_modality": per_mod_agg,
                "per_seed": seed_blocks,
            }

            # Stress tests 5-seed summary
            st_summary = {}
            for cname, blks in stress_blocks.items():
                st_summary[cname] = {
                    "fused_mae": round(float(np.mean([b["fusion"]["fused_mae"] for b in blks])), 4),
                    "y_cons_mae": round(float(np.mean([b["fusion"]["y_cons_mae"] for b in blks])), 4),
                    "branch_L_mae": round(float(np.mean([b["per_modality"]["L"]["branch_mae"] for b in blks])), 4),
                    "branch_A_mae": round(float(np.mean([b["per_modality"]["A"]["branch_mae"] for b in blks])), 4),
                    "branch_V_mae": round(float(np.mean([b["per_modality"]["V"]["branch_mae"] for b in blks])), 4),
                    "var_L": round(float(np.mean([b["per_modality"]["L"]["var_norm_mean"] for b in blks])), 4),
                    "var_A": round(float(np.mean([b["per_modality"]["A"]["var_norm_mean"] for b in blks])), 4),
                    "var_V": round(float(np.mean([b["per_modality"]["V"]["var_norm_mean"] for b in blks])), 4),
                    "nll_orig": round(float(np.mean([b["calibration"]["gaussian_nll_orig"] for b in blks])), 4),
                    "cov_90": round(float(np.mean([b["calibration"]["cov_90"] for b in blks])), 4),
                    "pairwise_pi": round(float(np.mean([b["ranking"]["pairwise_pi"] for b in blks])), 4),
                }
            full_json["stress_tests"][ds_name][mname] = st_summary

            print(
                f"  {ds_name} {mname:18s} | var_norm={row['var_norm_mean_mean']:.3f} (med={row['var_norm_median_mean']:.3f}, <=0.051:{row['floor_le_0051_mean']*100:.1f}%, <=0.10:{row['floor_le_0100_mean']*100:.1f}%) | "
                f"Sp(all/fixR)={row['spearman_var_abs_overall_mean']:.3f}/{row['spearman_var_abs_fixed_r_mean_mean']:.3f} | "
                f"PW(pi/invV/comp)={row['pairwise_pi_mean']:.3f}/{row['pairwise_invvar_mean']:.3f}/{row['pairwise_comp_only_mean']:.3f} | "
                f"NLL={row['gaussian_nll_orig_mean']:.3f} Cov80/90={row['cov_80_mean']:.3f}/{row['cov_90_mean']:.3f} AURC={row['aurc_overall_mean']:.4f} | "
                f"BrMAE={row['branch_avg_mae_mean']:.4f} Cons={row['y_cons_mae_mean']:.4f} Syn={row['y_syn_mae_mean']:.4f} Gate={row['cons_gate_mean_mean']:.3f}",
                flush=True,
            )

        np.savez_compressed(os.path.join(OUT_DIR, f"samples_{ds_name}.npz"), **npz_payload)

    csv_path = os.path.join(OUT_DIR, "uncertainty_calibration_summary.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(agg_rows[0].keys()))
        w.writeheader()
        w.writerows(agg_rows)

    json_path = os.path.join(OUT_DIR, "uncertainty_calibration_summary.json")
    with open(json_path, "w") as f:
        json.dump(full_json, f, indent=2)

    print(f"\n[CALIB] DONE in {time.time()-t0:.1f}s -> {csv_path}")


if __name__ == "__main__":
    main()
