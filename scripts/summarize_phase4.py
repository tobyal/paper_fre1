"""
Phase 4B Comprehensive Aggregator & Post-Training Calibration/Dependency Audit for F01, F02, F03.
Strictly Validation-Only (ZERO test-set access).
Outputs:
  - results/convergence/phase4/phase4_screening_summary.csv & .json
  - results/convergence/phase4/phase4_paired_comparisons.csv
  - results/convergence/phase4/phase4_complexity_summary.csv
  - results/convergence/phase4/phase4_summary.json (includes F01/F02/F03 calibration & ranking!)
"""
import os
import sys
import csv
import json
import math
import time
import numpy as np
import torch

ROOT = "/mnt/sda/ubuntu/lkx/papers/paper_fre1"
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scripts.eval_harness import RawSplitCache
from exp_code.care_refine import CAREMSA_Refine
from scripts.audit_phase4_calibration import run_inference_on_dataset, summarize_block, RATES, MASK_SEEDS

P4_DIR = os.path.join(ROOT, "results/convergence/phase4")
SEEDS = [1111, 1112]
DATASETS = ["mosi", "sims"]
REF_AND_NEW = ["C111", "P2B_C011_comp_rec", "F01", "F02", "F03"]


def load_val_json(cfg, ds, seed):
    candidates = [
        os.path.join(P4_DIR, f"screening/{cfg}_{ds}_s{seed}.json"),
        os.path.join(ROOT, f"results/convergence/phase1_factorial/{cfg}_{ds}_s{seed}.json"),
        os.path.join(ROOT, f"results/convergence/phase2_internal/{cfg}_{ds}_s{seed}.json"),
    ]
    for p in candidates:
        if os.path.exists(p):
            d = json.load(open(p))
            assert "test" not in d, f"Forbidden test key in {p}"
            assert d.get("status") == "completed", f"Incomplete run: {p}"
            return d, p
    raise FileNotFoundError(f"Missing validation JSON for {cfg}_{ds}_s{seed}")


def extract_metrics(d):
    ov = d["architecture_selection_metrics"]
    bm = d["band_metrics"]
    ds = d["dataset"]
    return {
        "mae": float(ov["MAE"]),
        "corr": float(ov["Corr"]),
        "acc2": float(ov["Has0_acc_2"] if ds == "mosi" else ov["Mult_acc_2"]),
        "wf1": float(ov["Has0_F1"] if ds == "mosi" else ov["F1_true"]),
        "acc5": float(ov["Mult_acc_5"]),
        "acc7_or_3": float(ov["Mult_acc_7"] if ds == "mosi" else ov["Mult_acc_3"]),
        "clean": float(bm["clean_0.0"]["MAE"]),
        "low": float(bm["low_0.1_0.3"]["MAE"]),
        "med": float(bm["medium_0.4_0.6"]["MAE"]),
        "high": float(bm["high_0.7_0.9"]["MAE"]),
        "ext": float(bm["extreme_0.8_0.9"]["MAE"]),
        "total_params": int(d["total_parameters"]),
        "non_bert_params": int(d["non_bert_parameters"]),
        "active_params": int(d["active_parameters"]),
        "active_non_bert": int(d["active_non_bert_parameters"]),
        "train_sec": float(d["training_seconds"]),
        "peak_gpu_mb": float(d.get("peak_gpu_memory_mb", 0.0)),
        "best_ep": int(d["best_val_epoch"]),
        "ckpt_type": d["checkpoint_type"],
        "loss_best": d["loss_diagnostics"]["at_best_val_epoch"],
    }


def eval_phase4b_calibration():
    """Run exact same validation-only calibration & ranking audit on F01, F02, F03 (seeds 1111, 1112)
    plus matched 2-seed slice of C111 and CARE-Lite from existing checkpoints."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    calib_out = {}
    for ds_name in DATASETS:
        cache = RawSplitCache(ds_name)
        cache.splits.pop("test", None)
        assert "test" not in cache.splits
        valid_split = cache.splits["valid"]
        label_std = float(np.std(cache.splits["train"]["labels"]))
        calib_out[ds_name] = {}

        for cfg in REF_AND_NEW:
            blks = []
            for seed in SEEDS:
                ckpt_p = (
                    os.path.join(P4_DIR, f"checkpoints/{cfg}_{ds_name}_s{seed}.pt")
                    if cfg.startswith("F")
                    else os.path.join(ROOT, f"results/convergence/checkpoints/{cfg}_{ds_name}_s{seed}.pt")
                )
                ck = torch.load(ckpt_p, map_location="cpu")
                model = CAREMSA_Refine(ck["full_config"]).to(device)
                model.load_state_dict(ck["model_state_dict"], strict=True)
                model.eval()
                ys, mus, vns, pis, comps, preds, ysyns, yconss, gates, rarrs = [], [], [], [], [], [], [], [], [], []
                for ms in MASK_SEEDS:
                    for r in RATES:
                        res = run_inference_on_dataset(model, valid_split, (r, r, r), ms, device)
                        ys.append(res["y"]); mus.append(res["mu"]); vns.append(res["var"])
                        pis.append(res["pi"]); comps.append(res["comp"]); preds.append(res["pred"])
                        ysyns.append(res["y_syn"]); yconss.append(res["y_cons"]); gates.append(res["gate"])
                        rarrs.append(np.full(len(res["y"]), r, dtype=np.float32))
                blk = summarize_block(
                    np.concatenate(ys), np.concatenate(mus), np.concatenate(vns),
                    np.concatenate(pis), np.concatenate(comps), np.concatenate(preds),
                    np.concatenate(ysyns), np.concatenate(yconss), np.concatenate(gates),
                    label_std, np.concatenate(rarrs)
                )
                blks.append(blk)
                del model
                torch.cuda.empty_cache()

            def m2(sec, key):
                return round(float(np.nanmean([b[sec][key] for b in blks])), 5)

            calib_out[ds_name][cfg] = {
                "var_norm_mean": m2("variance_dist", "var_norm_mean"),
                "var_norm_median": m2("variance_dist", "var_norm_median"),
                "floor_le_0051": m2("variance_dist", "floor_le_0051"),
                "floor_le_0100": m2("variance_dist", "floor_le_0100"),
                "spearman_all": m2("association", "spearman_var_abs_overall"),
                "spearman_fixR": m2("association", "spearman_var_abs_fixed_r_mean"),
                "pairwise_pi": m2("ranking", "pairwise_pi"),
                "pairwise_invvar": m2("ranking", "pairwise_invvar"),
                "pairwise_comp": m2("ranking", "pairwise_comp_only"),
                "top1_pi": m2("ranking", "top1_pi"),
                "nll_orig": m2("calibration", "gaussian_nll_orig"),
                "cov_80": m2("calibration", "cov_80"),
                "cov_90": m2("calibration", "cov_90"),
                "aurc": m2("calibration", "aurc_overall"),
                "branch_avg_mae": m2("fusion", "branch_avg_mae"),
                "y_cons_mae": m2("fusion", "y_cons_mae"),
                "y_syn_mae": m2("fusion", "y_syn_mae"),
                "fused_mae": m2("fusion", "fused_mae"),
                "cons_gate_mean": m2("fusion", "cons_gate_mean"),
            }
    return calib_out


def main():
    t0 = time.time()
    loaded = {}
    for cfg in REF_AND_NEW:
        for ds in DATASETS:
            for s in SEEDS:
                d, fp = load_val_json(cfg, ds, s)
                loaded[(cfg, ds, s)] = extract_metrics(d)

    # 1. Screening Summary Table
    screen_rows = []
    comp_rows = []
    print("\n================ PHASE 4B SCREENING SUMMARY (SEEDS 1111, 1112 | STRICTLY VAL-ONLY) ================")
    for ds in DATASETS:
        print(f"\n--- {ds.upper()} ---")
        hdr = f"{'Config':18s} | {'s1111':>7s} {'s1112':>7s} | {'Mean±Std':13s} {'vsC111%':>8s} {'vsLite%':>8s} | {'Clean':>6s} {'Low':>6s} {'Med':>6s} {'High':>6s} {'Ext':>6s} | {'Corr':>6s} {'Acc2':>5s} {'Acc5':>5s} {'A7/3':>5s} | {'ActNB':>6s}"
        print(hdr)
        print("-" * len(hdr))
        c111_mean = np.mean([loaded[("C111", ds, s)]["mae"] for s in SEEDS])
        lite_mean = np.mean([loaded[("P2B_C011_comp_rec", ds, s)]["mae"] for s in SEEDS])

        for cfg in REF_AND_NEW:
            r1, r2 = loaded[(cfg, ds, 1111)], loaded[(cfg, ds, 1112)]
            m_mae = 0.5 * (r1["mae"] + r2["mae"])
            s_mae = float(np.std([r1["mae"], r2["mae"]], ddof=1))
            rel_c111 = (m_mae - c111_mean) / c111_mean * 100.0
            rel_lite = (m_mae - lite_mean) / lite_mean * 100.0
            row = {
                "dataset": ds, "config": cfg,
                "mae_s1111": round(r1["mae"], 4), "mae_s1112": round(r2["mae"], 4),
                "mae_mean": round(m_mae, 4), "mae_std": round(s_mae, 4),
                "rel_vs_C111_pct": round(rel_c111, 3), "rel_vs_CARELite_pct": round(rel_lite, 3),
                "clean_mae": round(0.5 * (r1["clean"] + r2["clean"]), 4),
                "low_mae": round(0.5 * (r1["low"] + r2["low"]), 4),
                "med_mae": round(0.5 * (r1["med"] + r2["med"]), 4),
                "high_mae": round(0.5 * (r1["high"] + r2["high"]), 4),
                "ext_mae": round(0.5 * (r1["ext"] + r2["ext"]), 4),
                "corr_mean": round(0.5 * (r1["corr"] + r2["corr"]), 4),
                "acc2_mean": round(0.5 * (r1["acc2"] + r2["acc2"]), 2),
                "wf1_mean": round(0.5 * (r1["wf1"] + r2["wf1"]), 2),
                "acc5_mean": round(0.5 * (r1["acc5"] + r2["acc5"]), 2),
                "acc7_or_3_mean": round(0.5 * (r1["acc7_or_3"] + r2["acc7_or_3"]), 2),
                "active_non_bert_m": round(r1["active_non_bert"] / 1e6, 3),
                "train_sec_mean": round(0.5 * (r1["train_sec"] + r2["train_sec"]), 1),
                "best_ep_s1111": f"{r1['best_ep']}({r1['ckpt_type']})",
                "best_ep_s1112": f"{r2['best_ep']}({r2['ckpt_type']})",
                "unc_loss_best": round(0.5 * (r1["loss_best"]["uncertainty_loss"] + r2["loss_best"]["uncertainty_loss"]), 4),
            }
            screen_rows.append(row)
            comp_rows.append({
                "dataset": ds, "config": cfg,
                "total_params": r1["total_params"],
                "non_bert_params": r1["non_bert_params"],
                "active_params": r1["active_params"],
                "active_non_bert_params": r1["active_non_bert"],
                "train_sec_mean": row["train_sec_mean"],
                "peak_gpu_mb_mean": round(0.5 * (r1["peak_gpu_mb"] + r2["peak_gpu_mb"]), 1),
            })
            print(
                f"{cfg:18s} | {r1['mae']:7.4f} {r2['mae']:7.4f} | {m_mae:.4f}±{s_mae:.4f} {rel_c111:+7.2f}% {rel_lite:+7.2f}% | "
                f"{row['clean_mae']:.4f} {row['low_mae']:.4f} {row['med_mae']:.4f} {row['high_mae']:.4f} {row['ext_mae']:.4f} | "
                f"{row['corr_mean']:.4f} {row['acc2_mean']:5.2f} {row['acc5_mean']:5.2f} {row['acc7_or_3_mean']:5.2f} | {row['active_non_bert_m']:5.2f}M"
            )

    # 2. Controlled Paired Comparisons (F01 vs C111, F01 vs CARE-Lite, F02 vs F01, F03 vs F02, F03 vs C111, F03 vs CARE-Lite)
    pairs = [
        ("F01", "C111"),
        ("F01", "P2B_C011_comp_rec"),
        ("F02", "F01"),
        ("F03", "F02"),
        ("F03", "C111"),
        ("F03", "P2B_C011_comp_rec"),
    ]
    paired_rows = []
    print("\n================ CONTROLLED PAIRED COMPARISONS (gain = MAE_B - MAE_A; >0 means A better) ================")
    for ds in DATASETS:
        print(f"\n--- {ds.upper()} ---")
        for a, b in pairs:
            d1 = loaded[(b, ds, 1111)]["mae"] - loaded[(a, ds, 1111)]["mae"]
            d2 = loaded[(b, ds, 1112)]["mae"] - loaded[(a, ds, 1112)]["mae"]
            h1 = loaded[(b, ds, 1111)]["high"] - loaded[(a, ds, 1111)]["high"]
            h2 = loaded[(b, ds, 1112)]["high"] - loaded[(a, ds, 1112)]["high"]
            c1 = loaded[(a, ds, 1111)]["corr"] - loaded[(b, ds, 1111)]["corr"]
            c2 = loaded[(a, ds, 1112)]["corr"] - loaded[(b, ds, 1112)]["corr"]
            consistent = (d1 > 0 and d2 > 0) or (d1 < 0 and d2 < 0)
            direction = "BOTH_A_BETTER" if (d1 > 0 and d2 > 0) else ("BOTH_B_BETTER" if (d1 < 0 and d2 < 0) else "MIXED")
            prow = {
                "dataset": ds, "model_A": a, "model_B": b,
                "mae_gain_s1111": round(d1, 5), "mae_gain_s1112": round(d2, 5),
                "mae_gain_mean": round(0.5 * (d1 + d2), 5),
                "mae_gain_std": round(float(np.std([d1, d2], ddof=1)), 5),
                "high_gain_mean": round(0.5 * (h1 + h2), 5),
                "corr_gain_mean": round(0.5 * (c1 + c2), 5),
                "seed_consistency": direction,
            }
            paired_rows.append(prow)
            print(
                f"  {a:4s} vs {b:18s} | MAE gain: s1111={d1:+.4f}, s1112={d2:+.4f}, mean={prow['mae_gain_mean']:+.4f} ({direction:13s}) | "
                f"High={prow['high_gain_mean']:+.4f} | Corr={prow['corr_gain_mean']:+.4f}"
            )

    # 3. Post-Training Calibration & Branch-Quality Comparison (F01, F02, F03 vs C111 & CARE-Lite, 2 seeds)
    print("\n================ POST-TRAINING CALIBRATION & BRANCH AUDIT (SEEDS 1111, 1112) ================")
    calib_p4b = eval_phase4b_calibration()
    for ds in DATASETS:
        print(f"\n--- {ds.upper()} ---")
        for cfg in REF_AND_NEW:
            c = calib_p4b[ds][cfg]
            print(
                f"  {cfg:18s} | var={c['var_norm_mean']:.3f} (<=0.051:{c['floor_le_0051']*100:.1f}%, <=0.10:{c['floor_le_0100']*100:.1f}%) | "
                f"Sp(all/fixR)={c['spearman_all']:.3f}/{c['spearman_fixR']:.3f} | PW(pi/invV/comp)={c['pairwise_pi']:.3f}/{c['pairwise_invvar']:.3f}/{c['pairwise_comp']:.3f} Top1={c['top1_pi']:.3f} | "
                f"NLL={c['nll_orig']:.3f} Cov80/90={c['cov_80']:.3f}/{c['cov_90']:.3f} AURC={c['aurc']:.4f} | "
                f"Br={c['branch_avg_mae']:.4f} Cons={c['y_cons_mae']:.4f} Syn={c['y_syn_mae']:.4f} Final={c['fused_mae']:.4f} Gate={c['cons_gate_mean']:.3f}"
            )

    # Write CSVs & JSONs
    def write_csv(path, rows):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    write_csv(os.path.join(P4_DIR, "phase4_screening_summary.csv"), screen_rows)
    write_csv(os.path.join(P4_DIR, "phase4_paired_comparisons.csv"), paired_rows)
    write_csv(os.path.join(P4_DIR, "phase4_complexity_summary.csv"), comp_rows)
    with open(os.path.join(P4_DIR, "phase4_screening_summary.json"), "w") as f:
        json.dump(screen_rows, f, indent=2)
    with open(os.path.join(P4_DIR, "phase4_summary.json"), "w") as f:
        json.dump({
            "screening": screen_rows,
            "paired_comparisons": paired_rows,
            "complexity": comp_rows,
            "phase4b_calibration_2seed": calib_p4b,
        }, f, indent=2)

    print(f"\n[P4-SUM] DONE in {time.time()-t0:.1f}s -> {P4_DIR}/phase4_summary.json")


if __name__ == "__main__":
    main()
