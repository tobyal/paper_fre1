"""
Strictly validation-only aggregator & statistical analyzer for Phase 2 Controlled Model Convergence:
- P2A: Decoupling C100 depth confound (C000 vs P2A_C000_d4 vs P2A_C100_plain vs C100)
- P2B: Pruning Factor D's 4 internal losses (C010 & C011 variants)
- P2C: Dissecting Factor U's internal components on C011 (no_rank, no_gate, learned_route)
- P2D: 5-seed (1111..1115) validation confirmation with paired diffs, win rates, and paired t-tests
"""
import os
import glob
import json
import math
import csv
import argparse
from collections import defaultdict
import numpy as np

ROOT = "/mnt/sda/ubuntu/lkx/papers/paper_fre1"
CONV_DIR = os.path.join(ROOT, "results/convergence")

try:
    from scipy import stats as scipy_stats
except Exception:
    scipy_stats = None


def check_no_test_keys(obj, path=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            kl = str(k).lower()
            if kl == "test" or kl.startswith("test_") or kl.endswith("_test"):
                raise AssertionError(f"Forbidden test key found: {path}.{k}")
            check_no_test_keys(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            check_no_test_keys(item, f"{path}[{i}]")


def load_runs(dirs):
    # Returns dict[(cfg, ds, seed)] = json_obj
    runs = {}
    for d in dirs:
        if not os.path.isdir(d):
            continue
        for fp in sorted(glob.glob(os.path.join(d, "*.json"))):
            data = json.load(open(fp))
            if data.get("status") != "completed":
                continue
            check_no_test_keys(data, os.path.basename(fp))
            cfg = data["full_config"]["config_name"]
            ds = data["dataset"]
            seed = int(data["training_seed"])
            runs[(cfg, ds, seed)] = data
    return runs


def extract_row(d):
    ov = d["architecture_selection_metrics"]
    bands = d["band_metrics"]
    ld = d.get("loss_diagnostics", {})
    ds = d["dataset"]
    acc2 = float(ov["Has0_acc_2"]) if ds == "mosi" else float(ov["Mult_acc_2"])
    wf1 = float(ov["Has0_F1"]) if ds == "mosi" else float(ov["F1_true"])
    return {
        "cfg": d["full_config"]["config_name"],
        "ds": ds,
        "seed": int(d["training_seed"]),
        "mae": float(ov["MAE"]),
        "corr": float(ov["Corr"]),
        "acc2": acc2,
        "acc5": float(ov["Mult_acc_5"]),
        "acc7": float(ov.get("Mult_acc_7", float("nan"))),
        "acc3": float(ov.get("Mult_acc_3", float("nan"))),
        "wf1": wf1,
        "clean": float(bands["clean_0.0"]["MAE"]),
        "low": float(bands["low_0.1_0.3"]["MAE"]),
        "med": float(bands["medium_0.4_0.6"]["MAE"]),
        "high": float(bands["high_0.7_0.9"]["MAE"]),
        "ext": float(bands["extreme_0.8_0.9"]["MAE"]),
        "active_nb_m": float(d["active_non_bert_parameters"]) / 1e6,
        "non_bert_m": float(d["non_bert_parameters"]) / 1e6,
        "train_sec": float(d["training_seconds"]),
        "best_ep": int(d["best_val_epoch"]),
        "ckpt_type": d["checkpoint_type"],
        "unc_loss": ld.get("uncertainty_loss", "inactive"),
        "rank_loss": ld.get("ranking_loss", "inactive"),
    }


def paired_ttest_p(diffs):
    arr = np.asarray(diffs, dtype=float)
    n = len(arr)
    if n < 2:
        return float("nan")
    if scipy_stats is not None:
        _, p = scipy_stats.ttest_1samp(arr, 0.0)
        return float(p)
    # fallback t-stat only
    sd = float(np.std(arr, ddof=1))
    if sd == 0:
        return 0.0 if np.mean(arr) != 0 else 1.0
    t = float(np.mean(arr)) / (sd / math.sqrt(n))
    return float("nan")


def summarize_configs(runs, cfgs, seeds, ref_cfg="C111"):
    rows_out = []
    for cfg in cfgs:
        entry = {"cfg": cfg, "seeds": seeds}
        ok_all = True
        for ds in ["mosi", "sims"]:
            ds_rows = []
            for s in seeds:
                if (cfg, ds, s) not in runs:
                    ok_all = False
                    continue
                ds_rows.append(extract_row(runs[(cfg, ds, s)]))
            if not ds_rows:
                continue
            entry[f"{ds}_n"] = len(ds_rows)
            for k in ["mae", "corr", "acc2", "acc5", "acc7", "acc3", "wf1", "clean", "low", "med", "high", "ext", "train_sec"]:
                vals = [r[k] for r in ds_rows if not math.isnan(r[k])]
                entry[f"{ds}_{k}_mean"] = float(np.mean(vals)) if vals else float("nan")
                entry[f"{ds}_{k}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            entry[f"{ds}_actNB_M"] = ds_rows[0]["active_nb_m"]
            entry[f"{ds}_per_seed_mae"] = {r["seed"]: r["mae"] for r in ds_rows}
            # Paired comparison vs ref_cfg (C111) and C000
            for anchor in [ref_cfg, "C000"]:
                diffs = []
                rels = []
                wins = 0
                for r in ds_rows:
                    key = (anchor, ds, r["seed"])
                    if key in runs:
                        aref = extract_row(runs[key])
                        # gain = anchor - candidate (>0 means candidate better/lower MAE)
                        diffs.append(aref["mae"] - r["mae"])
                        rels.append((r["mae"] - aref["mae"]) / aref["mae"] * 100.0)
                        if r["mae"] < aref["mae"]:
                            wins += 1
                entry[f"{ds}_vs_{anchor}_gain_mean"] = float(np.mean(diffs)) if diffs else float("nan")
                entry[f"{ds}_vs_{anchor}_gain_std"] = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0
                entry[f"{ds}_vs_{anchor}_rel_pct"] = float(np.mean(rels)) if rels else float("nan")
                entry[f"{ds}_vs_{anchor}_wins"] = f"{wins}/{len(diffs)}"
                entry[f"{ds}_vs_{anchor}_p"] = paired_ttest_p(diffs)

        # Cross-dataset overall score vs C111
        rm = entry.get("mosi_vs_C111_rel_pct", float("nan"))
        rs = entry.get("sims_vs_C111_rel_pct", float("nan"))
        entry["overall_score_pct"] = 0.5 * (rm + rs) if (not math.isnan(rm) and not math.isnan(rs)) else float("nan")
        entry["complete"] = ok_all

        # Check preliminary convergence criteria vs C111
        if ok_all and all((ref_cfg, ds, s) in runs for ds in ["mosi", "sims"] for s in seeds):
            fails = []
            for ds in ["mosi", "sims"]:
                ref_rows = [extract_row(runs[(ref_cfg, ds, s)]) for s in seeds]
                ref_mae = np.mean([r["mae"] for r in ref_rows])
                ref_high = np.mean([r["high"] for r in ref_rows])
                ref_corr = np.mean([r["corr"] for r in ref_rows])
                if (entry[f"{ds}_mae_mean"] - ref_mae) / ref_mae > 0.01:
                    fails.append(f"{ds}_MAE>1%")
                if (entry[f"{ds}_high_mean"] - ref_high) / ref_high > 0.02:
                    fails.append(f"{ds}_High>2%")
                if (entry[f"{ds}_corr_mean"] - ref_corr) < -0.01:
                    fails.append(f"{ds}_Corr<-0.01")
                if ds == "mosi":
                    ref_a7 = np.mean([r["acc7"] for r in ref_rows])
                    if (entry["mosi_acc7_mean"] - ref_a7) < -1.0:
                        fails.append("mosi_Acc7<-1pp")
                else:
                    ref_a5 = np.mean([r["acc5"] for r in ref_rows])
                    if (entry["sims_acc5_mean"] - ref_a5) < -1.0:
                        fails.append("sims_Acc5<-1pp")
            entry["criteria"] = "PASS" if not fails else "FAIL(" + ",".join(fails) + ")"
        else:
            entry["criteria"] = "INCOMPLETE"
        rows_out.append(entry)
    return rows_out


def print_table(title, rows):
    print(f"\n=== {title} ===")
    hdr = (
        f"{'Config':22s} | {'MOSI MAE':15s} {'Rel%':>6s} {'High':>6s} {'Corr':>6s} | "
        f"{'SIMS MAE':15s} {'Rel%':>6s} {'Ext':>6s} {'Corr':>6s} | "
        f"{'Overall':>7s} | {'ActNB(M/S)':>11s} | {'Sec(M/S)':>9s} | Criteria"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        if not r.get("complete"):
            print(f"{r['cfg']:22s} | INCOMPLETE (mosi={r.get('mosi_n',0)}, sims={r.get('sims_n',0)})")
            continue
        m_mae = f"{r['mosi_mae_mean']:.4f}±{r['mosi_mae_std']:.4f}"
        s_mae = f"{r['sims_mae_mean']:.4f}±{r['sims_mae_std']:.4f}"
        nb = f"{r['mosi_actNB_M']:.2f}/{r['sims_actNB_M']:.2f}"
        sec = f"{r['mosi_train_sec_mean']:.0f}/{r['sims_train_sec_mean']:.0f}"
        print(
            f"{r['cfg']:22s} | {m_mae:15s} {r['mosi_vs_C111_rel_pct']:+5.2f}% {r['mosi_high_mean']:.4f} {r['mosi_corr_mean']:.4f} | "
            f"{s_mae:15s} {r['sims_vs_C111_rel_pct']:+5.2f}% {r['sims_ext_mean']:.4f} {r['sims_corr_mean']:.4f} | "
            f"{r['overall_score_pct']:+6.2f}% | {nb:>11s} | {sec:>9s} | {r['criteria']}"
        )


def save_csv(path, rows):
    if not rows:
        return
    keys = [k for k in rows[0].keys() if not isinstance(rows[0][k], (dict, list))]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["internal", "5seed", "both"], default="both")
    ap.add_argument("--five_seed_configs", type=str, default="")
    args = ap.parse_args()

    runs = load_runs([
        os.path.join(CONV_DIR, "phase1_factorial"),
        os.path.join(CONV_DIR, "phase2_internal"),
        os.path.join(CONV_DIR, "phase2_5seed"),
    ])
    print(f"Loaded {len(runs)} strictly validation-only completed runs (0 test keys verified).")

    if args.mode in ("internal", "both"):
        seeds2 = [1111, 1112]
        p2a_cfgs = ["C000", "P2A_C000_d4", "P2A_C100_plain", "C100"]
        p2b_cfgs = ["C000", "C010", "P2B_C010_comp_only", "P2B_C010_no_rel", "P2B_C010_no_rec", "P2B_C010_no_distill", "C011", "P2B_C011_comp_rec"]
        p2c_cfgs = ["C010", "C011", "P2C_C011_no_rank", "P2C_C011_no_gate", "P2C_C011_learned_route", "C111"]
        all_cfgs = [
            "C000", "C100", "C010", "C011", "C111",
            "P2A_C000_d4", "P2A_C100_plain",
            "P2B_C010_comp_only", "P2B_C010_no_rel", "P2B_C010_no_rec", "P2B_C010_no_distill", "P2B_C011_comp_rec",
            "P2C_C011_no_rank", "P2C_C011_no_gate", "P2C_C011_learned_route",
        ]
        print_table("GROUP P2A: Decoupling C100 Depth & Bias Confound (seeds 1111, 1112)", summarize_configs(runs, p2a_cfgs, seeds2))
        print_table("GROUP P2B: Pruning Factor D Internal Losses (seeds 1111, 1112)", summarize_configs(runs, p2b_cfgs, seeds2))
        print_table("GROUP P2C: Dissecting Factor U on C011 (seeds 1111, 1112)", summarize_configs(runs, p2c_cfgs, seeds2))

        all_rows = summarize_configs(runs, all_cfgs, seeds2)
        all_rows_sorted = sorted(all_rows, key=lambda r: r["overall_score_pct"] if not math.isnan(r["overall_score_pct"]) else 999.0)
        print_table("ALL PHASE 1 ANCHORS + PHASE 2 INTERNAL RANKED BY OVERALL_SCORE (seeds 1111, 1112)", all_rows_sorted)

        save_csv(os.path.join(CONV_DIR, "phase2_internal_summary.csv"), all_rows_sorted)
        with open(os.path.join(CONV_DIR, "phase2_internal_summary.json"), "w") as f:
            json.dump(all_rows_sorted, f, indent=2)

    if args.mode in ("5seed", "both"):
        seeds5 = [1111, 1112, 1113, 1114, 1115]
        if args.five_seed_configs:
            cfgs5 = [c.strip() for c in args.five_seed_configs.split(",") if c.strip()]
        else:
            # Auto-detect configs with at least 1 run in seed >= 1113
            cfgs5 = sorted({cfg for (cfg, ds, s) in runs.keys() if s >= 1113})
        if cfgs5:
            rows5 = summarize_configs(runs, cfgs5, seeds5)
            rows5_sorted = sorted(rows5, key=lambda r: r["overall_score_pct"] if not math.isnan(r["overall_score_pct"]) else 999.0)
            print_table("GROUP P2D: 5-SEED VALIDATION CONFIRMATION (seeds 1111-1115)", rows5_sorted)
            print("\n--- 5-Seed Paired Statistical Tests vs C111 and C000 ---")
            for r in rows5_sorted:
                if not r.get("complete"):
                    continue
                print(
                    f"{r['cfg']:22s} | MOSI vs C111: gain={r['mosi_vs_C111_gain_mean']:+.4f}±{r['mosi_vs_C111_gain_std']:.4f} "
                    f"(wins={r['mosi_vs_C111_wins']}, p={r['mosi_vs_C111_p']:.4f}) | "
                    f"vs C000: gain={r['mosi_vs_C000_gain_mean']:+.4f} (wins={r['mosi_vs_C000_wins']}, p={r['mosi_vs_C000_p']:.4f})"
                )
                print(
                    f"{'':22s} | SIMS vs C111: gain={r['sims_vs_C111_gain_mean']:+.4f}±{r['sims_vs_C111_gain_std']:.4f} "
                    f"(wins={r['sims_vs_C111_wins']}, p={r['sims_vs_C111_p']:.4f}) | "
                    f"vs C000: gain={r['sims_vs_C000_gain_mean']:+.4f} (wins={r['sims_vs_C000_wins']}, p={r['sims_vs_C000_p']:.4f})"
                )
            save_csv(os.path.join(CONV_DIR, "phase2_5seed_summary.csv"), rows5_sorted)
            with open(os.path.join(CONV_DIR, "phase2_5seed_summary.json"), "w") as f:
                json.dump(rows5_sorted, f, indent=2)


if __name__ == "__main__":
    main()
