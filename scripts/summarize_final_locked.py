"""
Final Aggregation & Publication-Grade Figure Generator for:
1) Phase 3 MOSEI 3-Seed Validation Confirmation (strictly val-only)
2) Frozen One-Shot Unified Test-Set Evaluation (Protocol A / B / C) across MOSI (5s), CH-SIMS (5s), MOSEI (3s)
   compared apples-to-apples against historical baselines (RECAP, LNLN, Baseline-MMT, Historical CARE-MSA).
"""
import os
import glob
import json
import math
import csv
import argparse
import numpy as np
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = "/mnt/sda/ubuntu/lkx/papers/paper_fre1"
CONV_DIR = os.path.join(ROOT, "results/convergence")
FIG_DIR = os.path.join(CONV_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def mean_std(vals):
    arr = np.asarray(vals, dtype=float)
    if len(arr) == 0:
        return float("nan"), float("nan")
    if len(arr) == 1:
        return float(arr[0]), 0.0
    return float(np.mean(arr)), float(np.std(arr, ddof=1))


def paired_stats(a_vals, b_vals, higher_is_better=False):
    # gain > 0 means A is better than B
    a = np.asarray(a_vals, dtype=float)
    b = np.asarray(b_vals, dtype=float)
    diff = (a - b) if higher_is_better else (b - a)
    m, sd = mean_std(diff)
    wins = int(np.sum(diff > 0))
    _, p = stats.ttest_1samp(diff, 0.0) if len(diff) >= 2 else (float("nan"), float("nan"))
    return m, sd, wins, len(diff), float(p)


def summarize_mosei_val():
    val_dir = os.path.join(CONV_DIR, "phase3_mosei_val")
    cfgs = ["C000", "C111", "C011", "P2B_C011_comp_rec"]
    seeds = [1111, 1112, 1113]
    runs = {}
    for fp in sorted(glob.glob(os.path.join(val_dir, "*.json"))):
        d = json.load(open(fp))
        if d.get("status") == "completed":
            assert "test" not in d, f"Unexpected test key in val file {fp}"
            runs[(d["full_config"]["config_name"], int(d["training_seed"]))] = d

    print("\n================ MOSEI 3-SEED VALIDATION CONFIRMATION (10r x 2ms, STRICTLY VAL-ONLY) ================")
    hdr = f"{'Config':20s} | {'MAE (mean±std)':15s} | {'Clean':>6s} {'Low':>6s} {'Med':>6s} {'High':>6s} {'Ext':>6s} | {'Corr':>6s} {'Acc2':>5s} {'Acc5':>5s} {'Acc7':>5s} | {'ActNB':>5s} | {'UncLoss':>7s}"
    print(hdr)
    print("-" * len(hdr))
    summary = {}
    for cfg in cfgs:
        rs = [runs[(cfg, s)] for s in seeds if (cfg, s) in runs]
        if len(rs) < 3:
            print(f"{cfg:20s} | INCOMPLETE ({len(rs)}/3)")
            continue
        maes = [r["architecture_selection_metrics"]["MAE"] for r in rs]
        corrs = [r["architecture_selection_metrics"]["Corr"] for r in rs]
        a2 = [r["architecture_selection_metrics"]["Has0_acc_2"] for r in rs]
        a5 = [r["architecture_selection_metrics"]["Mult_acc_5"] for r in rs]
        a7 = [r["architecture_selection_metrics"]["Mult_acc_7"] for r in rs]
        clean = [r["band_metrics"]["clean_0.0"]["MAE"] for r in rs]
        low = [r["band_metrics"]["low_0.1_0.3"]["MAE"] for r in rs]
        med = [r["band_metrics"]["medium_0.4_0.6"]["MAE"] for r in rs]
        high = [r["band_metrics"]["high_0.7_0.9"]["MAE"] for r in rs]
        ext = [r["band_metrics"]["extreme_0.8_0.9"]["MAE"] for r in rs]
        unc_vals = [
            r["loss_diagnostics"]["at_best_val_epoch"]["uncertainty_loss"]
            for r in rs
            if isinstance(r["loss_diagnostics"]["at_best_val_epoch"].get("uncertainty_loss"), (int, float))
        ]
        unc_str = f"{np.mean(unc_vals):+7.4f}" if unc_vals else "     --"
        act_nb = rs[0]["active_non_bert_parameters"] / 1e6
        m_mae, s_mae = mean_std(maes)
        print(
            f"{cfg:20s} | {m_mae:.4f}±{s_mae:.4f}   | {np.mean(clean):.4f} {np.mean(low):.4f} {np.mean(med):.4f} {np.mean(high):.4f} {np.mean(ext):.4f} | "
            f"{np.mean(corrs):.4f} {np.mean(a2):5.2f} {np.mean(a5):5.2f} {np.mean(a7):5.2f} | {act_nb:4.2f}M | {unc_str}"
        )
        print(f"   per-seed MAE: {[round(x, 4) for x in maes]} | best_ep: {[(r['best_val_epoch'], r['checkpoint_type']) for r in rs]}")
        summary[cfg] = {
            "maes": maes, "corrs": corrs, "high": high, "ext": ext,
            "mae_mean": m_mae, "mae_std": s_mae, "corr_mean": float(np.mean(corrs)),
            "unc_mean": float(np.mean(unc_vals)) if unc_vals else None,
        }

    print("\n--- MOSEI 3-Seed Validation Paired Comparisons ---")
    for a, b in [("C111", "C000"), ("C011", "C000"), ("P2B_C011_comp_rec", "C000"),
                 ("C011", "C111"), ("P2B_C011_comp_rec", "C111"), ("P2B_C011_comp_rec", "C011")]:
        if a in summary and b in summary:
            gm, _, wm, n, pm = paired_stats(summary[a]["maes"], summary[b]["maes"], False)
            gh, _, wh, _, ph = paired_stats(summary[a]["high"], summary[b]["high"], False)
            gc, _, wc, _, pc = paired_stats(summary[a]["corrs"], summary[b]["corrs"], True)
            print(f"{a:18s} vs {b:6s} | MAE:{gm:+.4f}({wm}/{n},p={pm:.3f}) High:{gh:+.4f}({wh}/{n},p={ph:.3f}) Corr:{gc:+.4f}({wc}/{n},p={pc:.3f})")

    with open(os.path.join(CONV_DIR, "phase3_mosei_val_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def load_test_results():
    # Returns dict[(method, ds, seed)] = json_obj
    res = {}
    # 1. Historical baselines from results/final
    hist_map = {
        "mmt": "Baseline-MMT",
        "lnln": "LNLN",
        "recap": "RECAP",
        "care_msa": "CARE-MSA(hist)",
    }
    for fp in sorted(glob.glob(os.path.join(ROOT, "results/final/*.json"))):
        base = os.path.basename(fp).replace(".json", "")
        d = json.load(open(fp))
        if "test" not in d:
            continue
        ds = d["dataset"]
        seed = int(d["seed"])
        mname = None
        for pref, label in hist_map.items():
            if base.startswith(pref + "_"):
                mname = label
                break
        if mname:
            res[(mname, ds, seed)] = d

    # 2. Frozen One-Shot Convergence Models
    locked_dir = os.path.join(CONV_DIR, "final_locked_test")
    for fp in sorted(glob.glob(os.path.join(locked_dir, "*_test.json"))):
        d = json.load(open(fp))
        if d.get("status") != "completed":
            continue
        res[(d["config_name"], d["dataset"], int(d["training_seed"]))] = d
    return res


def summarize_final_test():
    res = load_test_results()
    if not any(k[0] in ("C000", "C111", "C011", "P2B_C011_comp_rec") for k in res.keys()):
        print("\n[INFO] No final_locked_test JSONs found yet — skipping test summary.")
        return

    all_summary = {}
    ds_cfg = {
        "mosi": (["RECAP", "LNLN", "Baseline-MMT", "C000", "P2A_C100_plain", "C111", "C011", "P2B_C011_comp_rec"], [1111, 1112, 1113, 1114, 1115]),
        "sims": (["RECAP", "LNLN", "Baseline-MMT", "C000", "P2A_C100_plain", "C111", "C011", "P2B_C011_comp_rec"], [1111, 1112, 1113, 1114, 1115]),
        "mosei": (["LNLN", "Baseline-MMT", "C000", "C111", "C011", "P2B_C011_comp_rec"], [1111, 1112, 1113]),
    }

    for ds, (methods, default_seeds) in ds_cfg.items():
        all_summary[ds] = {}
        print(f"\n==================== FINAL LOCKED TEST RESULTS: {ds.upper()} ====================")
        hdr = (
            f"{'Method':20s} | {'N':>2s} | {'ProtoA MAE':15s} {'Clean':>6s} {'High':>6s} {'Ext':>6s} {'Corr':>6s} {'Acc2':>5s} {'F1':>5s} {'Acc5':>5s} {'Acc7/3':>6s} | "
            f"{'ProtoB MAE':13s} | {'ProtoC MAE':13s}"
        )
        print(hdr)
        print("-" * len(hdr))

        for m in methods:
            avail_seeds = [s for s in default_seeds if (m, ds, s) in res]
            if not avail_seeds:
                continue
            rs = [res[(m, ds, s)] for s in avail_seeds]
            pa_mae = [r["test"]["proto_A_avg"]["MAE"] for r in rs]
            pa_corr = [r["test"]["proto_A_avg"]["Corr"] for r in rs]
            a2_key = "Has0_acc_2" if ds != "sims" else "Mult_acc_2"
            f1_key = "Has0_F1" if ds != "sims" else "F1_true"
            extra_key = "Mult_acc_7" if ds != "sims" else "Mult_acc_3"
            pa_a2 = [r["test"]["proto_A_avg"][a2_key] for r in rs]
            pa_f1 = [r["test"]["proto_A_avg"][f1_key] for r in rs]
            pa_a5 = [r["test"]["proto_A_avg"]["Mult_acc_5"] for r in rs]
            pa_ex = [r["test"]["proto_A_avg"][extra_key] for r in rs]

            clean = [r["test"]["proto_A_per_r"]["0.0"]["MAE"] for r in rs]
            high = [np.mean([r["test"]["proto_A_per_r"][rk]["MAE"] for rk in ("0.7", "0.8", "0.9")]) for r in rs]
            ext = [np.mean([r["test"]["proto_A_per_r"][rk]["MAE"] for rk in ("0.8", "0.9")]) for r in rs]

            pb_mae = [r["test"]["proto_B_avg"]["MAE"] for r in rs]
            pc_mae = [r["test"]["proto_C_noisy"]["MAE"] for r in rs]

            ma, sa = mean_std(pa_mae)
            mb, sb = mean_std(pb_mae)
            mc, sc = mean_std(pc_mae)
            print(
                f"{m:20s} | {len(rs):2d} | {ma:.4f}±{sa:.4f}   {np.mean(clean):.4f} {np.mean(high):.4f} {np.mean(ext):.4f} "
                f"{np.mean(pa_corr):.4f} {np.mean(pa_a2):5.2f} {np.mean(pa_f1):5.2f} {np.mean(pa_a5):5.2f} {np.mean(pa_ex):6.2f} | "
                f"{mb:.4f}±{sb:.4f} | {mc:.4f}±{sc:.4f}"
            )

            # Store full per-r and per-case curves
            per_r_mae = {}
            per_r_corr = {}
            for r_idx in range(10):
                rk = f"{r_idx * 0.1:.1f}"
                per_r_mae[rk] = mean_std([r["test"]["proto_A_per_r"][rk]["MAE"] for r in rs])
                per_r_corr[rk] = mean_std([r["test"]["proto_A_per_r"][rk]["Corr"] for r in rs])

            cases = ["only_L", "only_A", "only_V", "drop_V", "drop_A", "drop_L"]
            per_case_mae = {c: mean_std([r["test"]["proto_B_per_case"][c]["MAE"] for r in rs]) for c in cases}

            all_summary[ds][m] = {
                "seeds": avail_seeds,
                "proto_A_mae": [ma, sa],
                "proto_A_mae_per_seed": pa_mae,
                "proto_A_corr": list(mean_std(pa_corr)),
                "proto_A_corr_per_seed": pa_corr,
                "proto_A_clean": float(np.mean(clean)),
                "proto_A_high": list(mean_std(high)),
                "proto_A_high_per_seed": high,
                "proto_A_ext": list(mean_std(ext)),
                "proto_A_ext_per_seed": ext,
                "proto_A_acc2": float(np.mean(pa_a2)),
                "proto_A_f1": float(np.mean(pa_f1)),
                "proto_A_acc5": float(np.mean(pa_a5)),
                "proto_A_extra": float(np.mean(pa_ex)),
                "proto_B_mae": [mb, sb],
                "proto_B_mae_per_seed": pb_mae,
                "proto_B_per_case": {c: list(v) for c, v in per_case_mae.items()},
                "proto_C_mae": [mc, sc],
                "proto_C_mae_per_seed": pc_mae,
                "proto_A_per_r_mae": {rk: list(v) for rk, v in per_r_mae.items()},
                "proto_A_per_r_corr": {rk: list(v) for rk, v in per_r_corr.items()},
            }

        # Print Protocol B per-case table
        print(f"\n--- Protocol B Modality-Subset Test MAE ({ds.upper()}) ---")
        cases = ["only_L", "only_A", "only_V", "drop_V", "drop_A", "drop_L"]
        print(f"{'Method':20s} | " + " | ".join(f"{c:>7s}" for c in cases) + " |   Avg")
        for m in methods:
            if m not in all_summary[ds]:
                continue
            pc_map = all_summary[ds][m]["proto_B_per_case"]
            vals = " | ".join(f"{pc_map[c][0]:7.4f}" for c in cases)
            print(f"{m:20s} | {vals} | {all_summary[ds][m]['proto_B_mae'][0]:.4f}")

        # Print Paired Statistical Tests on Test Set (same seeds)
        print(f"\n--- Paired Test-Set Comparisons ({ds.upper()}) ---")
        pairs = [
            ("P2B_C011_comp_rec", "Baseline-MMT"),
            ("C011", "Baseline-MMT"),
            ("P2B_C011_comp_rec", "C000"),
            ("C011", "C000"),
            ("C111", "C000"),
            ("P2B_C011_comp_rec", "C111"),
            ("C011", "C111"),
            ("P2B_C011_comp_rec", "C011"),
        ]
        if ds != "mosei":
            pairs.insert(0, ("P2B_C011_comp_rec", "RECAP"))
            pairs.append(("P2A_C100_plain", "C111"))
            pairs.append(("P2A_C100_plain", "C000"))

        for a, b in pairs:
            if a not in all_summary[ds] or b not in all_summary[ds]:
                continue
            common = sorted(set(all_summary[ds][a]["seeds"]) & set(all_summary[ds][b]["seeds"]))
            if len(common) < 2:
                continue
            ia = [all_summary[ds][a]["seeds"].index(s) for s in common]
            ib = [all_summary[ds][b]["seeds"].index(s) for s in common]
            ga, _, wa, n, pa_p = paired_stats(
                [all_summary[ds][a]["proto_A_mae_per_seed"][i] for i in ia],
                [all_summary[ds][b]["proto_A_mae_per_seed"][i] for i in ib],
                False,
            )
            gh, _, wh, _, ph_p = paired_stats(
                [all_summary[ds][a]["proto_A_high_per_seed"][i] for i in ia],
                [all_summary[ds][b]["proto_A_high_per_seed"][i] for i in ib],
                False,
            )
            gc, _, wc, _, pc_p = paired_stats(
                [all_summary[ds][a]["proto_A_corr_per_seed"][i] for i in ia],
                [all_summary[ds][b]["proto_A_corr_per_seed"][i] for i in ib],
                True,
            )
            gb, _, wb, _, pb_p = paired_stats(
                [all_summary[ds][a]["proto_B_mae_per_seed"][i] for i in ia],
                [all_summary[ds][b]["proto_B_mae_per_seed"][i] for i in ib],
                False,
            )
            print(
                f"{a:18s} vs {b:12s} (n={n}) | PA:{ga:+.4f}({wa}/{n},p={pa_p:.3f}) "
                f"High:{gh:+.4f}({wh}/{n},p={ph_p:.3f}) Corr:{gc:+.4f}({wc}/{n},p={pc_p:.3f}) "
                f"PB:{gb:+.4f}({wb}/{n},p={pb_p:.3f})"
            )

    with open(os.path.join(CONV_DIR, "final_locked_test_summary.json"), "w") as f:
        json.dump(all_summary, f, indent=2)

    generate_figures(all_summary)


def generate_figures(all_summary):
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "figure.dpi": 300,
    })

    styles = {
        "RECAP":            {"color": "#7f7f7f", "ls": ":",  "marker": "v", "lw": 1.6, "label": "RECAP (AAAI'26)"},
        "LNLN":             {"color": "#8c564b", "ls": "-.", "marker": "^", "lw": 1.6, "label": "LNLN"},
        "Baseline-MMT":     {"color": "#bcbd22", "ls": "--", "marker": "s", "lw": 1.6, "label": "Baseline-MMT"},
        "C000":             {"color": "#1f77b4", "ls": "--", "marker": "o", "lw": 1.8, "label": "C000 (Foundation)"},
        "C111":             {"color": "#ff7f0e", "ls": "-",  "marker": "D", "lw": 2.0, "label": "C111 (Full CARE-MSA)"},
        "C011":             {"color": "#2ca02c", "ls": "-",  "marker": "P", "lw": 2.2, "label": "C011 (R=0, Full D+U)"},
        "P2B_C011_comp_rec":{"color": "#d62728", "ls": "-",  "marker": "*", "lw": 2.5, "label": "CARE-Lite (C011-CompRec)"},
        "P2A_C100_plain":   {"color": "#9467bd", "ls": "-.", "marker": "X", "lw": 1.8, "label": "C100-Plain (Single-Branch)"},
    }

    # --- Figure 1: Protocol A Missing-Rate Degradation Curves (MAE & Corr across 3 datasets) ---
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 7.6), sharex=True)
    rates = [round(0.1 * i, 1) for i in range(10)]
    rkeys = [f"{r:.1f}" for r in rates]
    ds_titles = [("mosi", "CMU-MOSI (5 seeds)"), ("sims", "CH-SIMS (5 seeds)"), ("mosei", "CMU-MOSEI (3 seeds)")]

    for col, (ds, title) in enumerate(ds_titles):
        ax_m = axes[0, col]
        ax_c = axes[1, col]
        for m in ["RECAP", "Baseline-MMT", "C000", "C111", "C011", "P2B_C011_comp_rec"]:
            if m not in all_summary.get(ds, {}):
                continue
            st = styles[m]
            ym = [all_summary[ds][m]["proto_A_per_r_mae"][rk][0] for rk in rkeys]
            sm = [all_summary[ds][m]["proto_A_per_r_mae"][rk][1] for rk in rkeys]
            yc = [all_summary[ds][m]["proto_A_per_r_corr"][rk][0] for rk in rkeys]
            ax_m.plot(rates, ym, color=st["color"], ls=st["ls"], marker=st["marker"], lw=st["lw"], ms=5, label=st["label"])
            if m in ("C000", "P2B_C011_comp_rec"):
                ax_m.fill_between(rates, np.array(ym) - np.array(sm), np.array(ym) + np.array(sm), color=st["color"], alpha=0.10)
            ax_c.plot(rates, yc, color=st["color"], ls=st["ls"], marker=st["marker"], lw=st["lw"], ms=5, label=st["label"])
        ax_m.set_title(title, fontweight="bold")
        if col == 0:
            ax_m.set_ylabel("Test MAE (↓)")
            ax_c.set_ylabel("Test Pearson Corr (↑)")
        ax_c.set_xlabel("Missing Rate r")
        ax_c.set_xticks(rates)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=6, frameon=True, bbox_to_anchor=(0.5, 0.995))
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(FIG_DIR, "fig1_protocolA_curves.png"))
    fig.savefig(os.path.join(FIG_DIR, "fig1_protocolA_curves.pdf"))
    plt.close(fig)

    # --- Figure 2: Protocol B Modality-Subset Comparison ---
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    cases = ["only_L", "only_A", "only_V", "drop_V", "drop_A", "drop_L"]
    case_labels = ["L only", "A only", "V only", "L+A", "L+V", "A+V"]
    plot_methods = ["Baseline-MMT", "C000", "C111", "C011", "P2B_C011_comp_rec"]
    x = np.arange(len(cases))
    w = 0.16

    for col, (ds, title) in enumerate(ds_titles):
        ax = axes[col]
        avail = [m for m in plot_methods if m in all_summary.get(ds, {})]
        for i, m in enumerate(avail):
            st = styles[m]
            vals = [all_summary[ds][m]["proto_B_per_case"][c][0] for c in cases]
            offset = (i - (len(avail) - 1) / 2.0) * w
            ax.bar(x + offset, vals, width=w, color=st["color"], label=st["label"], alpha=0.88)
        ax.set_title(f"{title} — Protocol B", fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(case_labels, rotation=15)
        if col == 0:
            ax.set_ylabel("Test MAE (↓)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=True, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(os.path.join(FIG_DIR, "fig2_protocolB_subsets.png"))
    fig.savefig(os.path.join(FIG_DIR, "fig2_protocolB_subsets.pdf"))
    plt.close(fig)

    # --- Figure 3: Convergence Mechanism Diagnostic (R×U Uncertainty Loss Collapse vs Healthy Calibration) ---
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    # Panel A: Uncertainty loss across datasets (5-seed MOSI/SIMS, 3-seed MOSEI)
    ds_list = ["mosi", "sims", "mosei"]
    ds_lbls = ["MOSI (5s)", "CH-SIMS (5s)", "MOSEI (3s)"]
    diag_cfgs = ["C111", "C011", "P2B_C011_comp_rec"]
    unc_data = {c: [] for c in diag_cfgs}
    for ds in ds_list:
        dirs = [
            os.path.join(CONV_DIR, "phase1_factorial"),
            os.path.join(CONV_DIR, "phase2_internal"),
            os.path.join(CONV_DIR, "phase2_5seed"),
            os.path.join(CONV_DIR, "phase3_mosei_val"),
        ]
        seeds_use = [1111, 1112, 1113, 1114, 1115] if ds != "mosei" else [1111, 1112, 1113]
        loaded = {}
        for dpath in dirs:
            for fp in glob.glob(os.path.join(dpath, "*.json")):
                obj = json.load(open(fp))
                if obj.get("status") == "completed" and obj.get("dataset") == ds:
                    loaded[(obj["full_config"]["config_name"], int(obj["training_seed"]))] = obj
        for c in diag_cfgs:
            vals = [
                loaded[(c, s)]["loss_diagnostics"]["at_best_val_epoch"]["uncertainty_loss"]
                for s in seeds_use if (c, s) in loaded
            ]
            unc_data[c].append(float(np.mean(vals)) if vals else 0.0)

    x = np.arange(len(ds_list))
    w = 0.24
    for i, c in enumerate(diag_cfgs):
        st = styles[c]
        axes[0].bar(x + (i - 1) * w, unc_data[c], width=w, color=st["color"], label=st["label"], alpha=0.88)
    axes[0].axhline(0.0, color="black", lw=1.0, ls="--")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(ds_lbls)
    axes[0].set_ylabel("Best-Epoch Beta-NLL Uncertainty Loss")
    axes[0].set_ylim(-0.10, 0.74)
    axes[0].set_title("(a) R×U Conflict: Unimodal Uncertainty Collapse", fontweight="bold")
    axes[0].legend(loc="upper left", frameon=True)

    # Panel B: Cross-dataset 3-benchmark test relative MAE improvement over C000 (Foundation)
    comp_cfgs = ["C111", "C011", "P2B_C011_comp_rec"]
    x2 = np.arange(len(ds_list))
    for i, c in enumerate(comp_cfgs):
        st = styles[c]
        gains_pct = []
        for ds in ds_list:
            m_base = all_summary[ds]["C000"]["proto_A_mae"][0]
            m_cur = all_summary[ds][c]["proto_A_mae"][0]
            gains_pct.append((m_base - m_cur) / m_base * 100.0)
        axes[1].bar(x2 + (i - 1) * w, gains_pct, width=w, color=st["color"], label=st["label"], alpha=0.88)
    axes[1].axhline(0.0, color="black", lw=1.0, ls="--")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(ds_lbls)
    axes[1].set_ylabel("Test Protocol A MAE Gain vs C000 (%) ↑")
    axes[1].set_ylim(0.0, 2.55)
    axes[1].set_title("(b) Test Protocol A MAE Gain vs C000 (%)", fontweight="bold")
    axes[1].legend(loc="upper right", frameon=True)

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig3_mechanism_and_gains.png"))
    fig.savefig(os.path.join(FIG_DIR, "fig3_mechanism_and_gains.pdf"))
    plt.close(fig)

    print(f"\nSaved publication figures to {FIG_DIR}: fig1_protocolA_curves, fig2_protocolB_subsets, fig3_mechanism_and_gains (.png & .pdf)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["mosei_val", "test", "all"], default="all")
    args = ap.parse_args()
    if args.mode in ("mosei_val", "all"):
        summarize_mosei_val()
    if args.mode in ("test", "all"):
        summarize_final_test()


if __name__ == "__main__":
    main()
