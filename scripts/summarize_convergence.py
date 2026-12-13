"""
Phase 1 Controlled Convergence Statistical Analysis & Artifact Generator (Sections 14-19).

Produces:
  - results/convergence/phase1_summary.csv
  - results/convergence/phase1_summary.json
  - results/convergence/main_effects.csv
  - results/convergence/interaction_effects.csv

Strictly verifies zero test-set contamination across all loaded JSON files.
"""
import os
import csv
import json
import numpy as np

ROOT = "/mnt/sda/ubuntu/lkx/papers/paper_fre1"
CONV_DIR = os.path.join(ROOT, "results/convergence")
FAC_DIR = os.path.join(CONV_DIR, "phase1_factorial")

CONFIGS = ["C000", "C100", "C010", "C001", "C110", "C101", "C011", "C111"]
DATASETS = ["mosi", "sims"]
SEEDS = [1111, 1112]


def load_all():
    data = {}  # data[(ds, seed, cfg)] = json dict
    for ds in DATASETS:
        for seed in SEEDS:
            for cfg in CONFIGS:
                p = os.path.join(FAC_DIR, f"{cfg}_{ds}_s{seed}.json")
                if not os.path.exists(p):
                    continue
                d = json.load(open(p))
                assert "test" not in d, f"CRITICAL VIOLATION: test key found in {p}"
                assert d.get("status") == "completed", f"Incomplete run: {p}"
                data[(ds, seed, cfg)] = d
    return data


def get_val(d, metric="MAE", band=None):
    if band is None:
        return float(d["architecture_selection_metrics"][metric])
    return float(d["band_metrics"][band][metric])


def main():
    data = load_all()
    print(f"Loaded {len(data)}/32 completed validation-only factorial JSONs (0 test keys verified).")

    # 1. Per-config summary per dataset + cross-dataset Overall_Score
    summary = {"per_dataset": {}, "cross_dataset": {}, "per_run": {}, "main_effects": {}, "interactions": {}}
    csv_rows = []

    for ds in DATASETS:
        summary["per_dataset"][ds] = {}
        c111_maes = [get_val(data[(ds, s, "C111")], "MAE") for s in SEEDS if (ds, s, "C111") in data]
        c111_mean = float(np.mean(c111_maes)) if c111_maes else None

        for cfg in CONFIGS:
            runs = [data[(ds, s, cfg)] for s in SEEDS if (ds, s, cfg) in data]
            if not runs:
                continue
            r_bit, d_bit, u_bit = int(cfg[1]), int(cfg[2]), int(cfg[3])

            def arr(fn):
                vals = [fn(x) for x in runs]
                return {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=0)), "vals": vals}

            arch_mae = arr(lambda x: get_val(x, "MAE"))
            arch_corr = arr(lambda x: get_val(x, "Corr"))
            ckpt_mae = arr(lambda x: float(x["checkpoint_selection_metrics"]["MAE"]))
            clean_mae = arr(lambda x: get_val(x, "MAE", "clean_0.0"))
            low_mae = arr(lambda x: get_val(x, "MAE", "low_0.1_0.3"))
            med_mae = arr(lambda x: get_val(x, "MAE", "medium_0.4_0.6"))
            high_mae = arr(lambda x: get_val(x, "MAE", "high_0.7_0.9"))
            ext_mae = arr(lambda x: get_val(x, "MAE", "extreme_0.8_0.9"))
            secs = arr(lambda x: float(x["training_seconds"]))
            best_eps = [int(x["best_val_epoch"]) for x in runs]
            ckpt_types = [x["checkpoint_type"] for x in runs]

            if ds == "mosi":
                acc2 = arr(lambda x: get_val(x, "Has0_acc_2"))
                non0_acc2 = arr(lambda x: get_val(x, "Non0_acc_2"))
                acc5 = arr(lambda x: get_val(x, "Mult_acc_5"))
                acc_fine = arr(lambda x: get_val(x, "Mult_acc_7"))
                f1 = arr(lambda x: get_val(x, "Has0_F1"))
            else:
                acc2 = arr(lambda x: get_val(x, "Mult_acc_2"))
                non0_acc2 = None
                acc5 = arr(lambda x: get_val(x, "Mult_acc_5"))
                acc_fine = arr(lambda x: get_val(x, "Mult_acc_3"))
                f1 = arr(lambda x: get_val(x, "F1_true"))

            # Paired relative change vs same-seed C111
            rel_vs_c111_vals = []
            for s in SEEDS:
                if (ds, s, cfg) in data and (ds, s, "C111") in data:
                    m_c = get_val(data[(ds, s, cfg)], "MAE")
                    m_ref = get_val(data[(ds, s, "C111")], "MAE")
                    rel_vs_c111_vals.append((m_c - m_ref) / m_ref)
            rel_mean = float(np.mean(rel_vs_c111_vals)) if rel_vs_c111_vals else None

            entry = {
                "config": cfg, "R": r_bit, "D": d_bit, "U": u_bit, "n_seeds": len(runs),
                "ckpt_sel_MAE": ckpt_mae,
                "arch_MAE": arch_mae, "arch_Corr": arch_corr,
                "Acc2": acc2, "Non0_Acc2": non0_acc2, "Acc5": acc5,
                "Acc7_or_Acc3": acc_fine, "F1": f1,
                "clean_MAE": clean_mae, "low_MAE": low_mae, "medium_MAE": med_mae,
                "high_MAE": high_mae, "extreme_MAE": ext_mae,
                "rel_MAE_change_vs_C111": rel_mean,
                "rel_MAE_change_per_seed": rel_vs_c111_vals,
                "total_parameters": int(runs[0]["total_parameters"]),
                "non_bert_parameters": int(runs[0]["non_bert_parameters"]),
                "active_parameters": int(runs[0]["active_parameters"]),
                "active_non_bert_parameters": int(runs[0]["active_non_bert_parameters"]),
                "training_seconds": secs,
                "best_val_epochs": best_eps,
                "checkpoint_types": ckpt_types,
            }
            summary["per_dataset"][ds][cfg] = entry

            # Per-rate average across seeds
            per_r = {}
            for i in range(10):
                rk = f"{i/10:.1f}"
                per_r[rk] = round(float(np.mean([float(x["per_rate_metrics"][rk]["MAE"]) for x in runs])), 4)
            entry["per_rate_MAE"] = per_r

            csv_rows.append({
                "dataset": ds, "config": cfg, "R": r_bit, "D": d_bit, "U": u_bit, "n_seeds": len(runs),
                "ckpt_sel_MAE_mean": round(ckpt_mae["mean"], 4),
                "arch_MAE_mean": round(arch_mae["mean"], 4), "arch_MAE_std": round(arch_mae["std"], 4),
                "arch_MAE_s1111": round(arch_mae["vals"][0], 4) if len(arch_mae["vals"]) >= 1 else "",
                "arch_MAE_s1112": round(arch_mae["vals"][1], 4) if len(arch_mae["vals"]) >= 2 else "",
                "arch_Corr_mean": round(arch_corr["mean"], 4), "arch_Corr_std": round(arch_corr["std"], 4),
                "Acc2_mean": round(acc2["mean"], 2),
                "Acc5_mean": round(acc5["mean"], 2),
                "Acc7_or_Acc3_mean": round(acc_fine["mean"], 2),
                "F1_mean": round(f1["mean"], 2),
                "clean_MAE": round(clean_mae["mean"], 4),
                "low_MAE": round(low_mae["mean"], 4),
                "medium_MAE": round(med_mae["mean"], 4),
                "high_MAE": round(high_mae["mean"], 4),
                "extreme_MAE": round(ext_mae["mean"], 4),
                "rel_MAE_change_pct": round(100.0 * rel_mean, 3) if rel_mean is not None else "",
                "total_params": entry["total_parameters"],
                "non_bert_params": entry["non_bert_parameters"],
                "active_non_bert_params": entry["active_non_bert_parameters"],
                "train_sec_mean": round(secs["mean"], 1),
                "best_epochs": "/".join(map(str, best_eps)),
                "ckpt_types": "/".join(ckpt_types),
            })

    # Save per-run table too
    for (ds, s, cfg), d in sorted(data.items()):
        summary["per_run"][f"{cfg}_{ds}_s{s}"] = {
            "best_val_epoch": d["best_val_epoch"],
            "checkpoint_type": d["checkpoint_type"],
            "ckpt_sel_MAE": d["checkpoint_selection_metrics"]["MAE"],
            "arch_MAE": d["architecture_selection_metrics"]["MAE"],
            "arch_Corr": d["architecture_selection_metrics"]["Corr"],
            "per_mask_seed_MAE": {k: v["MAE"] for k, v in d["per_mask_seed_avg"].items()},
            "loss_at_best_ep": d["loss_diagnostics"]["at_best_val_epoch"],
            "training_seconds": d["training_seconds"],
        }

    # 2. Cross-dataset Overall Score
    for cfg in CONFIGS:
        if cfg in summary["per_dataset"]["mosi"] and cfg in summary["per_dataset"]["sims"]:
            rm = summary["per_dataset"]["mosi"][cfg]["rel_MAE_change_vs_C111"]
            rs = summary["per_dataset"]["sims"][cfg]["rel_MAE_change_vs_C111"]
            if rm is not None and rs is not None:
                summary["cross_dataset"][cfg] = {
                    "rel_mosi": round(rm, 6),
                    "rel_sims": round(rs, 6),
                    "overall_score": round(0.5 * rm + 0.5 * rs, 6),
                    "overall_score_pct": round(100.0 * (0.5 * rm + 0.5 * rs), 3),
                    "mosi_MAE": round(summary["per_dataset"]["mosi"][cfg]["arch_MAE"]["mean"], 4),
                    "sims_MAE": round(summary["per_dataset"]["sims"][cfg]["arch_MAE"]["mean"], 4),
                    "active_nb_mosi_M": round(summary["per_dataset"]["mosi"][cfg]["active_non_bert_parameters"] / 1e6, 3),
                    "active_nb_sims_M": round(summary["per_dataset"]["sims"][cfg]["active_non_bert_parameters"] / 1e6, 3),
                }

    # 3. Main Effects (exact paired Gain = MAE_without - MAE_with over all 4 combinations of other 2 factors)
    me_rows = []
    for ds in DATASETS:
        summary["main_effects"][ds] = {}
        for factor in ("R", "D", "U"):
            seed_gains = {}
            all_pair_details = []
            for s in SEEDS:
                pairs = []
                for a in (0, 1):
                    for b in (0, 1):
                        if factor == "R":
                            c0, c1 = f"C0{a}{b}", f"C1{a}{b}"
                            ctx = f"D={a},U={b}"
                        elif factor == "D":
                            c0, c1 = f"C{a}0{b}", f"C{a}1{b}"
                            ctx = f"R={a},U={b}"
                        else:
                            c0, c1 = f"C{a}{b}0", f"C{a}{b}1"
                            ctx = f"R={a},D={b}"
                        if (ds, s, c0) in data and (ds, s, c1) in data:
                            m0 = get_val(data[(ds, s, c0)], "MAE")
                            m1 = get_val(data[(ds, s, c1)], "MAE")
                            h0 = get_val(data[(ds, s, c0)], "MAE", "high_0.7_0.9")
                            h1 = get_val(data[(ds, s, c1)], "MAE", "high_0.7_0.9")
                            e0 = get_val(data[(ds, s, c0)], "MAE", "extreme_0.8_0.9")
                            e1 = get_val(data[(ds, s, c1)], "MAE", "extreme_0.8_0.9")
                            corr0 = get_val(data[(ds, s, c0)], "Corr")
                            corr1 = get_val(data[(ds, s, c1)], "Corr")
                            pairs.append({
                                "seed": s, "context": ctx, "c0": c0, "c1": c1,
                                "gain_MAE": m0 - m1, "gain_high_MAE": h0 - h1,
                                "gain_extreme_MAE": e0 - e1, "gain_Corr": corr1 - corr0,
                            })
                            all_pair_details.append(pairs[-1])
                if pairs:
                    seed_gains[str(s)] = {
                        "mean_gain_MAE": float(np.mean([p["gain_MAE"] for p in pairs])),
                        "mean_gain_high_MAE": float(np.mean([p["gain_high_MAE"] for p in pairs])),
                        "mean_gain_extreme_MAE": float(np.mean([p["gain_extreme_MAE"] for p in pairs])),
                        "mean_gain_Corr": float(np.mean([p["gain_Corr"] for p in pairs])),
                    }
                    me_rows.append({
                        "dataset": ds, "factor": factor, "seed": str(s),
                        "gain_MAE": round(seed_gains[str(s)]["mean_gain_MAE"], 5),
                        "gain_high_MAE": round(seed_gains[str(s)]["mean_gain_high_MAE"], 5),
                        "gain_extreme_MAE": round(seed_gains[str(s)]["mean_gain_extreme_MAE"], 5),
                        "gain_Corr": round(seed_gains[str(s)]["mean_gain_Corr"], 5),
                    })
            if seed_gains:
                ov_mae = float(np.mean([v["mean_gain_MAE"] for v in seed_gains.values()]))
                ov_high = float(np.mean([v["mean_gain_high_MAE"] for v in seed_gains.values()]))
                ov_ext = float(np.mean([v["mean_gain_extreme_MAE"] for v in seed_gains.values()]))
                ov_corr = float(np.mean([v["mean_gain_Corr"] for v in seed_gains.values()]))
                me_rows.append({
                    "dataset": ds, "factor": factor, "seed": "mean",
                    "gain_MAE": round(ov_mae, 5), "gain_high_MAE": round(ov_high, 5),
                    "gain_extreme_MAE": round(ov_ext, 5), "gain_Corr": round(ov_corr, 5),
                })
                summary["main_effects"][ds][factor] = {
                    "mean_gain_MAE": round(ov_mae, 5),
                    "mean_gain_high_MAE": round(ov_high, 5),
                    "mean_gain_extreme_MAE": round(ov_ext, 5),
                    "mean_gain_Corr": round(ov_corr, 5),
                    "per_seed": seed_gains,
                    "pairs": all_pair_details,
                }

    # 4. Interaction Effects (R x D, R x U, D x U, R x D x U)
    # Positive interaction = synergy (additional MAE reduction when both factors are ON together)
    int_rows = []
    for ds in DATASETS:
        summary["interactions"][ds] = {}
        # Compute seed-averaged MAE dict for all 8 configs
        if not all(cfg in summary["per_dataset"][ds] for cfg in CONFIGS):
            continue
        def M(c, seed=None):
            if seed is None:
                return summary["per_dataset"][ds][c]["arch_MAE"]["mean"]
            return get_val(data[(ds, seed, c)], "MAE")

        for s_tag in [1111, 1112, "mean"]:
            s_arg = None if s_tag == "mean" else s_tag
            if s_arg is not None and not all((ds, s_arg, c) in data for c in CONFIGS):
                continue
            # R gain without D vs with D (averaged over U=0,1)
            r_no_d = 0.5 * ((M("C000", s_arg) - M("C100", s_arg)) + (M("C001", s_arg) - M("C101", s_arg)))
            r_with_d = 0.5 * ((M("C010", s_arg) - M("C110", s_arg)) + (M("C011", s_arg) - M("C111", s_arg)))
            int_rd = r_with_d - r_no_d  # positive => D amplifies R (synergy); negative => redundancy/conflict

            # R gain without U vs with U (averaged over D=0,1)
            r_no_u = 0.5 * ((M("C000", s_arg) - M("C100", s_arg)) + (M("C010", s_arg) - M("C110", s_arg)))
            r_with_u = 0.5 * ((M("C001", s_arg) - M("C101", s_arg)) + (M("C011", s_arg) - M("C111", s_arg)))
            int_ru = r_with_u - r_no_u

            # D gain without U vs with U (averaged over R=0,1)
            d_no_u = 0.5 * ((M("C000", s_arg) - M("C010", s_arg)) + (M("C100", s_arg) - M("C110", s_arg)))
            d_with_u = 0.5 * ((M("C001", s_arg) - M("C011", s_arg)) + (M("C101", s_arg) - M("C111", s_arg)))
            int_du = d_with_u - d_no_u

            # 3-way R x D x U = (R x D | U=1) - (R x D | U=0)
            rd_u0 = (M("C010", s_arg) - M("C110", s_arg)) - (M("C000", s_arg) - M("C100", s_arg))
            rd_u1 = (M("C011", s_arg) - M("C111", s_arg)) - (M("C001", s_arg) - M("C101", s_arg))
            int_rdu = rd_u1 - rd_u0

            for iname, cond0, cond1, val in [
                ("R_x_D", r_no_d, r_with_d, int_rd),
                ("R_x_U", r_no_u, r_with_u, int_ru),
                ("D_x_U", d_no_u, d_with_u, int_du),
                ("R_x_D_x_U", rd_u0, rd_u1, int_rdu),
            ]:
                int_rows.append({
                    "dataset": ds, "interaction": iname, "seed": str(s_tag),
                    "cond_off": round(cond0, 5), "cond_on": round(cond1, 5),
                    "synergy_delta": round(val, 5),
                })
                if s_tag == "mean":
                    summary["interactions"][ds][iname] = {
                        "cond_off": round(cond0, 5), "cond_on": round(cond1, 5), "synergy_delta": round(val, 5)
                    }

    # Write CSVs & JSON
    if csv_rows:
        with open(os.path.join(CONV_DIR, "phase1_summary.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            w.writeheader()
            w.writerows(csv_rows)
    if me_rows:
        with open(os.path.join(CONV_DIR, "main_effects.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(me_rows[0].keys()))
            w.writeheader()
            w.writerows(me_rows)
    if int_rows:
        with open(os.path.join(CONV_DIR, "interaction_effects.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(int_rows[0].keys()))
            w.writeheader()
            w.writerows(int_rows)
    with open(os.path.join(CONV_DIR, "phase1_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # Pretty console readout
    print("\n=== CROSS-DATASET RANKING (Overall_Score = 0.5*Rel_MOSI + 0.5*Rel_SIMS, LOWER IS BETTER) ===")
    for cfg, v in sorted(summary["cross_dataset"].items(), key=lambda kv: kv[1]["overall_score"]):
        print(
            f"  {cfg} | MOSI={v['mosi_MAE']:.4f} ({100*v['rel_mosi']:+6.2f}%) | "
            f"SIMS={v['sims_MAE']:.4f} ({100*v['rel_sims']:+6.2f}%) | "
            f"Overall={v['overall_score_pct']:+6.2f}% | ActiveNB={v['active_nb_mosi_M']:.2f}/{v['active_nb_sims_M']:.2f}M"
        )
    print("\n=== MAIN EFFECTS (Gain = MAE_without - MAE_with; POSITIVE = BENEFICIAL) ===")
    for ds in DATASETS:
        print(f"  [{ds.upper()}]")
        for f_k, fv in summary["main_effects"].get(ds, {}).items():
            s11 = fv["per_seed"].get("1111", {}).get("mean_gain_MAE", float("nan"))
            s12 = fv["per_seed"].get("1112", {}).get("mean_gain_MAE", float("nan"))
            print(f"    Factor {f_k}: MeanGain={fv['mean_gain_MAE']:+.5f} (s1111={s11:+.5f}, s1112={s12:+.5f}) | High={fv['mean_gain_high_MAE']:+.5f} | Ext={fv['mean_gain_extreme_MAE']:+.5f} | Corr={fv['mean_gain_Corr']:+.5f}")
    print("\n=== INTERACTION EFFECTS (Positive = Synergy, Negative = Redundancy/Conflict) ===")
    for ds in DATASETS:
        print(f"  [{ds.upper()}]")
        for ik, iv in summary["interactions"].get(ds, {}).items():
            print(f"    {ik:10s}: cond_off={iv['cond_off']:+.5f} -> cond_on={iv['cond_on']:+.5f} | Synergy={iv['synergy_delta']:+.5f}")


if __name__ == "__main__":
    main()
