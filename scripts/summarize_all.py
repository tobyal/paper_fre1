import os, sys, json, glob, math
import numpy as np

ROOT = "/mnt/sda/ubuntu/lkx/papers/paper_fre1/results"

def check_finite(obj, path=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            check_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            check_finite(v, f"{path}[{i}]")
    elif isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite value at {path}: {obj}")

def load_group(pattern):
    files = sorted(glob.glob(pattern))
    items = []
    for f in files:
        d = json.load(open(f))
        check_finite(d, f)
        d["_file"] = os.path.basename(f)
        items.append(d)
    return items

def agg_dict(dicts, keys):
    out = {}
    for k in keys:
        vals = [d[k] for d in dicts if k in d]
        if vals:
            out[k] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=0)),
                "n": len(vals),
            }
    return out

def fmt(stat, dec=4):
    if stat is None:
        return "—"
    if stat["n"] == 1:
        return f"{stat['mean']:.{dec}f}"
    return f"{stat['mean']:.{dec}f} ± {stat['std']:.{dec}f}"

def main():
    summary = {"final": {}, "per_r": {}, "per_b": {}, "ablations": {}, "waves": {}, "reliability": {}}
    methods = [
        ("CARE-MSA", "care_msa"),
        ("RECAP (AAAI'26)", "recap"),
        ("LNLN (NeurIPS'24)", "lnln"),
        ("Baseline-MMT", "mmt"),
    ]
    datasets = ["mosi", "sims", "mosei"]
    mosi_keys = ["MAE", "Corr", "Has0_acc_2", "Has0_F1", "Non0_acc_2", "Non0_F1", "Mult_acc_5", "Mult_acc_7"]
    sims_keys = ["MAE", "Corr", "Mult_acc_2", "Mult_acc_3", "Mult_acc_5", "F1_true", "F1_legacy"]

    print("=" * 100)
    print("1. MAIN MULTI-SEED BENCHMARK SUMMARY (results/final/)")
    print("=" * 100)
    for ds in datasets:
        mkeys = sims_keys if ds == "sims" else mosi_keys
        summary["final"][ds] = {}
        summary["per_r"][ds] = {}
        summary["per_b"][ds] = {}
        print(f"\n--- DATASET: {ds.upper()} ---")
        for label, prefix in methods:
            items = load_group(os.path.join(ROOT, "final", f"{prefix}_{ds}_s*.json"))
            if not items:
                continue
            n = len(items)
            val_agg = agg_dict([x["best_val_metrics"] for x in items], mkeys)
            pa_agg = agg_dict([x["test"]["proto_A_avg"] for x in items], mkeys)
            pb_agg = agg_dict([x["test"]["proto_B_avg"] for x in items], mkeys)
            pc_agg = agg_dict([x["test"]["proto_C_noisy"] for x in items], mkeys)
            secs = [x.get("total_seconds", 0.0) for x in items]
            eps = [x.get("best_val_epoch", 0) for x in items]
            p_nb = items[0].get("params_non_bert", None)
            p_tot = items[0].get("params_total", None)
            seeds = [x.get("seed") for x in items]

            summary["final"][ds][label] = {
                "n": n, "seeds": seeds,
                "val": val_agg, "proto_A": pa_agg, "proto_B": pb_agg, "proto_C": pc_agg,
                "seconds_mean": float(np.mean(secs)), "seconds_std": float(np.std(secs)),
                "best_epoch_mean": float(np.mean(eps)), "best_epochs": eps,
                "params_non_bert": p_nb, "params_total": p_tot,
            }

            # Per-r breakdown
            r_keys = sorted(items[0]["test"]["proto_A_per_r"].keys())
            summary["per_r"][ds][label] = {}
            for rk in r_keys:
                summary["per_r"][ds][label][rk] = agg_dict(
                    [x["test"]["proto_A_per_r"][rk] for x in items], mkeys
                )

            # Per-B breakdown
            b_keys = list(items[0]["test"]["proto_B_per_case"].keys())
            summary["per_b"][ds][label] = {}
            for bk in b_keys:
                summary["per_b"][ds][label][bk] = agg_dict(
                    [x["test"]["proto_B_per_case"][bk] for x in items], mkeys
                )

            if ds == "sims":
                print(
                    f"  {label:18s} (n={n}, {np.mean(secs):6.1f}s) | "
                    f"Val={fmt(val_agg['MAE'])} | "
                    f"A: MAE={fmt(pa_agg['MAE'])} Corr={fmt(pa_agg['Corr'])} "
                    f"Acc2={fmt(pa_agg['Mult_acc_2'],2)} Acc3={fmt(pa_agg['Mult_acc_3'],2)} "
                    f"Acc5={fmt(pa_agg['Mult_acc_5'],2)} F1t={fmt(pa_agg['F1_true'],2)} F1l={fmt(pa_agg['F1_legacy'],2)} | "
                    f"B={fmt(pb_agg['MAE'])} | C={fmt(pc_agg['MAE'])}"
                )
            else:
                print(
                    f"  {label:18s} (n={n}, {np.mean(secs):6.1f}s) | "
                    f"Val={fmt(val_agg['MAE'])} | "
                    f"A: MAE={fmt(pa_agg['MAE'])} Corr={fmt(pa_agg['Corr'])} "
                    f"H0A2={fmt(pa_agg['Has0_acc_2'],2)} N0A2={fmt(pa_agg['Non0_acc_2'],2)} "
                    f"H0F1={fmt(pa_agg['Has0_F1'],2)} A5={fmt(pa_agg['Mult_acc_5'],2)} A7={fmt(pa_agg['Mult_acc_7'],2)} | "
                    f"B={fmt(pb_agg['MAE'])} | C={fmt(pc_agg['MAE'])}"
                )

    print("\n" + "=" * 100)
    print("2. PER-MISSING-RATE PROTO A MAE (r=0.0..0.9)")
    print("=" * 100)
    for ds in datasets:
        print(f"\n--- {ds.upper()} Proto A MAE by r ---")
        header = f"  {'Method':18s} | " + " | ".join(f"{r:>6s}" for r in [f"r={i/10:.1f}" for i in range(10)]) + " |   Avg"
        print(header)
        for label, _ in methods:
            if label not in summary["per_r"][ds]:
                continue
            rks = sorted(summary["per_r"][ds][label].keys(), key=lambda x: float(x.replace("r=",""))); vals = [summary["per_r"][ds][label][rk]["MAE"]["mean"] for rk in rks]
            avg = summary["final"][ds][label]["proto_A"]["MAE"]["mean"]
            print(f"  {label:18s} | " + " | ".join(f"{v:6.4f}" for v in vals) + f" | {avg:6.4f}")

    print("\n" + "=" * 100)
    print("3. PROTOCOL B WHOLE-MODALITY BREAKDOWN (MAE)")
    print("=" * 100)
    b_order = ["only_L", "only_A", "only_V", "drop_V", "drop_A", "drop_L"]
    for ds in datasets:
        print(f"\n--- {ds.upper()} Proto B MAE by subset ---")
        print(f"  {'Method':18s} | " + " | ".join(f"{b:>7s}" for b in b_order) + " |    Avg")
        for label, _ in methods:
            if label not in summary["per_b"][ds]:
                continue
            vals = [summary["per_b"][ds][label][b]["MAE"]["mean"] for b in b_order if b in summary["per_b"][ds][label]]
            avg = summary["final"][ds][label]["proto_B"]["MAE"]["mean"]
            print(f"  {label:18s} | " + " | ".join(f"{v:7.4f}" for v in vals) + f" | {avg:7.4f}")

    print("\n" + "=" * 100)
    print("4. 9-FACTOR SINGLE-COMPONENT ABLATIONS (Seed 1111)")
    print("=" * 100)
    abl_list = [
        ("Full CARE-MSA", "final/care_msa_{ds}_s1111.json"),
        ("w/o Robust Norm", "ablations/abl_no_norm_{ds}_s1111.json"),
        ("w/o Temporal Moments", "ablations/abl_no_moments_{ds}_s1111.json"),
        ("w/o CM-MLR Recovery", "ablations/abl_no_cm_mlr_{ds}_s1111.json"),
        ("w/o Priv. Distillation", "ablations/abl_no_distill_{ds}_s1111.json"),
        ("w/o Hetero. beta-NLL & MIR", "ablations/abl_no_evidential_{ds}_s1111.json"),
        ("w/o Synergistic Fusion", "ablations/abl_no_syn_{ds}_s1111.json"),
        ("w/o Whole-Mod Drop", "ablations/abl_no_whole_drop_{ds}_s1111.json"),
        ("w/o Multi-Layer BERT", "ablations/abl_no_multilayer_{ds}_s1111.json"),
        ("w/o MLM [UNK]->[MASK]", "wave3/v3_raw_lnlnsched_{ds}_s1111.json"),
    ]
    for ds in ["mosi", "sims"]:
        summary["ablations"][ds] = {}
        print(f"\n--- ABLATIONS: {ds.upper()} (seed 1111) ---")
        base_path = os.path.join(ROOT, f"final/care_msa_{ds}_s1111.json")
        base = json.load(open(base_path))
        b_val = base["best_val_metrics"]["MAE"]
        b_a = base["test"]["proto_A_avg"]["MAE"]
        b_ac = base["test"]["proto_A_avg"]["Corr"]
        b_b = base["test"]["proto_B_avg"]["MAE"]
        b_c = base["test"]["proto_C_noisy"]["MAE"]
        for name, rel in abl_list:
            p = os.path.join(ROOT, rel.format(ds=ds))
            if not os.path.exists(p):
                print(f"  {name:28s} | MISSING ({rel.format(ds=ds)})")
                continue
            d = json.load(open(p))
            check_finite(d, p)
            vm = d["best_val_metrics"]["MAE"]
            pa = d["test"]["proto_A_avg"]["MAE"]
            pc_corr = d["test"]["proto_A_avg"]["Corr"]
            pb = d["test"]["proto_B_avg"]["MAE"]
            pc = d["test"]["proto_C_noisy"]["MAE"]
            summary["ablations"][ds][name] = {
                "val_MAE": vm, "proto_A_MAE": pa, "proto_A_Corr": pc_corr,
                "proto_B_MAE": pb, "proto_C_MAE": pc,
                "d_val": vm - b_val, "d_A": pa - b_a, "d_Corr": pc_corr - b_ac,
                "d_B": pb - b_b, "d_C": pc - b_c,
                "params_non_bert": d.get("params_non_bert"),
                "best_val_epoch": d.get("best_val_epoch"),
            }
            print(
                f"  {name:28s} | Val={vm:.4f} ({vm-b_val:+.4f}) | "
                f"A={pa:.4f} ({pa-b_a:+.4f}) Corr={pc_corr:.4f} ({pc_corr-b_ac:+.4f}) | "
                f"B={pb:.4f} ({pb-b_b:+.4f}) | C={pc:.4f} ({pc-b_c:+.4f})"
            )

    print("\n" + "=" * 100)
    print("5. AUTORESEARCH ITERATION TRAJECTORY (Waves 1-4 & Star)")
    print("=" * 100)
    for w in ["wave1", "wave2", "wave3", "wave4", "star"]:
        files = sorted(glob.glob(os.path.join(ROOT, w, "*.json")))
        summary["waves"][w] = {}
        print(f"\n--- {w} ---")
        for f in files:
            d = json.load(open(f))
            bn = os.path.basename(f).replace(".json", "")
            vm = d["best_val_metrics"]["MAE"]
            pa = d["test"]["proto_A_avg"]["MAE"]
            pc_corr = d["test"]["proto_A_avg"]["Corr"]
            pb = d["test"]["proto_B_avg"]["MAE"]
            pc = d["test"]["proto_C_noisy"]["MAE"]
            summary["waves"][w][bn] = {
                "val_MAE": vm, "proto_A_MAE": pa, "proto_A_Corr": pc_corr,
                "proto_B_MAE": pb, "proto_C_MAE": pc,
                "total_seconds": d.get("total_seconds"),
            }
            print(f"  {bn:34s} | Val={vm:.4f} | A={pa:.4f} (Corr={pc_corr:.4f}) | B={pb:.4f} | C={pc:.4f}")

    print("\n" + "=" * 100)
    print("6. MECHANISTIC RELIABILITY CALIBRATION AUDIT")
    print("=" * 100)
    for rf in sorted(glob.glob(os.path.join(ROOT, "reliability_audit_*.json"))):
        bn = os.path.basename(rf)
        d = json.load(open(rf))
        summary["reliability"][bn] = d
        print(f"\n--- {bn} ---")
        for k, v in d.items():
            print(f"  {k:16s} | pi(L,A,V)={v['pi_LAV']} | var(L,A,V)={v['var_LAV']} | uniMAE={v['uni_MAE_LAV']} | fusedMAE={v['fused_MAE']:.4f}")

    out_p = os.path.join(ROOT, "master_summary.json")
    with open(out_p, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved master summary -> {out_p}")

if __name__ == "__main__":
    main()
