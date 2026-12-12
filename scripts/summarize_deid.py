"""Aggregate all CARE-MSA-DeID factorial & 3-seed verification results with Welch t-tests and h_V identity erasure audits."""
import os, glob, json
import numpy as np
from scipy import stats

ROOT = "/mnt/sda/ubuntu/lkx/papers/paper_fre1/results"

def agg(label, files):
    items = [json.load(open(f)) for f in sorted(files)]
    if not items: return None
    def arr(fn): return np.array([fn(d) for d in items], dtype=float)
    pa = arr(lambda d: d["test"]["proto_A_avg"]["MAE"])
    corr = arr(lambda d: d["test"]["proto_A_avg"]["Corr"])
    n0a2 = arr(lambda d: d["test"]["proto_A_avg"]["Non0_acc_2"])
    a7 = arr(lambda d: d["test"]["proto_A_avg"]["Mult_acc_7"])
    r08 = arr(lambda d: d["test"]["proto_A_per_r"]["0.8"]["MAE"])
    r09 = arr(lambda d: d["test"]["proto_A_per_r"]["0.9"]["MAE"])
    r89 = 0.5 * (r08 + r09)
    pb = arr(lambda d: d["test"]["proto_B_avg"]["MAE"])
    dropL = arr(lambda d: d["test"]["proto_B_per_case"]["drop_L"]["MAE"])
    onlyA = arr(lambda d: d["test"]["proto_B_per_case"]["only_A"]["MAE"])
    onlyV = arr(lambda d: d["test"]["proto_B_per_case"]["only_V"]["MAE"])
    pc = arr(lambda d: d["test"]["proto_C_noisy"]["MAE"])
    val = arr(lambda d: d["best_val_metrics"]["MAE"])
    spk = arr(lambda d: d["hv_audit"]["hv_train_spk_id_acc_pct"]) if "hv_audit" in items[0] else None
    hvc = arr(lambda d: d["hv_audit"]["hv_test_ridge_corr"]) if "hv_audit" in items[0] else None

    def st(x):
        if x is None: return None
        return {"mean": float(np.mean(x)), "std": float(np.std(x)), "n": int(len(x)), "vals": [float(v) for v in x]}

    return {
        "label": label, "n": len(items),
        "val": st(val), "proto_A": st(pa), "corr": st(corr), "n0a2": st(n0a2), "a7": st(a7),
        "r08": st(r08), "r09": st(r09), "r89": st(r89),
        "proto_B": st(pb), "dropL": st(dropL), "onlyA": st(onlyA), "onlyV": st(onlyV),
        "proto_C": st(pc), "hv_spk": st(spk), "hv_corr": st(hvc),
    }

def fmt(st, dec=4):
    if st is None: return "—"
    if st["n"] == 1: return f"{st['mean']:.{dec}f}"
    return f"{st['mean']:.{dec}f} ± {st['std']:.{dec}f}"

def main():
    specs = [
        # 1. HuBERT + MARLIN (mosi_ssl)
        ("H+MARLIN | No-DeID (n=3)", glob.glob(f"{ROOT}/ssl/care_msa_mosi_ssl_s*.json")),
        ("H+MARLIN | No-DeID (s1111+hV)", [f"{ROOT}/deid/baseline_no_deid_mosi_ssl_s1111.json"]),
        ("H+MARLIN | GRL-only", glob.glob(f"{ROOT}/deid/deid_grl_only_mosi_ssl_s*.json")),
        ("H+MARLIN | Dual-Gated+GRL", glob.glob(f"{ROOT}/deid/deid_dual_grl_mosi_ssl_s*.json")),
        ("H+MARLIN | Delta-only", glob.glob(f"{ROOT}/deid/deid_delta_only_mosi_ssl_s*.json")),
        ("H+MARLIN | Delta+GRL (Ours)", glob.glob(f"{ROOT}/deid/deid_delta_grl_mosi_ssl_s*.json")),
        ("H+MARLIN | Delta+GRL-Strong", glob.glob(f"{ROOT}/deid/deid_delta_grl_strong_mosi_ssl_s*.json")),
        # 2. HuBERT + FER-768d
        ("H+FER768 | No-DeID", glob.glob(f"{ROOT}/deid/baseline_no_deid_mosi_fer768_s*.json")),
        ("H+FER768 | GRL-only", glob.glob(f"{ROOT}/deid/deid_grl_only_mosi_fer768_s*.json")),
        ("H+FER768 | Dual-Gated+GRL", glob.glob(f"{ROOT}/deid/deid_dual_grl_mosi_fer768_s*.json")),
        ("H+FER768 | Delta-only", glob.glob(f"{ROOT}/deid/deid_delta_only_mosi_fer768_s*.json")),
        ("H+FER768 | Delta+GRL (Ours)", glob.glob(f"{ROOT}/deid/deid_delta_grl_mosi_fer768_s*.json")),
        # 3. COVAREP + MARLIN (pure visual isolation)
        ("C+MARLIN | No-DeID (n=2)", glob.glob(f"{ROOT}/ssl/care_msa_mosi_marlin_s*.json")),
        ("C+MARLIN | GRL-only", glob.glob(f"{ROOT}/deid/deid_grl_only_mosi_marlin_s*.json")),
        ("C+MARLIN | Delta-only", glob.glob(f"{ROOT}/deid/deid_delta_only_mosi_marlin_s*.json")),
        ("C+MARLIN | Delta+GRL (Ours)", glob.glob(f"{ROOT}/deid/deid_delta_grl_mosi_marlin_s*.json")),
        # 4. Reference baselines
        ("REF | Legacy MOSI CARE-MSA", glob.glob(f"{ROOT}/final/care_msa_mosi_s*.json")),
        ("REF | HuBERT+Facet CARE-MSA", glob.glob(f"{ROOT}/ssl/care_msa_mosi_hubert_s*.json")),
        ("REF | H+MARLIN RECAP", glob.glob(f"{ROOT}/ssl/recap_mosi_ssl_s*.json")),
        ("REF | H+MARLIN LNLN", glob.glob(f"{ROOT}/ssl/lnln_mosi_ssl_s*.json")),
        ("REF | H+MARLIN Baseline-MMT", glob.glob(f"{ROOT}/ssl/mmt_mosi_ssl_s*.json")),
    ]
    out = {}
    print("=" * 155)
    print("CARE-MSA-DeID MASTER SUMMARY (VISUAL-GRL + DYNAMIC DELTA CHANNEL)")
    print("=" * 155)
    for label, flist in specs:
        flist = [f for f in flist if os.path.exists(f)]
        res = agg(label, flist)
        if not res: continue
        out[label] = res
        print(
            f"{label:30s} (n={res['n']}) | A={fmt(res['proto_A'])} Corr={fmt(res['corr'])} N0A2={fmt(res['n0a2'],2)} A7={fmt(res['a7'],2)} | "
            f"r>=0.8={fmt(res['r89'])} | B={fmt(res['proto_B'])} dropL={fmt(res['dropL'])} onlyV={fmt(res['onlyV'])} | C={fmt(res['proto_C'])} | "
            f"hV_Spk={fmt(res['hv_spk'],1)}% hV_r={fmt(res['hv_corr'])}"
        )

    print("\n" + "=" * 155)
    print("WELCH TWO-SIDED T-TESTS (DEID vs NO-DEID & FAIR-BACKBONE BASELINES)")
    print("=" * 155)
    pairs = [
        ("H+MARLIN | Delta+GRL (Ours)", "H+MARLIN | No-DeID (n=3)", "proto_A"),
        ("H+MARLIN | Delta+GRL (Ours)", "H+MARLIN | No-DeID (n=3)", "proto_B"),
        ("H+MARLIN | Delta+GRL (Ours)", "H+MARLIN | No-DeID (n=3)", "onlyV"),
        ("H+MARLIN | Delta+GRL (Ours)", "H+MARLIN | No-DeID (n=3)", "r89"),
        ("H+MARLIN | Delta+GRL (Ours)", "REF | H+MARLIN RECAP", "proto_A"),
        ("H+MARLIN | Delta+GRL (Ours)", "REF | H+MARLIN LNLN", "proto_A"),
        ("H+MARLIN | Delta+GRL (Ours)", "REF | H+MARLIN Baseline-MMT", "proto_A"),
        ("H+FER768 | Delta+GRL (Ours)", "H+FER768 | No-DeID", "proto_A"),
        ("H+FER768 | Delta+GRL (Ours)", "H+FER768 | No-DeID", "onlyV"),
        ("H+FER768 | Delta+GRL (Ours)", "H+FER768 | No-DeID", "proto_B"),
        ("C+MARLIN | Delta+GRL (Ours)", "C+MARLIN | No-DeID (n=2)", "proto_A"),
        ("C+MARLIN | Delta+GRL (Ours)", "C+MARLIN | No-DeID (n=2)", "r89"),
        ("C+MARLIN | Delta+GRL (Ours)", "C+MARLIN | No-DeID (n=2)", "onlyV"),
    ]
    for a, b, m in pairs:
        if a in out and b in out and out[a][m]["n"] >= 2 and out[b][m]["n"] >= 2:
            va, vb = out[a][m]["vals"], out[b][m]["vals"]
            t, p = stats.ttest_ind(va, vb, equal_var=False)
            print(f"  {a:29s} vs {b:28s} [{m:7s}]: delta={np.mean(va)-np.mean(vb):+.4f}, t={t:.3f}, p={p:.5f}")

    # Also print reliability shift of H+MARLIN No-DeID vs Delta+GRL (s1111)
    print("\n" + "=" * 155)
    print("RELIABILITY & VARIANCE CALIBRATION SHIFT ON H+MARLIN (s1111): NO-DEID vs DELTA+GRL")
    print("=" * 155)
    for tag, fn in [
        ("No-DeID (MARLIN raw)", f"{ROOT}/deid/baseline_no_deid_mosi_ssl_s1111.json"),
        ("Delta+GRL (Ours)", f"{ROOT}/deid/deid_delta_grl_mosi_ssl_s1111.json"),
    ]:
        if not os.path.exists(fn): continue
        d = json.load(open(fn))
        print(f"--- {tag} (hV_SpkID={d['hv_audit']['hv_train_spk_id_acc_pct']}%) ---")
        for pk, pv in d["rel_audit"].items():
            print(f"  {pk:12s} | pi(L,A,V)={pv['pi_LAV']} | var(L,A,V)={pv['var_LAV']} | fusedMAE={pv['fused_MAE']:.4f}")

    with open(f"{ROOT}/deid_master_summary.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved ->", f"{ROOT}/deid_master_summary.json")

if __name__ == "__main__":
    main()
