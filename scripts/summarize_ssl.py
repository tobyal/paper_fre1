"""Aggregate all MOSI-SSL / MOSI-HuBERT / MOSI-MARLIN / MOSI-FER experiments and high-missing r>=0.8 ceilings."""
import os, glob, json, math
import numpy as np
from scipy import stats

ROOT = "/mnt/sda/ubuntu/lkx/papers/paper_fre1/results"

def load_group(pattern):
    files = sorted(glob.glob(pattern))
    items = []
    for f in files:
        d = json.load(open(f))
        items.append(d)
    return items

def summarize_group(label, pattern):
    items = load_group(pattern)
    if not items:
        return None
    def arr(fn): return np.array([fn(d) for d in items], dtype=float)
    pa_mae = arr(lambda d: d["test"]["proto_A_avg"]["MAE"])
    pa_corr = arr(lambda d: d["test"]["proto_A_avg"]["Corr"])
    pa_h0a2 = arr(lambda d: d["test"]["proto_A_avg"]["Has0_acc_2"])
    pa_n0a2 = arr(lambda d: d["test"]["proto_A_avg"]["Non0_acc_2"])
    pa_h0f1 = arr(lambda d: d["test"]["proto_A_avg"]["Has0_F1"])
    pa_a5 = arr(lambda d: d["test"]["proto_A_avg"]["Mult_acc_5"])
    pa_a7 = arr(lambda d: d["test"]["proto_A_avg"]["Mult_acc_7"])
    pb_mae = arr(lambda d: d["test"]["proto_B_avg"]["MAE"])
    pb_corr = arr(lambda d: d["test"]["proto_B_avg"]["Corr"])
    pc_mae = arr(lambda d: d["test"]["proto_C_noisy"]["MAE"])
    val_mae = arr(lambda d: d["best_val_metrics"]["MAE"])
    r_maes = {f"{i/10:.1f}": arr(lambda d, rk=f"{i/10:.1f}": d["test"]["proto_A_per_r"][rk]["MAE"]) for i in range(10)}
    r_ge8 = 0.5 * (r_maes["0.8"] + r_maes["0.9"])
    r_ge8_corr = arr(lambda d: 0.5 * (d["test"]["proto_A_per_r"]["0.8"]["Corr"] + d["test"]["proto_A_per_r"]["0.9"]["Corr"]))
    b_cases = ["only_L", "only_A", "only_V", "drop_V", "drop_A", "drop_L"]
    b_maes = {c: arr(lambda d, ck=c: d["test"]["proto_B_per_case"][ck]["MAE"]) for c in b_cases}
    secs = arr(lambda d: d.get("total_seconds", 0.0))

    def st(x): return {"mean": float(np.mean(x)), "std": float(np.std(x)), "n": int(len(x)), "vals": [float(v) for v in x]}
    return {
        "label": label, "n": len(items),
        "val_MAE": st(val_mae), "proto_A_MAE": st(pa_mae), "proto_A_Corr": st(pa_corr),
        "Has0_acc_2": st(pa_h0a2), "Non0_acc_2": st(pa_n0a2), "Has0_F1": st(pa_h0f1),
        "Mult_acc_5": st(pa_a5), "Mult_acc_7": st(pa_a7),
        "proto_B_MAE": st(pb_mae), "proto_B_Corr": st(pb_corr), "proto_C_MAE": st(pc_mae),
        "r_ge_08_MAE": st(r_ge8), "r_ge_08_Corr": st(r_ge8_corr),
        "per_r_MAE": {k: st(v) for k, v in r_maes.items()},
        "per_b_MAE": {k: st(v) for k, v in b_maes.items()},
        "seconds_mean": float(np.mean(secs)),
    }

def fmt(st, dec=4):
    if st["n"] == 1:
        return f"{st['mean']:.{dec}f}"
    return f"{st['mean']:.{dec}f} ± {st['std']:.{dec}f}"

def main():
    groups = [
        # Legacy MOSI reference
        ("Legacy | CARE-MSA", "final/care_msa_mosi_s*.json"),
        ("Legacy | RECAP", "final/recap_mosi_s*.json"),
        ("Legacy | LNLN", "final/lnln_mosi_s*.json"),
        ("Legacy | Baseline-MMT", "final/mmt_mosi_s*.json"),
        # MOSI-HuBERT (Speech SSL + Legacy Facet)
        ("HuBERT+Facet | CARE-MSA", "ssl/care_msa_mosi_hubert_s*.json"),
        ("HuBERT+Facet | RECAP", "ssl/recap_mosi_hubert_s*.json"),
        ("HuBERT+Facet | LNLN", "ssl/lnln_mosi_hubert_s*.json"),
        ("HuBERT+Facet | Baseline-MMT", "ssl/mmt_mosi_hubert_s*.json"),
        # MOSI-SSL (HuBERT + MARLIN)
        ("HuBERT+MARLIN | CARE-MSA", "ssl/care_msa_mosi_ssl_s*.json"),
        ("HuBERT+MARLIN | RECAP", "ssl/recap_mosi_ssl_s*.json"),
        ("HuBERT+MARLIN | LNLN", "ssl/lnln_mosi_ssl_s*.json"),
        ("HuBERT+MARLIN | Baseline-MMT", "ssl/mmt_mosi_ssl_s*.json"),
        # Visual modality controls (CARE-MSA)
        ("COVAREP+MARLIN | CARE-MSA", "ssl/care_msa_mosi_marlin_s*.json"),
        ("HuBERT+FER-7d | CARE-MSA", "ssl/care_msa_mosi_hubert_fer7_s*.json"),
        ("HuBERT+FER-768d | CARE-MSA", "ssl/care_msa_mosi_hubert_fer768_s*.json"),
    ]
    out = {}
    print("=" * 135)
    print("1. MASTER SSL UPPER-BOUND & FAIR-BACKBONE COMPARISON TABLE")
    print("=" * 135)
    for label, pat in groups:
        res = summarize_group(label, os.path.join(ROOT, pat))
        if not res: continue
        out[label] = res
        print(
            f"{label:28s} (n={res['n']}) | "
            f"A={fmt(res['proto_A_MAE'])} Corr={fmt(res['proto_A_Corr'])} N0A2={fmt(res['Non0_acc_2'],2)} A7={fmt(res['Mult_acc_7'],2)} | "
            f"r>=0.8={fmt(res['r_ge_08_MAE'])} (r0.8={res['per_r_MAE']['0.8']['mean']:.4f}, r0.9={res['per_r_MAE']['0.9']['mean']:.4f}) | "
            f"B={fmt(res['proto_B_MAE'])} dropL={res['per_b_MAE']['drop_L']['mean']:.4f} onlyA={res['per_b_MAE']['only_A']['mean']:.4f} | C={fmt(res['proto_C_MAE'])}"
        )

    print("\n" + "=" * 135)
    print("2. PER-MISSING-RATE (r=0.0..0.9) MAE CURVES")
    print("=" * 135)
    print(f"{'Config':28s} | " + " | ".join(f" r={i/10:.1f}" for i in range(10)) + " | r>=0.8 |   Avg")
    for label, res in out.items():
        vals = [res["per_r_MAE"][f"{i/10:.1f}"]["mean"] for i in range(10)]
        print(f"{label:28s} | " + " | ".join(f"{v:6.4f}" for v in vals) + f" | {res['r_ge_08_MAE']['mean']:6.4f} | {res['proto_A_MAE']['mean']:6.4f}")

    print("\n" + "=" * 135)
    print("3. PROTOCOL B WHOLE-MODALITY BREAKDOWN")
    print("=" * 135)
    b_cases = ["only_L", "only_A", "only_V", "drop_V", "drop_A", "drop_L"]
    print(f"{'Config':28s} | " + " | ".join(f"{c:>7s}" for c in b_cases) + " |    Avg")
    for label, res in out.items():
        vals = [res["per_b_MAE"][c]["mean"] for c in b_cases]
        print(f"{label:28s} | " + " | ".join(f"{v:7.4f}" for v in vals) + f" | {res['proto_B_MAE']['mean']:7.4f}")

    print("\n" + "=" * 135)
    print("4. WELCH TWO-SIDED T-TESTS (KEY SSL COMPARISONS)")
    print("=" * 135)
    pairs = [
        ("HuBERT+Facet | CARE-MSA", "Legacy | CARE-MSA", "proto_A_MAE"),
        ("HuBERT+Facet | CARE-MSA", "Legacy | CARE-MSA", "r_ge_08_MAE"),
        ("HuBERT+Facet | CARE-MSA", "Legacy | CARE-MSA", "proto_B_MAE"),
        ("HuBERT+Facet | CARE-MSA", "HuBERT+Facet | Baseline-MMT", "proto_A_MAE"),
        ("HuBERT+Facet | CARE-MSA", "HuBERT+Facet | LNLN", "proto_A_MAE"),
        ("HuBERT+Facet | CARE-MSA", "HuBERT+MARLIN | CARE-MSA", "proto_A_MAE"),
    ]
    for a, b, metric in pairs:
        if a in out and b in out and out[a][metric]["n"] >= 2 and out[b][metric]["n"] >= 2:
            va, vb = out[a][metric]["vals"], out[b][metric]["vals"]
            t, p = stats.ttest_ind(va, vb, equal_var=False)
            print(f"  {a:26s} vs {b:26s} [{metric:11s}]: delta={np.mean(va)-np.mean(vb):+.4f}, t={t:.3f}, p={p:.5f}")

    print("\n" + "=" * 135)
    print("5. MECHANISTIC CALIBRATION CORRELATIONS (10 PROBES)")
    print("=" * 135)
    for tag, fn in [
        ("Legacy MOSI", "reliability_audit_mosi_s1111.json"),
        ("MOSI-HuBERT", "reliability_audit_mosi_hubert_s1111.json"),
        ("MOSI-SSL(H+M)", "reliability_audit_mosi_ssl_s1111.json"),
    ]:
        p = os.path.join(ROOT, fn)
        if not os.path.exists(p): continue
        d = json.load(open(p))
        eff_v = [float(np.sum(np.array(v["pi_LAV"]) * np.array(v["var_LAV"]))) for v in d.values()]
        maes = [float(v["fused_MAE"]) for v in d.values()]
        r_p, p_p = stats.pearsonr(eff_v, maes)
        rho_s, p_s = stats.spearmanr(eff_v, maes)
        print(f"  {tag:16s}: Pearson r={r_p:.4f} (p={p_p:.5f}), Spearman rho={rho_s:.4f} (p={p_s:.5f})")

    out_p = os.path.join(ROOT, "ssl_master_summary.json")
    with open(out_p, "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved ->", out_p)

if __name__ == "__main__":
    main()
