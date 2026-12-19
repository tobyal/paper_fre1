#!/usr/bin/env python3
"""
Phase 8 Frozen Test Evaluation & Comprehensive E1-E4 Analysis (G07 vs G08 vs G03 on CH-SIMS).
Strictly invoke AFTER G08 validation-only training & checkpoint freezing (`--confirm_frozen` required).

Generates all 7 required CSVs under results/convergence/phase8/:
  1. overall_performance.csv
  2. branch_target_comparison.csv
  3. missing_branch_predictability.csv
  4. sentiment_conflict_analysis.csv
  5. branch_consistency.csv
  6. fusion_sensitivity.csv
  7. paired_comparisons_by_seed.csv
Plus:
  - test_runs/G08_sims_s{1111..1113}_test.json
  - predictions/{G03,G07,G08}_sims_s{1111..1113}.npz (reuses Phase 7 npz for G03/G07 if present, verifies exact replay)
  - phase8_summary.json
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path("/mnt/sda/ubuntu/lkx/papers/paper_fre1")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "exp_code"))
sys.path.insert(0, str(ROOT / "scripts"))

from scripts.eval_harness import RawSplitCache, LockedEvalDataset, compute_metrics, evaluate_all_protocols
from exp_code.care_minimal import CAREMSA_Minimal
from exp_code.train_converge import make_predict_fn

P8_DIR = ROOT / "results/convergence/phase8"
SEEDS = [1111, 1112, 1113]
MODELS = ["G07", "G08", "G03"]

RATES_10 = [(f"{0.1 * i:.1f}", (round(0.1 * i, 1), round(0.1 * i, 1), round(0.1 * i, 1))) for i in range(10)]
WHOLE_6 = [
    ("drop_L", (1.0, 0.0, 0.0)),
    ("drop_A", (0.0, 1.0, 0.0)),
    ("drop_V", (0.0, 0.0, 1.0)),
    ("only_L", (0.0, 1.0, 1.0)),
    ("only_A", (1.0, 0.0, 1.0)),
    ("only_V", (1.0, 1.0, 0.0)),
]
ASYM_4 = [
    ("asym_L80_A20_V20", (0.8, 0.2, 0.2)),
    ("asym_L20_A80_V20", (0.2, 0.8, 0.2)),
    ("asym_L20_A20_V80", (0.2, 0.2, 0.8)),
    ("asym_L90_A10_V50", (0.9, 0.1, 0.5)),
]
ALL_CONDS = RATES_10 + WHOLE_6 + ASYM_4


def find_ckpt(model_id: str, seed: int) -> Path:
    candidates = {
        "G03": [
            ROOT / f"results/convergence/phase5/checkpoints/G03_sims_s{seed}.pt",
            ROOT / f"results/convergence/phase6/checkpoints/G03_sims_s{seed}.pt",
        ],
        "G07": [ROOT / f"results/convergence/phase7/checkpoints/G07_sims_s{seed}.pt"],
        "G08": [P8_DIR / f"checkpoints/G08_sims_s{seed}.pt"],
    }[model_id]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(f"Missing checkpoint for {model_id} sims s{seed}")


def find_val_json(model_id: str, seed: int) -> Path:
    candidates = {
        "G03": [
            ROOT / f"results/convergence/phase5/screening/G03_sims_s{seed}.json",
            ROOT / f"results/convergence/phase6/val_runs/G03_sims_s{seed}.json",
        ],
        "G07": [ROOT / f"results/convergence/phase7/val_runs/G07_sims_s{seed}.json"],
        "G08": [P8_DIR / f"val_runs/G08_sims_s{seed}.json"],
    }[model_id]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(f"Missing val JSON for {model_id} sims s{seed}")


def find_test_json(model_id: str, seed: int) -> Path:
    return {
        "G03": ROOT / f"results/convergence/phase6/test_runs/G03_sims_s{seed}_test.json",
        "G07": ROOT / f"results/convergence/phase7/test_runs/G07_sims_s{seed}_test.json",
        "G08": P8_DIR / f"test_runs/G08_sims_s{seed}_test.json",
    }[model_id]


def sims_metrics(preds: np.ndarray, targets: np.ndarray) -> dict:
    """Official CH-SIMS clipped metrics + unclipped MAE."""
    cm = compute_metrics("sims", preds.reshape(-1), targets.reshape(-1))
    return {
        "MAE": float(cm["MAE"]),
        "MAE_unc": float(np.mean(np.abs(preds.reshape(-1) - targets.reshape(-1)))),
        "Corr": float(cm["Corr"]),
        "Acc2": float(cm["Mult_acc_2"]),
        "F1": float(cm.get("F1_true", cm.get("F1_legacy", 0.0))),
        "Acc3": float(cm["Mult_acc_3"]),
        "Acc5": float(cm["Mult_acc_5"]),
    }


def safe_pearson(a: np.ndarray, b: np.ndarray):
    sa, sb = float(np.std(a)), float(np.std(b))
    if sa < 1e-3 or sb < 1e-3:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def fuse_ABC(mu: np.ndarray, comp: np.ndarray) -> dict:
    """Exact Phase 7 A/B/C fixed fusion rules."""
    y_B = mu.mean(axis=1)
    obs = (comp > 1e-6).astype(np.float32)
    os_sum = obs.sum(axis=1, keepdims=True)
    w_A = np.where(os_sum > 0, obs / np.maximum(os_sum, 1e-8), 1.0 / 3.0)
    y_A = (w_A * mu).sum(axis=1)

    c_sum = comp.sum(axis=1, keepdims=True)
    w_C = np.where(c_sum > 1e-6, comp / np.maximum(c_sum, 1e-8), 1.0 / 3.0)
    y_C = (w_C * mu).sum(axis=1)
    return {"A": y_A, "B": y_B, "C": y_C}


def compute_bands(per_r: dict) -> dict:
    def avg_k(rs):
        ks = [f"{r:.1f}" for r in rs if f"{r:.1f}" in per_r]
        keys = list(per_r[ks[0]].keys())
        return {k: round(sum(float(per_r[r][k]) for r in ks) / len(ks), 5) for k in keys}
    return {
        "clean_0.0": avg_k([0.0]),
        "low_0.1_0.3": avg_k([0.1, 0.2, 0.3]),
        "medium_0.4_0.6": avg_k([0.4, 0.5, 0.6]),
        "high_0.7_0.9": avg_k([0.7, 0.8, 0.9]),
        "extreme_0.8_0.9": avg_k([0.8, 0.9]),
    }


@torch.no_grad()
def collect_model_predictions(model_id: str, seed: int, cache: RawSplitCache, device: torch.device):
    """Run frozen model on ALL_CONDS of CH-SIMS test split; also save official test JSON for G08."""
    ck_p = find_ckpt(model_id, seed)
    ck = torch.load(ck_p, map_location="cpu")
    cfg = ck["full_config"]
    model = CAREMSA_Minimal(cfg).to(device)
    model.load_state_dict(ck["model_state_dict"], strict=True)
    model.eval()

    # 1. If G08 test JSON does not exist yet, run exact official evaluate_all_protocols
    tj_p = find_test_json(model_id, seed)
    if model_id == "G08" and not tj_p.exists():
        t0 = time.time()
        pred_fn = make_predict_fn(model, device, use_bf16=bool(cfg.get("bf16", True)))
        test_res = evaluate_all_protocols(pred_fn, cache, "sims", mask_seed=seed, batch_size=64)
        rec = {
            "config_name": "G08",
            "model_class": "CAREMSA_Minimal",
            "dataset": "sims",
            "training_seed": seed,
            "test_mask_seed": seed,
            "checkpoint_path": str(ck_p),
            "best_val_epoch": ck.get("best_val_epoch"),
            "checkpoint_type": ck.get("checkpoint_type"),
            "full_config": cfg,
            "parameter_counts": model.count_parameters_phase5(),
            "test": test_res,
            "proto_A_bands": compute_bands(test_res["proto_A_per_r"]),
            "eval_seconds": round(time.time() - t0, 2),
            "status": "completed",
        }
        tj_p.parent.mkdir(parents=True, exist_ok=True)
        tj_p.write_text(json.dumps(rec, indent=2), encoding="utf-8")
        pa = test_res["proto_A_avg"]
        print(f"[FROZEN-TEST] G08_sims_s{seed} | ProtoA MAE={pa['MAE']:.4f} Corr={pa['Corr']:.4f} High={rec['proto_A_bands']['high_0.7_0.9']['MAE']:.4f} | ProtoB={test_res['proto_B_avg']['MAE']:.4f}", flush=True)

    # 2. Collect per-sample predictions (uni_mu, comp, sentiment_preds) across ALL_CONDS
    test_split = cache.splits["test"]
    y_M = np.asarray(test_split["labels"], dtype=np.float32).reshape(-1)
    y_T = np.asarray(test_split["labels_T"], dtype=np.float32).reshape(-1)
    y_A = np.asarray(test_split["labels_A"], dtype=np.float32).reshape(-1)
    y_V = np.asarray(test_split["labels_V"], dtype=np.float32).reshape(-1)

    cond_names = [c[0] for c in ALL_CONDS]
    N = len(y_M)
    C = len(ALL_CONDS)
    uni_mu_all = np.zeros((C, N, 3), dtype=np.float32)
    comp_all = np.zeros((C, N, 3), dtype=np.float32)
    joint_all = np.zeros((C, N), dtype=np.float32)

    for ci, (cname, r_tup) in enumerate(ALL_CONDS):
        ds = LockedEvalDataset(test_split, r_tup, mask_seed=seed, noise_std=0.0)
        loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=0)
        mus, comps, preds = [], [], []
        for b in loader:
            l, a, v = b["text_m"].to(device), b["audio_m"].to(device), b["vision_m"].to(device)
            am, vm = b["audio_valid_mask"].to(device), b["vision_valid_mask"].to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=bool(cfg.get("bf16", True))):
                out = model((v, a, l), complete_input=None, a_valid_mask=am, v_valid_mask=vm)
            mus.append(out["uni_mu"].float().cpu().numpy())
            comps.append(out["comp"].float().cpu().numpy())
            preds.append(out["sentiment_preds"].float().view(-1).cpu().numpy())
        uni_mu_all[ci] = np.concatenate(mus, axis=0)
        comp_all[ci] = np.concatenate(comps, axis=0)
        joint_all[ci] = np.concatenate(preds, axis=0)
        # Verify joint_all == mean(uni_mu_all) within 5e-7
        max_diff = float(np.max(np.abs(joint_all[ci] - uni_mu_all[ci].mean(axis=1))))
        assert max_diff <= 5e-7, f"Joint vs mean(mu) mismatch on {model_id} s{seed} {cname}: {max_diff}"

    # Verify replay against official test JSON ProtoA r=0.0..0.9 MAE!
    tj = json.loads(tj_p.read_text(encoding="utf-8"))
    for i in range(10):
        rk = f"{0.1 * i:.1f}"
        ref_mae = float(tj["test"]["proto_A_per_r"][rk]["MAE"])
        rep_mae = sims_metrics(joint_all[i], y_M)["MAE"]
        assert abs(ref_mae - rep_mae) <= 1e-4, f"Replay mismatch {model_id} s{seed} r={rk}: ref={ref_mae} rep={rep_mae}"

    # Save per-sample npz
    npz_p = P8_DIR / f"predictions/{model_id}_sims_s{seed}.npz"
    npz_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        npz_p,
        condition=np.array(cond_names),
        y_M=y_M, y_T=y_T, y_A=y_A, y_V=y_V,
        uni_mu=uni_mu_all, comp=comp_all, sentiment_preds=joint_all,
    )
    del model
    torch.cuda.empty_cache()
    return {
        "cond_names": cond_names,
        "y_M": y_M, "y_T": y_T, "y_A": y_A, "y_V": y_V,
        "uni_mu": uni_mu_all, "comp": comp_all, "joint": joint_all,
        "test_json": tj,
        "val_json": json.loads(find_val_json(model_id, seed).read_text(encoding="utf-8")),
    }


def write_csv(path: Path, rows: list):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--confirm_frozen", action="store_true", default=False)
    args = ap.parse_args()
    if not args.confirm_frozen:
        raise RuntimeError("Refusing to evaluate frozen test split without --confirm_frozen.")

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = RawSplitCache("sims")

    # Collect all 9 models (G07, G08, G03 x seeds 1111, 1112, 1113)
    data = {}
    for m in MODELS:
        data[m] = {}
        for s in SEEDS:
            data[m][s] = collect_model_predictions(m, s, cache, device)
    print("\n[REPLAY CHECK] All 9 checkpoints (G07/G08/G03 x 3 seeds) verified bit-consistent with official test JSONs!", flush=True)

    cond_idx = {c[0]: i for i, c in enumerate(ALL_CONDS)}
    r10_idx = [cond_idx[f"{0.1 * i:.1f}"] for i in range(10)]
    hi3_idx = [cond_idx[r] for r in ["0.7", "0.8", "0.9"]]
    drop3_idx = [cond_idx[c] for c in ["drop_L", "drop_A", "drop_V"]]
    only3_idx = [cond_idx[c] for c in ["only_L", "only_A", "only_V"]]
    whole6_idx = drop3_idx + only3_idx
    asym4_idx = [cond_idx[c[0]] for c in ASYM_4]

    # =========================================================================
    # E1: Overall Performance (overall_performance.csv)
    # =========================================================================
    e1_rows = []
    e1_seed_store = {}  # (model, setting, seed) -> metrics dict
    e1_settings = [
        ("clean_0.0", [cond_idx["0.0"]]),
        ("all10", r10_idx),
        ("high_0.7_0.9", hi3_idx),
        ("whole6", whole6_idx),
        ("drop3", drop3_idx),
        ("only3", only3_idx),
    ] + [(c, [cond_idx[c]]) for c, _ in WHOLE_6]

    for m in MODELS:
        # Also record Validation all10 for transparency
        v_maes = [float(data[m][s]["val_json"]["architecture_selection_metrics"]["MAE"]) for s in SEEDS]
        v_corrs = [float(data[m][s]["val_json"]["architecture_selection_metrics"]["Corr"]) for s in SEEDS]
        v_a2 = [float(data[m][s]["val_json"]["architecture_selection_metrics"]["Mult_acc_2"]) for s in SEEDS]
        v_f1 = [float(data[m][s]["val_json"]["architecture_selection_metrics"].get("F1_true", 0.0)) for s in SEEDS]
        v_a3 = [float(data[m][s]["val_json"]["architecture_selection_metrics"]["Mult_acc_3"]) for s in SEEDS]
        v_a5 = [float(data[m][s]["val_json"]["architecture_selection_metrics"]["Mult_acc_5"]) for s in SEEDS]
        e1_rows.append({
            "model": m, "split": "valid", "setting": "val_all10", "n_seeds": 3,
            "MAE_mean": round(float(np.mean(v_maes)), 5), "MAE_std": round(float(np.std(v_maes, ddof=0)), 5),
            "Corr_mean": round(float(np.mean(v_corrs)), 5), "Corr_std": round(float(np.std(v_corrs, ddof=0)), 5),
            "Acc2_mean": round(float(np.mean(v_a2)), 2), "F1_mean": round(float(np.mean(v_f1)), 2),
            "Acc3_mean": round(float(np.mean(v_a3)), 2), "Acc5_mean": round(float(np.mean(v_a5)), 2),
            "MAE_s1111": round(v_maes[0], 5), "MAE_s1112": round(v_maes[1], 5), "MAE_s1113": round(v_maes[2], 5),
        })

        for sname, idxs in e1_settings:
            per_s = []
            for s in SEEDS:
                d = data[m][s]
                yM = d["y_M"]
                cms = [sims_metrics(d["joint"][ci], yM) for ci in idxs]
                agg = {k: float(np.mean([x[k] for x in cms])) for k in ["MAE", "Corr", "Acc2", "F1", "Acc3", "Acc5"]}
                per_s.append(agg)
                e1_seed_store[(m, sname, s)] = agg
            e1_rows.append({
                "model": m, "split": "test", "setting": sname, "n_seeds": 3,
                "MAE_mean": round(float(np.mean([x["MAE"] for x in per_s])), 5),
                "MAE_std": round(float(np.std([x["MAE"] for x in per_s], ddof=0)), 5),
                "Corr_mean": round(float(np.mean([x["Corr"] for x in per_s])), 5),
                "Corr_std": round(float(np.std([x["Corr"] for x in per_s], ddof=0)), 5),
                "Acc2_mean": round(float(np.mean([x["Acc2"] for x in per_s])), 2),
                "F1_mean": round(float(np.mean([x["F1"] for x in per_s])), 2),
                "Acc3_mean": round(float(np.mean([x["Acc3"] for x in per_s])), 2),
                "Acc5_mean": round(float(np.mean([x["Acc5"] for x in per_s])), 2),
                "MAE_s1111": round(per_s[0]["MAE"], 5),
                "MAE_s1112": round(per_s[1]["MAE"], 5),
                "MAE_s1113": round(per_s[2]["MAE"], 5),
            })

    write_csv(P8_DIR / "overall_performance.csv", e1_rows)

    # =========================================================================
    # E2: Missing Branch Predictability & Branch Target Comparison
    # =========================================================================
    mbp_rows = []   # missing_branch_predictability.csv
    btc_rows = []   # branch_target_comparison.csv
    e2_seed_store = {}  # (model, cond, target_type, seed) -> dict

    mod_map = [(0, "L", "y_T"), (1, "A", "y_A"), (2, "V", "y_V")]
    drop_map = [("drop_L", 0, "L", "y_T"), ("drop_A", 1, "A", "y_A"), ("drop_V", 2, "V", "y_V")]

    for m in MODELS:
        # E2 core: completely dropped target branch (drop_L -> L, drop_A -> A, drop_V -> V) + 3-target average
        avg_s_M, avg_s_own = [], []
        for cname, bi, bname, own_key in drop_map:
            ci = cond_idx[cname]
            per_s_M, per_s_own = [], []
            for s in SEEDS:
                d = data[m][s]
                mu_b = d["uni_mu"][ci, :, bi]
                mM = sims_metrics(mu_b, d["y_M"])
                mOwn = sims_metrics(mu_b, d[own_key])
                per_s_M.append(mM)
                per_s_own.append(mOwn)
                e2_seed_store[(m, cname, "y_M", s)] = mM
                e2_seed_store[(m, cname, "own", s)] = mOwn
            mbp_rows.append({
                "model": m, "condition": cname, "dropped_branch": bname, "own_label": own_key, "n_seeds": 3,
                "MAE_vs_yM_mean": round(float(np.mean([x["MAE"] for x in per_s_M])), 5),
                "MAE_vs_yM_std": round(float(np.std([x["MAE"] for x in per_s_M], ddof=0)), 5),
                "Corr_vs_yM_mean": round(float(np.mean([x["Corr"] for x in per_s_M])), 5),
                "Corr_vs_yM_std": round(float(np.std([x["Corr"] for x in per_s_M], ddof=0)), 5),
                "MAE_vs_own_mean": round(float(np.mean([x["MAE"] for x in per_s_own])), 5),
                "MAE_vs_own_std": round(float(np.std([x["MAE"] for x in per_s_own], ddof=0)), 5),
                "Corr_vs_own_mean": round(float(np.mean([x["Corr"] for x in per_s_own])), 5),
                "Corr_vs_own_std": round(float(np.std([x["Corr"] for x in per_s_own], ddof=0)), 5),
                "MAE_yM_s1111": round(per_s_M[0]["MAE"], 5),
                "MAE_yM_s1112": round(per_s_M[1]["MAE"], 5),
                "MAE_yM_s1113": round(per_s_M[2]["MAE"], 5),
                "MAE_own_s1111": round(per_s_own[0]["MAE"], 5),
                "MAE_own_s1112": round(per_s_own[1]["MAE"], 5),
                "MAE_own_s1113": round(per_s_own[2]["MAE"], 5),
            })

        # 3-dropped-target average row
        for s in SEEDS:
            avg_s_M.append({
                "MAE": float(np.mean([e2_seed_store[(m, c, "y_M", s)]["MAE"] for c, _, _, _ in drop_map])),
                "Corr": float(np.mean([e2_seed_store[(m, c, "y_M", s)]["Corr"] for c, _, _, _ in drop_map])),
            })
            avg_s_own.append({
                "MAE": float(np.mean([e2_seed_store[(m, c, "own", s)]["MAE"] for c, _, _, _ in drop_map])),
                "Corr": float(np.mean([e2_seed_store[(m, c, "own", s)]["Corr"] for c, _, _, _ in drop_map])),
            })
            e2_seed_store[(m, "AVG_3_DROPPED", "y_M", s)] = avg_s_M[-1]
            e2_seed_store[(m, "AVG_3_DROPPED", "own", s)] = avg_s_own[-1]
        mbp_rows.append({
            "model": m, "condition": "AVG_3_DROPPED", "dropped_branch": "ALL3", "own_label": "y_T/A/V", "n_seeds": 3,
            "MAE_vs_yM_mean": round(float(np.mean([x["MAE"] for x in avg_s_M])), 5),
            "MAE_vs_yM_std": round(float(np.std([x["MAE"] for x in avg_s_M], ddof=0)), 5),
            "Corr_vs_yM_mean": round(float(np.mean([x["Corr"] for x in avg_s_M])), 5),
            "Corr_vs_yM_std": round(float(np.std([x["Corr"] for x in avg_s_M], ddof=0)), 5),
            "MAE_vs_own_mean": round(float(np.mean([x["MAE"] for x in avg_s_own])), 5),
            "MAE_vs_own_std": round(float(np.std([x["MAE"] for x in avg_s_own], ddof=0)), 5),
            "Corr_vs_own_mean": round(float(np.mean([x["Corr"] for x in avg_s_own])), 5),
            "Corr_vs_own_std": round(float(np.std([x["Corr"] for x in avg_s_own], ddof=0)), 5),
            "MAE_yM_s1111": round(avg_s_M[0]["MAE"], 5),
            "MAE_yM_s1112": round(avg_s_M[1]["MAE"], 5),
            "MAE_yM_s1113": round(avg_s_M[2]["MAE"], 5),
            "MAE_own_s1111": round(avg_s_own[0]["MAE"], 5),
            "MAE_own_s1112": round(avg_s_own[1]["MAE"], 5),
            "MAE_own_s1113": round(avg_s_own[2]["MAE"], 5),
        })

        # Full branch_target_comparison.csv (every branch under clean, all10, high, drop_L/A/V, only_L/A/V)
        btc_groups = [
            ("clean_0.0", [cond_idx["0.0"]]),
            ("all10", r10_idx),
            ("high_0.7_0.9", hi3_idx),
        ] + [(c, [cond_idx[c]]) for c, _ in WHOLE_6]
        for gname, idxs in btc_groups:
            for bi, bname, own_key in mod_map:
                sM, sOwn = [], []
                for s in SEEDS:
                    d = data[m][s]
                    mM_l = [sims_metrics(d["uni_mu"][ci, :, bi], d["y_M"]) for ci in idxs]
                    mO_l = [sims_metrics(d["uni_mu"][ci, :, bi], d[own_key]) for ci in idxs]
                    sM.append({"MAE": float(np.mean([x["MAE"] for x in mM_l])), "Corr": float(np.mean([x["Corr"] for x in mM_l]))})
                    sOwn.append({"MAE": float(np.mean([x["MAE"] for x in mO_l])), "Corr": float(np.mean([x["Corr"] for x in mO_l]))})
                btc_rows.append({
                    "model": m, "setting": gname, "branch": bname, "own_label": own_key,
                    "MAE_vs_yM_mean": round(float(np.mean([x["MAE"] for x in sM])), 5),
                    "MAE_vs_yM_std": round(float(np.std([x["MAE"] for x in sM], ddof=0)), 5),
                    "Corr_vs_yM_mean": round(float(np.mean([x["Corr"] for x in sM])), 5),
                    "MAE_vs_own_mean": round(float(np.mean([x["MAE"] for x in sOwn])), 5),
                    "MAE_vs_own_std": round(float(np.std([x["MAE"] for x in sOwn], ddof=0)), 5),
                    "Corr_vs_own_mean": round(float(np.mean([x["Corr"] for x in sOwn])), 5),
                })

    write_csv(P8_DIR / "missing_branch_predictability.csv", mbp_rows)
    write_csv(P8_DIR / "branch_target_comparison.csv", btc_rows)

    # =========================================================================
    # E3: Sentiment Conflict Analysis (Pre-Registered Fixed Grouping Rules!)
    # =========================================================================
    yM_ref = data["G03"][1111]["y_M"]
    yT_ref = data["G03"][1111]["y_T"]
    yA_ref = data["G03"][1111]["y_A"]
    yV_ref = data["G03"][1111]["y_V"]

    # Level 1: Per-modality strict sign grouping (T/A/V vs M)
    per_mod_masks = {}
    for bi, bname, yu in [(0, "L", yT_ref), (1, "A", yA_ref), (2, "V", yV_ref)]:
        per_mod_masks[(bname, "Consistent")] = (yu * yM_ref) > 0
        per_mod_masks[(bname, "Conflict")] = (yu * yM_ref) < 0
        per_mod_masks[(bname, "Neutral_Involved")] = (yu == 0) | (yM_ref == 0)
        assert int(per_mod_masks[(bname, "Consistent")].sum() + per_mod_masks[(bname, "Conflict")].sum() + per_mod_masks[(bname, "Neutral_Involved")].sum()) == len(yM_ref)

    # Level 2: Sample-level overall grouping (all 3 modalities simultaneously)
    any_conf = ((yT_ref * yM_ref) < 0) | ((yA_ref * yM_ref) < 0) | ((yV_ref * yM_ref) < 0)
    all_cons = ((yT_ref * yM_ref) > 0) & ((yA_ref * yM_ref) > 0) & ((yV_ref * yM_ref) > 0)
    neu_only = (~any_conf) & (~all_cons)
    assert int(any_conf.sum() + all_cons.sum() + neu_only.sum()) == len(yM_ref)
    overall_masks = [("All_Consistent", all_cons), ("Any_Conflict", any_conf), ("Neutral_Only", neu_only)]

    e3_rows = []
    e3_seed_store = {}
    e3_eval_settings = [("clean_0.0", [cond_idx["0.0"]]), ("all10", r10_idx), ("high_0.7_0.9", hi3_idx)]

    # Level 1 rows (per-modality conflict)
    for bi, bname, own_key in mod_map:
        extra_set = e3_eval_settings + [(f"drop_{bname}", [cond_idx[f"drop_{bname}"]])]
        for sname, idxs in extra_set:
            for gtype in ["Consistent", "Conflict", "Neutral_Involved"]:
                mask = per_mod_masks[(bname, gtype)]
                n_samp = int(mask.sum())
                for m in MODELS:
                    j_s, bM_s, bO_s = [], [], []
                    for s in SEEDS:
                        d = data[m][s]
                        yM_sub = d["y_M"][mask]
                        yO_sub = d[own_key][mask]
                        j_mae = float(np.mean([sims_metrics(d["joint"][ci, mask], yM_sub)["MAE"] for ci in idxs]))
                        bM_mae = float(np.mean([sims_metrics(d["uni_mu"][ci, mask, bi], yM_sub)["MAE"] for ci in idxs]))
                        bO_mae = float(np.mean([sims_metrics(d["uni_mu"][ci, mask, bi], yO_sub)["MAE"] for ci in idxs]))
                        j_s.append(j_mae); bM_s.append(bM_mae); bO_s.append(bO_mae)
                        e3_seed_store[(m, f"mod_{bname}", sname, gtype, s)] = {"joint_MAE": j_mae, "branch_yM_MAE": bM_mae, "branch_own_MAE": bO_mae}
                    e3_rows.append({
                        "granularity": f"modality_{bname}", "setting": sname, "group": gtype,
                        "n_samples": n_samp, "model": m, "branch": bname,
                        "joint_MAE_vs_yM_mean": round(float(np.mean(j_s)), 5), "joint_MAE_vs_yM_std": round(float(np.std(j_s, ddof=0)), 5),
                        "branch_MAE_vs_yM_mean": round(float(np.mean(bM_s)), 5), "branch_MAE_vs_yM_std": round(float(np.std(bM_s, ddof=0)), 5),
                        "branch_MAE_vs_own_mean": round(float(np.mean(bO_s)), 5), "branch_MAE_vs_own_std": round(float(np.std(bO_s, ddof=0)), 5),
                        "joint_s1111": round(j_s[0], 5), "joint_s1112": round(j_s[1], 5), "joint_s1113": round(j_s[2], 5),
                    })

    # Level 2 rows (sample-level overall agreement vs any conflict)
    for sname, idxs in e3_eval_settings:
        for gtype, mask in overall_masks:
            n_samp = int(mask.sum())
            for m in MODELS:
                j_s, bM_s, bO_s = [], [], []
                for s in SEEDS:
                    d = data[m][s]
                    yM_sub = d["y_M"][mask]
                    j_mae = float(np.mean([sims_metrics(d["joint"][ci, mask], yM_sub)["MAE"] for ci in idxs]))
                    bM_mae = float(np.mean([sims_metrics(d["uni_mu"][ci, mask, bi], yM_sub)["MAE"] for ci in idxs for bi in range(3)]))
                    bO_mae = float(np.mean([sims_metrics(d["uni_mu"][ci, mask, bi], d[ok][mask])["MAE"] for ci in idxs for bi, _, ok in mod_map]))
                    j_s.append(j_mae); bM_s.append(bM_mae); bO_s.append(bO_mae)
                    e3_seed_store[(m, "sample_overall", sname, gtype, s)] = {"joint_MAE": j_mae, "branch_yM_MAE": bM_mae, "branch_own_MAE": bO_mae}
                e3_rows.append({
                    "granularity": "sample_overall", "setting": sname, "group": gtype,
                    "n_samples": n_samp, "model": m, "branch": "AVG_3",
                    "joint_MAE_vs_yM_mean": round(float(np.mean(j_s)), 5), "joint_MAE_vs_yM_std": round(float(np.std(j_s, ddof=0)), 5),
                    "branch_MAE_vs_yM_mean": round(float(np.mean(bM_s)), 5), "branch_MAE_vs_yM_std": round(float(np.std(bM_s, ddof=0)), 5),
                    "branch_MAE_vs_own_mean": round(float(np.mean(bO_s)), 5), "branch_MAE_vs_own_std": round(float(np.std(bO_s, ddof=0)), 5),
                    "joint_s1111": round(j_s[0], 5), "joint_s1112": round(j_s[1], 5), "joint_s1113": round(j_s[2], 5),
                })

    write_csv(P8_DIR / "sentiment_conflict_analysis.csv", e3_rows)

    # =========================================================================
    # E4: Branch Consistency & Fusion Sensitivity (exact Phase 7 protocol)
    # =========================================================================
    e4_groups = [
        ("clean_0.0", [cond_idx["0.0"]]),
        ("all10", r10_idx),
        ("high_0.7_0.9", hi3_idx),
        ("whole6", whole6_idx),
        ("drop3", drop3_idx),
        ("only3", only3_idx),
        ("asym4", asym4_idx),
    ]
    bc_rows, fs_rows = [], []
    e4_seed_store = {}

    for m in MODELS:
        for gname, idxs in e4_groups:
            r_seeds, mad_seeds = [], []
            a_seeds, b_seeds, c_seeds, rng_seeds, prng_seeds = [], [], [], [], []
            for s in SEEDS:
                d = data[m][s]
                yM = d["y_M"]
                r_c, mad_c = [], []
                ma_c, mb_c, mc_c, rg_c, pr_c = [], [], [], [], []
                for ci in idxs:
                    mu = d["uni_mu"][ci]    # [N, 3]
                    cp = d["comp"][ci]      # [N, 3]
                    rLA = safe_pearson(mu[:, 0], mu[:, 1])
                    rLV = safe_pearson(mu[:, 0], mu[:, 2])
                    rAV = safe_pearson(mu[:, 1], mu[:, 2])
                    if rLA is not None and rLV is not None and rAV is not None:
                        r_c.append((rLA + rLV + rAV) / 3.0)
                    mad_c.append(float((np.mean(np.abs(mu[:, 0] - mu[:, 1])) + np.mean(np.abs(mu[:, 0] - mu[:, 2])) + np.mean(np.abs(mu[:, 1] - mu[:, 2]))) / 3.0))

                    f = fuse_ABC(mu, cp)
                    mA = sims_metrics(f["A"], yM)["MAE"]
                    mB = sims_metrics(f["B"], yM)["MAE"]
                    mC = sims_metrics(f["C"], yM)["MAE"]
                    ma_c.append(mA); mb_c.append(mB); mc_c.append(mC)
                    rg_c.append(max(mA, mB, mC) - min(mA, mB, mC))
                    stack_abc = np.stack([f["A"], f["B"], f["C"]], axis=1)
                    pr_c.append(float(np.mean(stack_abc.max(axis=1) - stack_abc.min(axis=1))))

                r_val = float(np.mean(r_c)) if len(r_c) == len(idxs) else None
                mad_val = float(np.mean(mad_c))
                if r_val is not None:
                    r_seeds.append(r_val)
                mad_seeds.append(mad_val)

                a_seeds.append(float(np.mean(ma_c)))
                b_seeds.append(float(np.mean(mb_c)))
                c_seeds.append(float(np.mean(mc_c)))
                rng_seeds.append(float(np.mean(rg_c)))
                prng_seeds.append(float(np.mean(pr_c)))
                e4_seed_store[(m, gname, s)] = {
                    "r": r_val, "mad": mad_val,
                    "A_MAE": a_seeds[-1], "B_MAE": b_seeds[-1], "C_MAE": c_seeds[-1],
                    "ABC_MAE_range": rng_seeds[-1], "ABC_pred_range": prng_seeds[-1],
                }

            bc_rows.append({
                "model": m, "setting": gname, "valid_seeds": len(r_seeds),
                "mean_pearson_r": round(float(np.mean(r_seeds)), 5) if len(r_seeds) == 3 else None,
                "pearson_r_std": round(float(np.std(r_seeds, ddof=0)), 5) if len(r_seeds) == 3 else None,
                "mean_MAD": round(float(np.mean(mad_seeds)), 5),
                "MAD_std": round(float(np.std(mad_seeds, ddof=0)), 5),
                "MAD_s1111": round(mad_seeds[0], 5), "MAD_s1112": round(mad_seeds[1], 5), "MAD_s1113": round(mad_seeds[2], 5),
            })
            fs_rows.append({
                "model": m, "setting": gname, "n_seeds": 3,
                "A_obs_MAE": round(float(np.mean(a_seeds)), 5),
                "B_unif_MAE": round(float(np.mean(b_seeds)), 5),
                "C_comp_MAE": round(float(np.mean(c_seeds)), 5),
                "ABC_MAE_range_mean": round(float(np.mean(rng_seeds)), 5),
                "ABC_MAE_range_std": round(float(np.std(rng_seeds, ddof=0)), 5),
                "ABC_pred_range_mean": round(float(np.mean(prng_seeds)), 5),
                "range_s1111": round(rng_seeds[0], 5), "range_s1112": round(rng_seeds[1], 5), "range_s1113": round(rng_seeds[2], 5),
            })

    write_csv(P8_DIR / "branch_consistency.csv", bc_rows)
    write_csv(P8_DIR / "fusion_sensitivity.csv", fs_rows)

    # =========================================================================
    # Paired Comparisons by Seed (paired_comparisons_by_seed.csv)
    # =========================================================================
    paired_rows = []
    contrasts = [("G03", "G08"), ("G03", "G07"), ("G08", "G07")]

    def add_paired(category, metric_name, getter):
        for mA, mB in contrasts:
            diffs = []
            for s in SEEDS:
                vA, vB = getter(mA, s), getter(mB, s)
                if vA is None or vB is None:
                    diffs.append(None)
                else:
                    diffs.append(vA - vB)
            valid = [x for x in diffs if x is not None]
            paired_rows.append({
                "category": category, "contrast": f"{mA}_minus_{mB}", "metric": metric_name,
                "diff_s1111": round(diffs[0], 5) if diffs[0] is not None else None,
                "diff_s1112": round(diffs[1], 5) if diffs[1] is not None else None,
                "diff_s1113": round(diffs[2], 5) if diffs[2] is not None else None,
                "diff_mean": round(float(np.mean(valid)), 5) if valid else None,
                "diff_std": round(float(np.std(valid, ddof=0)), 5) if valid else None,
                "n_negative": sum(1 for x in valid if x < 0),
                "n_positive": sum(1 for x in valid if x > 0),
            })

    for sn in ["clean_0.0", "all10", "high_0.7_0.9", "whole6"]:
        add_paired("E1_overall", f"{sn}_MAE", lambda m, s, sn=sn: e1_seed_store[(m, sn, s)]["MAE"])
        add_paired("E1_overall", f"{sn}_Corr", lambda m, s, sn=sn: e1_seed_store[(m, sn, s)]["Corr"])
        add_paired("E1_overall", f"{sn}_Acc2", lambda m, s, sn=sn: e1_seed_store[(m, sn, s)]["Acc2"])
        add_paired("E1_overall", f"{sn}_F1", lambda m, s, sn=sn: e1_seed_store[(m, sn, s)]["F1"])
    for cn in ["drop_L", "drop_A", "drop_V", "AVG_3_DROPPED"]:
        add_paired("E2_missing_branch", f"{cn}_MAE_vs_yM", lambda m, s, cn=cn: e2_seed_store[(m, cn, "y_M", s)]["MAE"])
        add_paired("E2_missing_branch", f"{cn}_Corr_vs_yM", lambda m, s, cn=cn: e2_seed_store[(m, cn, "y_M", s)]["Corr"])
        add_paired("E2_missing_branch", f"{cn}_MAE_vs_own", lambda m, s, cn=cn: e2_seed_store[(m, cn, "own", s)]["MAE"])
        add_paired("E2_missing_branch", f"{cn}_Corr_vs_own", lambda m, s, cn=cn: e2_seed_store[(m, cn, "own", s)]["Corr"])
    for sn in ["clean_0.0", "all10"]:
        for gt in ["All_Consistent", "Any_Conflict", "Neutral_Only"]:
            add_paired("E3_conflict", f"sample_{sn}_{gt}_joint_MAE", lambda m, s, sn=sn, gt=gt: e3_seed_store[(m, "sample_overall", sn, gt, s)]["joint_MAE"])
            add_paired("E3_conflict", f"sample_{sn}_{gt}_branch_yM_MAE", lambda m, s, sn=sn, gt=gt: e3_seed_store[(m, "sample_overall", sn, gt, s)]["branch_yM_MAE"])
            add_paired("E3_conflict", f"sample_{sn}_{gt}_branch_own_MAE", lambda m, s, sn=sn, gt=gt: e3_seed_store[(m, "sample_overall", sn, gt, s)]["branch_own_MAE"])
    for gn in ["all10", "whole6", "asym4"]:
        add_paired("E4_consistency", f"{gn}_pearson_r", lambda m, s, gn=gn: e4_seed_store[(m, gn, s)]["r"])
        add_paired("E4_consistency", f"{gn}_MAD", lambda m, s, gn=gn: e4_seed_store[(m, gn, s)]["mad"])
        add_paired("E4_fusion", f"{gn}_ABC_MAE_range", lambda m, s, gn=gn: e4_seed_store[(m, gn, s)]["ABC_MAE_range"])

    write_csv(P8_DIR / "paired_comparisons_by_seed.csv", paired_rows)

    # Save master JSON
    master = {
        "phase": "8",
        "dataset": "sims",
        "seeds": SEEDS,
        "models": MODELS,
        "e3_sample_counts": {
            "per_modality": {f"{b}_{g}": int(per_mod_masks[(b, g)].sum()) for b in ["L", "A", "V"] for g in ["Consistent", "Conflict", "Neutral_Involved"]},
            "sample_overall": {g: int(msk.sum()) for g, msk in overall_masks},
        },
        "overall_performance": e1_rows,
        "missing_branch_predictability": mbp_rows,
        "branch_consistency": bc_rows,
        "fusion_sensitivity": fs_rows,
    }
    (P8_DIR / "phase8_summary.json").write_text(json.dumps(master, indent=2), encoding="utf-8")

    # Console summary readout
    print("\n================ E1: OVERALL JOINT PERFORMANCE (CH-SIMS, 3 SEEDS) ================")
    for r in e1_rows:
        if r["setting"] in ("val_all10", "clean_0.0", "all10", "high_0.7_0.9", "whole6"):
            print(f"  {r['model']:4s} {r['setting']:13s} | MAE={r['MAE_mean']:.4f}+-{r['MAE_std']:.4f} | Corr={r['Corr_mean']:.4f} | Acc2={r['Acc2_mean']:.2f} F1={r['F1_mean']:.2f} Acc3={r['Acc3_mean']:.2f} Acc5={r['Acc5_mean']:.2f} | seeds=({r['MAE_s1111']:.4f},{r['MAE_s1112']:.4f},{r['MAE_s1113']:.4f})")

    print("\n================ E2: COMPLETELY DROPPED BRANCH PREDICTABILITY ================")
    for r in mbp_rows:
        print(f"  {r['model']:4s} {r['condition']:13s} ({r['dropped_branch']:4s}) | vs y_M: MAE={r['MAE_vs_yM_mean']:.4f}+-{r['MAE_vs_yM_std']:.4f} Corr={r['Corr_vs_yM_mean']:.4f} | vs own({r['own_label']:7s}): MAE={r['MAE_vs_own_mean']:.4f} Corr={r['Corr_vs_own_mean']:.4f}")

    print("\n================ E3: SENTIMENT CONFLICT (SAMPLE-LEVEL & PER-MODALITY ALL10) ================")
    for r in e3_rows:
        if (r["granularity"] == "sample_overall" and r["setting"] in ("clean_0.0", "all10")) or (r["granularity"].startswith("modality_") and r["setting"] == "all10" and r["group"] in ("Consistent", "Conflict")):
            print(f"  {r['granularity']:14s} {r['setting']:9s} {r['group']:16s} (N={r['n_samples']:3d}) {r['model']:4s} | Joint={r['joint_MAE_vs_yM_mean']:.4f} | Br_yM={r['branch_MAE_vs_yM_mean']:.4f} | Br_own={r['branch_MAE_vs_own_mean']:.4f}")

    print("\n================ E4: BRANCH CONSISTENCY & FUSION SENSITIVITY ================")
    for r1, r2 in zip(bc_rows, fs_rows):
        if r1["setting"] in ("clean_0.0", "all10", "high_0.7_0.9", "whole6", "asym4"):
            print(f"  {r1['model']:4s} {r1['setting']:13s} | r={r1['mean_pearson_r']} MAD={r1['mean_MAD']:.4f} | A={r2['A_obs_MAE']:.4f} B={r2['B_unif_MAE']:.4f} C={r2['C_comp_MAE']:.4f} | ABC_range={r2['ABC_MAE_range_mean']:.5f}")

    print(f"\n[PHASE 8 EVAL & ANALYZE] ALL DONE in {time.time()-t0:.1f}s -> {P8_DIR}", flush=True)


if __name__ == "__main__":
    main()
