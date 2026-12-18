#!/usr/bin/env python3
"""
Phase 6 P3 Core Insight Verification Audits (Sections 5.1, 5.2, 5.3).
Run ONLY AFTER G02 & G06 models are frozen (`--confirm_frozen` required for test split).

Produces:
  - results/convergence/phase6/branch_predictability.csv      (Section 5.1: G02 vs G06 on 6 complete-drop cases)
  - results/convergence/phase6/cross_modal_intervention.csv   (Section 5.2: Normal/Shuffle/Drop/Perturb on target c=0)
  - results/convergence/phase6/missing_branch_contribution.csv (Section 5.3: Strategies A/B/C/D across 4 missingness regimes)
  - results/convergence/phase6/phase6_p3_full.json
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path("/mnt/sda/ubuntu/lkx/papers/paper_fre1")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "exp_code"))
sys.path.insert(0, str(ROOT / "scripts"))

from scripts.eval_harness import RawSplitCache, LockedEvalDataset, compute_metrics
from exp_code.care_minimal import CAREMSA_Minimal
from exp_code.train_care import compute_robust_train_stats

P5_CKPT = ROOT / "results/convergence/phase5/checkpoints"
P6_CKPT = ROOT / "results/convergence/phase6/checkpoints"
OUT_DIR = ROOT / "results/convergence/phase6"

STRESS_6 = [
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

HIGH_3 = [
    ("high_r0.7", (0.7, 0.7, 0.7)),
    ("high_r0.8", (0.8, 0.8, 0.8)),
    ("high_r0.9", (0.9, 0.9, 0.9)),
]


def find_ckpt(cfg_name: str, ds: str, seed: int) -> Path:
    for d in (P6_CKPT, P5_CKPT):
        p = d / f"{cfg_name}_{ds}_s{seed}.pt"
        if p.exists():
            return p
    raise FileNotFoundError(f"Missing checkpoint: {cfg_name}_{ds}_s{seed}")


def load_minimal_model(cfg_name: str, ds: str, seed: int, device: torch.device):
    ck = torch.load(find_ckpt(cfg_name, ds, seed), map_location="cpu")
    model = CAREMSA_Minimal(ck["full_config"]).to(device)
    model.load_state_dict(ck["model_state_dict"], strict=True)
    model.eval()
    return model


def extract_std_metrics(ds: str, preds: np.ndarray, ys: np.ndarray) -> dict:
    cm = compute_metrics(ds, preds, ys)
    if ds == "sims":
        return {
            "MAE": float(cm["MAE"]),
            "MAE_unc": float(np.mean(np.abs(preds - ys))),
            "Corr": float(cm["Corr"]),
            "Acc2": float(cm["Mult_acc_2"]),
            "F1": float(cm.get("F1_true", cm.get("F1_legacy", 0.0))),
            "Acc5": float(cm["Mult_acc_5"]),
            "Acc7_or_3": float(cm["Mult_acc_3"]),
        }
    return {
        "MAE": float(cm["MAE"]),
        "MAE_unc": float(np.mean(np.abs(preds - ys))),
        "Corr": float(cm["Corr"]),
        "Acc2": float(cm["Has0_acc_2"]),
        "F1": float(cm["Has0_F1"]),
        "Acc5": float(cm["Mult_acc_5"]),
        "Acc7_or_3": float(cm["Mult_acc_7"]),
    }


@torch.no_grad()
def forward_collect(model, split_dict, rates_tuple, mask_seed, device, batch_size=64):
    ds = LockedEvalDataset(split_dict, rates_tuple, mask_seed=mask_seed, noise_std=0.0)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    mus, vars_, comps, preds, ys = [], [], [], [], []
    for b in loader:
        l, a, v = b["text_m"].to(device), b["audio_m"].to(device), b["vision_m"].to(device)
        am, vm = b["audio_valid_mask"].to(device), b["vision_valid_mask"].to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True):
            out = model((v, a, l), complete_input=None, a_valid_mask=am, v_valid_mask=vm)
        mus.append(out["uni_mu"].float().cpu().numpy())
        vars_.append(out["uni_var"].float().cpu().numpy())
        comps.append(out["comp"].float().cpu().numpy())
        preds.append(out["sentiment_preds"].float().view(-1).cpu().numpy())
        ys.append(b["labels"]["M"].numpy().reshape(-1))
    return (
        np.concatenate(mus, axis=0),     # [N, 3]
        np.concatenate(vars_, axis=0),   # [N, 3]
        np.concatenate(comps, axis=0),   # [N, 3]
        np.concatenate(preds, axis=0),   # [N]
        np.concatenate(ys, axis=0),      # [N]
    )


def combine_strategies(mu: np.ndarray, var: np.ndarray, comp: np.ndarray) -> dict:
    """
    Compute the 4 branch combination strategies on frozen G02 outputs:
      A: Observed-Only Average (comp_m > 1e-6; fallback 1/3 if all 0)
      B: Uniform All-Branch Average (current G02)
      C: Completeness-Weighted Average (comp_m / sum(comp); fallback 1/3 if all 0)
      D: Uncertainty-Weighted Average (inverse-variance = softmax(-log(var)))
    """
    N = mu.shape[0]
    # B: Uniform All-Branch Average
    y_B = mu.mean(axis=1)

    # A: Observed-Only Average
    obs = (comp > 1e-6).astype(np.float32)
    obs_sum = obs.sum(axis=1, keepdims=True)
    w_A = np.where(obs_sum > 0, obs / np.maximum(obs_sum, 1e-8), 1.0 / 3.0)
    y_A = (w_A * mu).sum(axis=1)

    # C: Completeness-Weighted Average
    c_sum = comp.sum(axis=1, keepdims=True)
    w_C = np.where(c_sum > 1e-6, comp / np.maximum(c_sum, 1e-8), 1.0 / 3.0)
    y_C = (w_C * mu).sum(axis=1)

    # D: Uncertainty-Weighted Average (inverse-variance = softmax(-log(var)))
    inv_v = 1.0 / np.clip(var, 0.05, 10.0)
    w_D = inv_v / inv_v.sum(axis=1, keepdims=True)
    y_D = (w_D * mu).sum(axis=1)

    return {"A_obs_only": y_A, "B_uniform_all": y_B, "C_comp_weighted": y_C, "D_unc_weighted": y_D}


def win_loss_stats(y_B: np.ndarray, y_other: np.ndarray, y_true: np.ndarray, ds: str, tol: float = 1e-5):
    if ds == "sims":
        eB = np.abs(np.clip(y_B, -1.0, 1.0) - y_true)
        eO = np.abs(np.clip(y_other, -1.0, 1.0) - y_true)
    else:
        eB = np.abs(y_B - y_true)
        eO = np.abs(y_other - y_true)
    diff = eB - eO  # negative means B improved over other
    n = max(1, len(diff))
    pct_imp = float((diff < -tol).sum()) / n * 100.0
    pct_deg = float((diff > tol).sum()) / n * 100.0
    pct_tie = 100.0 - pct_imp - pct_deg
    return pct_imp, pct_deg, pct_tie, float(np.mean(diff))


@torch.no_grad()
def run_section_5_2_intervention(model, split_dict, ds_name, mask_seed, a_std_t, v_std_t, device, batch_size=64):
    """
    Section 5.2: Cross-Modal Information Source Intervention on completely dropped target modality.
    Strictly aligns text missing token ([UNK]=100, mapped to [MASK]=103 inside model)
    and A/V valid_mask + zero-missing positions with official `eval_harness.py`!
    """
    a_std_cpu = a_std_t.cpu()
    v_std_cpu = v_std_t.cpu()
    res = {}

    for tgt_idx, tgt_mod in enumerate(["L", "A", "V"]):
        rates_t = (1.0 if tgt_mod == "L" else 0.0, 1.0 if tgt_mod == "A" else 0.0, 1.0 if tgt_mod == "V" else 0.0)
        ds = LockedEvalDataset(split_dict, rates_t, mask_seed=mask_seed, noise_std=0.0)
        full_b = next(iter(DataLoader(ds, batch_size=len(ds), shuffle=False, num_workers=0)))
        L0 = full_b["text_m"].clone()
        A0 = full_b["audio_m"].clone()
        V0 = full_b["vision_m"].clone()
        AM0 = full_b["audio_valid_mask"].clone()
        VM0 = full_b["vision_valid_mask"].clone()
        Y0 = full_b["labels"]["M"].numpy().reshape(-1)
        N = len(Y0)

        rng_p = np.random.RandomState(mask_seed * 13 + tgt_idx * 7 + 19)
        perm = rng_p.permutation(N)
        if N > 1 and (perm == np.arange(N)).any():
            perm = np.roll(np.arange(N), 1)
            rng_p.shuffle(perm)
        p_idx = torch.from_numpy(perm).long()

        # Official eval_harness.py uses [UNK] = 100.0 for missing text tokens!
        UNK_ID = 100.0

        def make_variant(cond):
            L, A, V, AM, VM = L0.clone(), A0.clone(), V0.clone(), AM0.clone(), VM0.clone()
            other_mods = [m for m in ["L", "A", "V"] if m != tgt_mod]
            if cond == "Normal":
                return L, A, V, AM, VM
            if cond == "Other-Drop":
                for om in other_mods:
                    if om == "L":
                        ids = L[:, 0, :]
                        att = L[:, 1, :]
                        mid = (att > 0) & (ids != 101) & (ids != 102) & (ids != 0)
                        L[:, 0, :] = torch.where(mid, torch.full_like(ids, UNK_ID), ids)
                    elif om == "A":
                        A.zero_()
                    elif om == "V":
                        V.zero_()
                return L, A, V, AM, VM
            if cond == "Other-Shuffle":
                for om in other_mods:
                    if om == "L":
                        L = L[p_idx]
                    elif om == "A":
                        A = A[p_idx]
                        AM = AM[p_idx]
                    elif om == "V":
                        V = V[p_idx]
                        VM = VM[p_idx]
                return L, A, V, AM, VM
            if cond == "Other-Perturb":
                # Preserve exact missing masks & valid masks, perturb ONLY observed content
                g = torch.Generator().manual_seed(mask_seed * 29 + tgt_idx * 11 + 3)
                rng_tok = np.random.RandomState(mask_seed * 29 + tgt_idx * 11 + 3)
                for om in other_mods:
                    if om == "L":
                        ids = L[:, 0, :].clone()
                        att = L[:, 1, :]
                        is_obs = (att > 0) & (ids != 101) & (ids != 102) & (ids != 0) & (ids != 100) & (ids != 103)
                        pool = ids[is_obs].numpy()
                        if len(pool) > 0:
                            repl = rng_tok.choice(pool, size=int(is_obs.sum().item()), replace=True)
                            ids[is_obs] = torch.from_numpy(repl).to(ids.dtype)
                        L[:, 0, :] = ids
                    elif om == "A":
                        obs_a = (A.abs().sum(dim=-1) > 1e-7) & (AM > 0.5)
                        eps = torch.randn(A.shape, generator=g, dtype=torch.float32)
                        A = (A + obs_a.unsqueeze(-1).float() * eps * a_std_cpu.view(1, 1, -1) * 1.0) * obs_a.unsqueeze(-1).to(A.dtype)
                        assert torch.equal(obs_a, (A.abs().sum(dim=-1) > 1e-7) & (AM > 0.5))
                    elif om == "V":
                        obs_v = (V.abs().sum(dim=-1) > 1e-7) & (VM > 0.5)
                        eps = torch.randn(V.shape, generator=g, dtype=torch.float32)
                        V = (V + obs_v.unsqueeze(-1).float() * eps * v_std_cpu.view(1, 1, -1) * 1.0) * obs_v.unsqueeze(-1).to(V.dtype)
                        assert torch.equal(obs_v, (V.abs().sum(dim=-1) > 1e-7) & (VM > 0.5))
                return L, A, V, AM, VM
            raise ValueError(cond)

        def run_var(L, A, V, AM, VM):
            hats, mus, preds = [], [], []
            for s in range(0, N, batch_size):
                e = min(s + batch_size, N)
                l, a, v = L[s:e].to(device), A[s:e].to(device), V[s:e].to(device)
                am, vm = AM[s:e].to(device), VM[s:e].to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True):
                    out = model((v, a, l), complete_input=None, a_valid_mask=am, v_valid_mask=vm)
                hats.append(out["hat_latents"][tgt_idx].float().mean(dim=1).cpu())
                mus.append(out["uni_mu"][:, tgt_idx].float().cpu())
                preds.append(out["sentiment_preds"].float().view(-1).cpu())
            return torch.cat(hats, dim=0), torch.cat(mus, dim=0).numpy(), torch.cat(preds, dim=0).numpy()

        h0, mu0, p0 = run_var(*make_variant("Normal"))
        m_br0 = extract_std_metrics(ds_name, mu0, Y0)
        m_fu0 = extract_std_metrics(ds_name, p0, Y0)
        mod_out = {
            "Normal": {
                "branch_MAE": m_br0["MAE"], "branch_Corr": m_br0["Corr"],
                "joint_MAE": m_fu0["MAE"], "joint_Corr": m_fu0["Corr"],
                "mu_sens": 0.0, "hat_cos_dist": 0.0, "joint_mad": 0.0, "fixed_points": 0,
                "branch_MAE_delta": 0.0, "joint_MAE_delta": 0.0,
            }
        }
        for cond in ["Other-Shuffle", "Other-Drop", "Other-Perturb"]:
            hi, mui, pi = run_var(*make_variant(cond))
            m_bri = extract_std_metrics(ds_name, mui, Y0)
            m_fui = extract_std_metrics(ds_name, pi, Y0)
            cos_d = float((1.0 - F.cosine_similarity(h0, hi, dim=-1)).mean().item())
            mu_s = float(np.mean(np.abs(mu0 - mui)))
            mod_out[cond] = {
                "branch_MAE": m_bri["MAE"], "branch_Corr": m_bri["Corr"],
                "joint_MAE": m_fui["MAE"], "joint_Corr": m_fui["Corr"],
                "mu_sens": mu_s, "hat_cos_dist": cos_d,
                "joint_mad": float(np.mean(np.abs(p0 - pi))),
                "fixed_points": int(np.sum(perm == np.arange(N))) if cond == "Other-Shuffle" else 0,
                "branch_MAE_delta": m_bri["MAE"] - m_br0["MAE"],
                "joint_MAE_delta": m_fui["MAE"] - m_fu0["MAE"],
            }
        res[tgt_mod] = mod_out
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--confirm_frozen", action="store_true", default=False)
    ap.add_argument("--split", type=str, default="test", choices=["valid", "test"])
    args = ap.parse_args()
    if args.split == "test" and not args.confirm_frozen:
        raise RuntimeError("Refusing to run P3 on test split without --confirm_frozen.")

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    bp_rows = []   # 5.1 branch_predictability.csv
    int_rows = []  # 5.2 cross_modal_intervention.csv
    mbc_rows = []  # 5.3 missing_branch_contribution.csv

    ds_specs = [
        ("mosi", [("G02", [1111, 1112, 1113, 1114, 1115]), ("G06", [1111, 1112, 1113])]),
        ("sims", [("G02", [1111, 1112, 1113, 1114, 1115]), ("G06", [1111, 1112, 1113])]),
        ("mosei", [("G02", [1111, 1112, 1113])]),
    ]

    for ds_name, model_list in ds_specs:
        print(f"\n================ PHASE 6 P3 AUDITS: {ds_name.upper()} ({args.split}) ================", flush=True)
        cache = RawSplitCache(ds_name)
        split_dict = cache.splits[args.split]
        _, a_std = compute_robust_train_stats(cache.splits["train"]["audio"], cache.splits["train"]["audio_lengths"])
        _, v_std = compute_robust_train_stats(cache.splits["train"]["vision"], cache.splits["train"]["vision_lengths"])
        a_std_t = torch.from_numpy(a_std).float().to(device)
        v_std_t = torch.from_numpy(v_std).float().to(device)

        for m_name, seeds in model_list:
            # --- 5.1 Branch Predictability & 5.2 Intervention ---
            bp_acc = {(cname, br): [] for cname, _ in STRESS_6 for br in ["L", "A", "V", "Joint"]}
            int_acc = {(mod, cond): [] for mod in ["L", "A", "V"] for cond in ["Normal", "Other-Shuffle", "Other-Drop", "Other-Perturb"]}

            # --- 5.3 Missing Branch Contribution (G02 only) ---
            mbc_acc = {}

            for seed in seeds:
                model = load_minimal_model(m_name, ds_name, seed, device)

                # 5.1 on 6 stress cases
                for cname, r_tup in STRESS_6:
                    mu, var, comp, pred, y = forward_collect(model, split_dict, r_tup, seed, device)
                    for b_idx, b_name in enumerate(["L", "A", "V"]):
                        bp_acc[(cname, b_name)].append(extract_std_metrics(ds_name, mu[:, b_idx], y))
                    bp_acc[(cname, "Joint")].append(extract_std_metrics(ds_name, pred, y))

                    # 5.3 for complete_drop & single_modality (G02 only)
                    if m_name == "G02":
                        regime = "complete_drop" if cname.startswith("drop_") else "single_modality"
                        st_preds = combine_strategies(mu, var, comp)
                        key = (regime, cname)
                        mbc_acc.setdefault(key, []).append((st_preds, y, comp))

                # 5.2 Cross-Modal Intervention
                iv = run_section_5_2_intervention(model, split_dict, ds_name, seed, a_std_t, v_std_t, device)
                for mod in ["L", "A", "V"]:
                    for cond in ["Normal", "Other-Shuffle", "Other-Drop", "Other-Perturb"]:
                        int_acc[(mod, cond)].append(iv[mod][cond])

                # 5.3 for asymmetric_random & high_random (G02 only)
                if m_name == "G02":
                    for cname, r_tup in ASYM_4:
                        mu, var, comp, _, y = forward_collect(model, split_dict, r_tup, seed, device)
                        st_preds = combine_strategies(mu, var, comp)
                        mbc_acc.setdefault(("asymmetric_random", cname), []).append((st_preds, y, comp))
                    for cname, r_tup in HIGH_3:
                        mu, var, comp, _, y = forward_collect(model, split_dict, r_tup, seed, device)
                        st_preds = combine_strategies(mu, var, comp)
                        mbc_acc.setdefault(("high_random", cname), []).append((st_preds, y, comp))
                        # Also record subset where at least one modality is c==0 AND at least one is c>0
                        has_zero = (comp.min(axis=1) <= 1e-6) & (comp.max(axis=1) > 1e-6)
                        if has_zero.sum() >= 10:
                            sub_st = {k: v[has_zero] for k, v in st_preds.items()}
                            mbc_acc.setdefault(("high_random_zero_subset", cname), []).append((sub_st, y[has_zero], comp[has_zero]))

                del model
                torch.cuda.empty_cache()

            # Aggregate 5.1
            for cname, _ in STRESS_6:
                for br in ["L", "A", "V", "Joint"]:
                    lst = bp_acc[(cname, br)]
                    bp_rows.append({
                        "dataset": ds_name, "model": m_name, "n_seeds": len(seeds),
                        "condition": cname, "branch": br,
                        "MAE_mean": round(float(np.mean([x["MAE"] for x in lst])), 5),
                        "MAE_std": round(float(np.std([x["MAE"] for x in lst], ddof=0)), 5),
                        "Corr_mean": round(float(np.mean([x["Corr"] for x in lst])), 5),
                        "Acc2_mean": round(float(np.mean([x["Acc2"] for x in lst])), 2),
                        "F1_mean": round(float(np.mean([x["F1"] for x in lst])), 2),
                        "Acc5_mean": round(float(np.mean([x["Acc5"] for x in lst])), 2),
                        "Acc7_or_3_mean": round(float(np.mean([x["Acc7_or_3"] for x in lst])), 2),
                    })

            # Print quick 5.1 check
            for cname in ["drop_L", "drop_A", "drop_V"]:
                tgt = cname.split("_")[1]
                r_tgt = [r for r in bp_rows if r["dataset"] == ds_name and r["model"] == m_name and r["condition"] == cname and r["branch"] == tgt][-1]
                r_jnt = [r for r in bp_rows if r["dataset"] == ds_name and r["model"] == m_name and r["condition"] == cname and r["branch"] == "Joint"][-1]
                print(f"  [5.1 {ds_name} {m_name} {cname}] dropped-branch({tgt}) MAE={r_tgt['MAE_mean']:.4f} Corr={r_tgt['Corr_mean']:.4f} | Joint MAE={r_jnt['MAE_mean']:.4f} Corr={r_jnt['Corr_mean']:.4f}", flush=True)

            # Aggregate 5.2
            for mod in ["L", "A", "V"]:
                for cond in ["Normal", "Other-Shuffle", "Other-Drop", "Other-Perturb"]:
                    lst = int_acc[(mod, cond)]
                    int_rows.append({
                        "dataset": ds_name, "model": m_name, "n_seeds": len(seeds),
                        "dropped_target": mod, "intervention": cond,
                        "branch_MAE": round(float(np.mean([x["branch_MAE"] for x in lst])), 5),
                        "branch_MAE_delta": round(float(np.mean([x["branch_MAE_delta"] for x in lst])), 5),
                        "branch_Corr": round(float(np.mean([x["branch_Corr"] for x in lst])), 5),
                        "mu_sens": round(float(np.mean([x["mu_sens"] for x in lst])), 5),
                        "hat_cos_dist": round(float(np.mean([x["hat_cos_dist"] for x in lst])), 5),
                        "joint_MAE": round(float(np.mean([x["joint_MAE"] for x in lst])), 5),
                        "joint_MAE_delta": round(float(np.mean([x["joint_MAE_delta"] for x in lst])), 5),
                    })

            # Aggregate 5.3 (G02 only)
            if m_name == "G02":
                # Also compute per-regime averages
                by_regime = {}
                for (regime, cname), runs in mbc_acc.items():
                    row = {"dataset": ds_name, "n_seeds": len(seeds), "regime": regime, "case": cname}
                    is_degen_AC = regime in ("complete_drop", "single_modality")
                    row["note"] = "C==A_mathematically_degenerate" if is_degen_AC else "all_strategies_distinct"
                    for st_k in ["A_obs_only", "B_uniform_all", "C_comp_weighted", "D_unc_weighted"]:
                        ms = [extract_std_metrics(ds_name, st_preds[st_k], y) for st_preds, y, _ in runs]
                        row[f"{st_k}_MAE"] = round(float(np.mean([x["MAE"] for x in ms])), 5)
                        row[f"{st_k}_Corr"] = round(float(np.mean([x["Corr"] for x in ms])), 5)
                        row[f"{st_k}_Acc2"] = round(float(np.mean([x["Acc2"] for x in ms])), 2)
                        row[f"{st_k}_F1"] = round(float(np.mean([x["F1"] for x in ms])), 2)
                    # Sample-level win/loss stats: B vs A, B vs C, B vs D
                    for tag, cmp_k in [("vs_A", "A_obs_only"), ("vs_C", "C_comp_weighted"), ("vs_D", "D_unc_weighted")]:
                        wls = [win_loss_stats(st_preds["B_uniform_all"], st_preds[cmp_k], y, ds_name) for st_preds, y, _ in runs]
                        row[f"B_{tag}_imp_pct"] = round(float(np.mean([x[0] for x in wls])), 2)
                        row[f"B_{tag}_deg_pct"] = round(float(np.mean([x[1] for x in wls])), 2)
                        row[f"B_{tag}_tie_pct"] = round(float(np.mean([x[2] for x in wls])), 2)
                        row[f"B_{tag}_mae_diff"] = round(float(np.mean([x[3] for x in wls])), 5)
                    row["avg_n_samples"] = round(float(np.mean([len(y) for _, y, _ in runs])), 1)
                    mbc_rows.append(row)
                    by_regime.setdefault(regime, []).append(row)

                # Add regime summary averages
                for regime, rlist in by_regime.items():
                    srow = {"dataset": ds_name, "n_seeds": len(seeds), "regime": regime, "case": "REGIME_MEAN", "note": rlist[0]["note"]}
                    num_keys = [k for k in rlist[0].keys() if k not in ("dataset", "n_seeds", "regime", "case", "note")]
                    for nk in num_keys:
                        srow[nk] = round(float(np.mean([r[nk] for r in rlist])), 5 if "MAE" in nk or "Corr" in nk or "diff" in nk else 2)
                    mbc_rows.append(srow)
                    print(
                        f"  [5.3 {ds_name} {regime:23s}] A={srow['A_obs_only_MAE']:.4f} B={srow['B_uniform_all_MAE']:.4f} "
                        f"C={srow['C_comp_weighted_MAE']:.4f} D={srow['D_unc_weighted_MAE']:.4f} | "
                        f"B vs A: {srow['B_vs_A_mae_diff']:+.4f} (imp={srow['B_vs_A_imp_pct']:.1f}%, deg={srow['B_vs_A_deg_pct']:.1f}%)",
                        flush=True,
                    )

    # Save CSVs
    for fname, rows in [
        ("branch_predictability.csv", bp_rows),
        ("cross_modal_intervention.csv", int_rows),
        ("missing_branch_contribution.csv", mbc_rows),
    ]:
        with open(OUT_DIR / fname, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    (OUT_DIR / "phase6_p3_full.json").write_text(
        json.dumps({"split": args.split, "branch_predictability": bp_rows, "cross_modal_intervention": int_rows, "missing_branch_contribution": mbc_rows}, indent=2),
        encoding="utf-8",
    )
    print(f"\n[P6-P3 AUDIT] ALL DONE in {time.time()-t0:.1f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
