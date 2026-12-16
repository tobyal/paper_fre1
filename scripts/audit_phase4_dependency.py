"""
Phase 4A Audit #2: Cross-Modal Information Dependency Intervention (Strictly Validation-Only).
For each target modality m in {L, A, V}, fixes target modality input, missing mask, valid mask,
completeness, and label, and applies 5 controlled interventions to the OTHER two modalities:
  1. Original
  2. Other-Drop (complete drop of other two modalities)
  3. Other-Shuffle (cross-sample permutation of other two modalities WITH synchronized masks)
  4. Other-Corruption (extra r=0.8 missingness on other two modalities)
  5. Same-Completeness Shuffle (swap with nearest other-modality-completeness neighbor)
Evaluates C111, C011, P2B_C011_comp_rec (uncertainty + latent + fusion), plus C000 & P2A_C100_plain
(latent + fusion ONLY, never interpreting untrained uncertainty heads).
"""
import os
import sys
import csv
import json
import math
import time
import numpy as np
import torch
import torch.nn.functional as F

ROOT = "/mnt/sda/ubuntu/lkx/papers/paper_fre1"
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scripts.eval_harness import RawSplitCache, LockedEvalDataset
from exp_code.care_converge import CAREMSA_Converge

OUT_DIR = os.path.join(ROOT, "results/convergence/phase4/dependency")
CKPT_DIR = os.path.join(ROOT, "results/convergence/checkpoints")
os.makedirs(OUT_DIR, exist_ok=True)

MODELS = ["C111", "C011", "P2B_C011_comp_rec", "P2A_C100_plain", "C000"]
UNC_MODELS = {"C111", "C011", "P2B_C011_comp_rec"}
SEEDS = [1111, 1112, 1113, 1114, 1115]
RATES = [0.0, 0.5, 0.8]
MASK_SEEDS = [2026, 2027]
MODS = ["L", "A", "V"]


def extract_arrays(valid_split, rates_lav, mask_seed):
    ds = LockedEvalDataset(valid_split, rates_lav, mask_seed=mask_seed, noise_std=0.0)
    N = len(ds)
    text_m = np.stack([ds[i]["text_m"] for i in range(N)], axis=0)
    audio_m = np.stack([ds[i]["audio_m"] for i in range(N)], axis=0)
    vision_m = np.stack([ds[i]["vision_m"] for i in range(N)], axis=0)
    am = np.stack([ds[i]["audio_valid_mask"] for i in range(N)], axis=0)
    vm = np.stack([ds[i]["vision_valid_mask"] for i in range(N)], axis=0)
    y = np.array([float(np.asarray(ds[i]["labels"]["M"]).reshape(-1)[0]) for i in range(N)], dtype=np.float32)
    return {"text_m": text_m, "audio_m": audio_m, "vision_m": vision_m, "am": am, "vm": vm, "y": y}


def build_intervened(base, drop_all, corr_all, target_idx, mode, rng):
    N = len(base["y"])
    out = {k: v.copy() for k, v in base.items()}
    other_idxs = [i for i in range(3) if i != target_idx]

    if mode == "Original":
        return out
    elif mode == "Other-Drop":
        if 0 in other_idxs:
            out["text_m"] = drop_all["text_m"].copy()
        if 1 in other_idxs:
            out["audio_m"] = drop_all["audio_m"].copy()
            out["am"] = drop_all["am"].copy()
        if 2 in other_idxs:
            out["vision_m"] = drop_all["vision_m"].copy()
            out["vm"] = drop_all["vm"].copy()
        return out
    elif mode == "Other-Corruption":
        if 0 in other_idxs:
            out["text_m"] = corr_all["text_m"].copy()
        if 1 in other_idxs:
            out["audio_m"] = corr_all["audio_m"].copy()
            out["am"] = corr_all["am"].copy()
        if 2 in other_idxs:
            out["vision_m"] = corr_all["vision_m"].copy()
            out["vm"] = corr_all["vm"].copy()
        return out
    elif mode == "Other-Shuffle":
        perm = rng.permutation(N)
        # Ensure derangement (no fixed points)
        fixed = np.where(perm == np.arange(N))[0]
        if len(fixed) == 1:
            j = (fixed[0] + 1) % N
            perm[fixed[0]], perm[j] = perm[j], perm[fixed[0]]
        elif len(fixed) > 1:
            perm[fixed] = np.roll(perm[fixed], 1)
        if 0 in other_idxs:
            out["text_m"] = base["text_m"][perm].copy()
        if 1 in other_idxs:
            out["audio_m"] = base["audio_m"][perm].copy()
            out["am"] = base["am"][perm].copy()
        if 2 in other_idxs:
            out["vision_m"] = base["vision_m"][perm].copy()
            out["vm"] = base["vm"][perm].copy()
        return out
    elif mode == "Same-Comp-Shuffle":
        # Estimate completeness of each modality from base arrays directly
        ids = base["text_m"][:, 0, :]
        att = base["text_m"][:, 1, :] > 0.5
        is_unk = (ids == 100) & att
        # exclude CLS(101)/SEP(102) approximately as content completeness
        content = att & (ids != 101) & (ids != 102)
        c_l = np.sum(content & (~is_unk), axis=1) / np.maximum(np.sum(content, axis=1), 1)
        obs_a = (np.abs(base["audio_m"]).sum(axis=-1) > 1e-7) & (base["am"] > 0.5)
        c_a = obs_a.sum(axis=1) / np.maximum((base["am"] > 0.5).sum(axis=1), 1)
        obs_v = (np.abs(base["vision_m"]).sum(axis=-1) > 1e-7) & (base["vm"] > 0.5)
        c_v = obs_v.sum(axis=1) / np.maximum((base["vm"] > 0.5).sum(axis=1), 1)
        cs = [c_l, c_a, c_v]
        score = 0.5 * (cs[other_idxs[0]] + cs[other_idxs[1]])
        order = np.argsort(score, kind="mergesort")
        perm = np.arange(N)
        # Swap adjacent pairs in sorted completeness order (nearest-completeness different sample)
        for k in range(0, N - 1, 2):
            i1, i2 = order[k], order[k + 1]
            perm[i1] = i2
            perm[i2] = i1
        if N % 2 == 1:
            perm[order[-1]] = order[-2]
        if 0 in other_idxs:
            out["text_m"] = base["text_m"][perm].copy()
        if 1 in other_idxs:
            out["audio_m"] = base["audio_m"][perm].copy()
            out["am"] = base["am"][perm].copy()
        if 2 in other_idxs:
            out["vision_m"] = base["vision_m"][perm].copy()
            out["vm"] = base["vm"][perm].copy()
        return out
    else:
        raise ValueError(mode)


@torch.no_grad()
def forward_arrays(model, arr, device, batch_size=64):
    N = len(arr["y"])
    mus, logvars, vars_, pis, comps, preds = [], [], [], [], [], []
    raw_hs = [[], [], []]
    hat_hs = [[], [], []]
    for st in range(0, N, batch_size):
        ed = min(N, st + batch_size)
        l = torch.from_numpy(arr["text_m"][st:ed]).to(device)
        a = torch.from_numpy(arr["audio_m"][st:ed]).to(device)
        v = torch.from_numpy(arr["vision_m"][st:ed]).to(device)
        am = torch.from_numpy(arr["am"][st:ed]).to(device)
        vm = torch.from_numpy(arr["vm"][st:ed]).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True):
            hl, ha, hv, _ = model._encode_modalities(l, a, v, am, vm)
            o = model((v, a, l), complete_input=None, a_valid_mask=am, v_valid_mask=vm)
        mus.append(o["uni_mu"].float().cpu().numpy())
        vars_.append(o["uni_var"].float().cpu().numpy())
        logvars.append(o["uni_logvar"].float().cpu().numpy())
        pis.append(o["pi"].float().cpu().numpy())
        comps.append(o["comp"].float().cpu().numpy())
        preds.append(o["sentiment_preds"].float().cpu().numpy().reshape(-1))
        for mi, h_raw in enumerate([hl, ha, hv]):
            raw_hs[mi].append(h_raw.float().cpu().numpy())
            hat_hs[mi].append(o["hat_latents"][mi].float().cpu().numpy())
    return {
        "mu": np.concatenate(mus),
        "var": np.concatenate(vars_),
        "logvar": np.concatenate(logvars),
        "pi": np.concatenate(pis),
        "comp": np.concatenate(comps),
        "pred": np.concatenate(preds),
        "raw_h": [np.concatenate(x) for x in raw_hs],
        "hat_h": [np.concatenate(x) for x in hat_hs],
    }


def cosine_dist_tokens(h1, h2):
    # h1, h2: (N, K, D) -> mean cosine distance
    f1 = h1.reshape(-1, h1.shape[-1])
    f2 = h2.reshape(-1, h2.shape[-1])
    n1 = np.linalg.norm(f1, axis=-1) + 1e-8
    n2 = np.linalg.norm(f2, axis=-1) + 1e-8
    cos = np.sum(f1 * f2, axis=-1) / (n1 * n2)
    return float(np.mean(1.0 - np.clip(cos, -1.0, 1.0)))


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    interventions = ["Other-Drop", "Other-Shuffle", "Other-Corruption", "Same-Comp-Shuffle"]
    summary_rows = []
    detailed = {}

    ds_targets = os.environ.get("P4_DEPEND_DS", "mosi,sims").split(",")
    for ds_name in ds_targets:
        cache = RawSplitCache(ds_name)
        cache.splits.pop("test", None)
        assert "test" not in cache.splits
        valid_split = cache.splits["valid"]
        label_std = float(np.std(cache.splits["train"]["labels"]))
        detailed[ds_name] = {}

        # Pre-extract deterministic intervention datasets for all (rate, mask_seed)
        ds_cache = {}
        for ms in MASK_SEEDS:
            drop_all = extract_arrays(valid_split, (1.0, 1.0, 1.0), ms)
            corr_all = extract_arrays(valid_split, (0.8, 0.8, 0.8), ms + 77)
            for r in RATES:
                base = extract_arrays(valid_split, (r, r, r), ms)
                ds_cache[(r, ms)] = (base, drop_all, corr_all)

        print(f"\n[DEPEND] Dataset={ds_name} | rates={RATES} x mask_seeds={MASK_SEEDS}", flush=True)
        for mname in MODELS:
            has_unc = mname in UNC_MODELS
            # Accumulate across seeds, rates, mask_seeds per (target_mod, intervention)
            acc = {(mi, intv): [] for mi in range(3) for intv in interventions}

            for seed in SEEDS:
                ck = torch.load(os.path.join(CKPT_DIR, f"{mname}_{ds_name}_s{seed}.pt"), map_location="cpu")
                model = CAREMSA_Converge(ck["full_config"]).to(device)
                model.load_state_dict(ck["model_state_dict"], strict=True)
                model.eval()

                for ms in MASK_SEEDS:
                    for r in RATES:
                        base, drop_all, corr_all = ds_cache[(r, ms)]
                        orig_out = forward_arrays(model, base, device)
                        y = base["y"]
                        for mi in range(3):
                            for intv in interventions:
                                rng = np.random.RandomState(ms * 1000 + int(r * 100) + mi * 10)
                                arr_int = build_intervened(base, drop_all, corr_all, mi, intv, rng)
                                int_out = forward_arrays(model, arr_int, device)

                                # Sanity: target modality completeness must be unchanged!
                                c_diff = float(np.max(np.abs(orig_out["comp"][:, mi] - int_out["comp"][:, mi])))
                                raw_cd = cosine_dist_tokens(orig_out["raw_h"][mi], int_out["raw_h"][mi])
                                hat_cd = cosine_dist_tokens(orig_out["hat_h"][mi], int_out["hat_h"][mi])
                                assert y.ndim == 1 and orig_out["pred"].ndim == 1 and orig_out["mu"].ndim == 2
                                fused_mae_orig = float(np.mean(np.abs(orig_out["pred"] - y)))
                                fused_mae_int = float(np.mean(np.abs(int_out["pred"] - y)))

                                rec = {
                                    "comp_max_diff": c_diff,
                                    "raw_latent_cos_dist": raw_cd,
                                    "hat_latent_cos_dist": hat_cd,
                                    "fused_mae_delta": fused_mae_int - fused_mae_orig,
                                    "fused_pred_sens": float(np.mean(np.abs(orig_out["pred"] - int_out["pred"]))),
                                }
                                if has_unc:
                                    mu_o = orig_out["mu"][:, mi]
                                    mu_i = int_out["mu"][:, mi]
                                    lv_o = orig_out["logvar"][:, mi]
                                    lv_i = int_out["logvar"][:, mi]
                                    vo_o = orig_out["var"][:, mi] * (label_std ** 2)
                                    vo_i = int_out["var"][:, mi] * (label_std ** 2)
                                    nll_o = float(np.mean(0.5 * (np.log(2.0 * math.pi * vo_o) + ((y - mu_o) ** 2) / vo_o)))
                                    nll_i = float(np.mean(0.5 * (np.log(2.0 * math.pi * vo_i) + ((y - mu_i) ** 2) / vo_i)))
                                    rec.update({
                                        "pred_sens": float(np.mean(np.abs(mu_o - mu_i))),
                                        "logvar_sens": float(np.mean(np.abs(lv_o - lv_i))),
                                        "branch_mae_orig": float(np.mean(np.abs(mu_o - y))),
                                        "branch_mae_int": float(np.mean(np.abs(mu_i - y))),
                                        "branch_mae_delta": float(np.mean(np.abs(mu_i - y)) - np.mean(np.abs(mu_o - y))),
                                        "branch_nll_delta": nll_i - nll_o,
                                        "pi_sens": float(np.mean(np.abs(orig_out["pi"][:, mi] - int_out["pi"][:, mi]))),
                                    })
                                acc[(mi, intv)].append(rec)
                del model
                torch.cuda.empty_cache()

            detailed[ds_name][mname] = {}
            for intv in interventions:
                # Average across modalities too for concise summary + per-modality rows
                for mi, mn in enumerate(MODS):
                    recs = acc[(mi, intv)]
                    row = {
                        "dataset": ds_name,
                        "model": mname,
                        "has_uncertainty_head": has_unc,
                        "target_modality": mn,
                        "intervention": intv,
                        "comp_max_diff": round(float(np.max([x["comp_max_diff"] for x in recs])), 7),
                        "raw_latent_cos_dist": round(float(np.mean([x["raw_latent_cos_dist"] for x in recs])), 6),
                        "hat_latent_cos_dist": round(float(np.mean([x["hat_latent_cos_dist"] for x in recs])), 6),
                        "fused_pred_sens": round(float(np.mean([x["fused_pred_sens"] for x in recs])), 5),
                        "fused_mae_delta": round(float(np.mean([x["fused_mae_delta"] for x in recs])), 5),
                    }
                    if has_unc:
                        for k in ["pred_sens", "logvar_sens", "branch_mae_orig", "branch_mae_int", "branch_mae_delta", "branch_nll_delta", "pi_sens"]:
                            row[k] = round(float(np.mean([x[k] for x in recs])), 5)
                    else:
                        for k in ["pred_sens", "logvar_sens", "branch_mae_orig", "branch_mae_int", "branch_mae_delta", "branch_nll_delta", "pi_sens"]:
                            row[k] = "N/A"
                    summary_rows.append(row)
                    detailed[ds_name][mname].setdefault(intv, {})[mn] = row

                # Print concise mean-across-3-modalities line
                all_m = [detailed[ds_name][mname][intv][mn] for mn in MODS]
                if has_unc:
                    print(
                        f"  {ds_name} {mname:18s} | {intv:17s} | rawCD={np.mean([x['raw_latent_cos_dist'] for x in all_m]):.6f} "
                        f"hatCD={np.mean([x['hat_latent_cos_dist'] for x in all_m]):.4f} | "
                        f"muSens={np.mean([x['pred_sens'] for x in all_m]):.4f} lvSens={np.mean([x['logvar_sens'] for x in all_m]):.4f} | "
                        f"dBrMAE={np.mean([x['branch_mae_delta'] for x in all_m]):+.4f} dNLL={np.mean([x['branch_nll_delta'] for x in all_m]):+.4f} "
                        f"dFuseMAE={np.mean([x['fused_mae_delta'] for x in all_m]):+.4f}",
                        flush=True,
                    )
                else:
                    print(
                        f"  {ds_name} {mname:18s} | {intv:17s} | rawCD={np.mean([x['raw_latent_cos_dist'] for x in all_m]):.6f} "
                        f"hatCD={np.mean([x['hat_latent_cos_dist'] for x in all_m]):.4f} | "
                        f"dFuseMAE={np.mean([x['fused_mae_delta'] for x in all_m]):+.4f} (no unc head)",
                        flush=True,
                    )

    sfx = ("_" + os.environ["P4_DEPEND_DS"]) if "P4_DEPEND_DS" in os.environ else ""
    csv_path = os.path.join(OUT_DIR, f"cross_modal_dependency_summary{sfx}.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)
    with open(os.path.join(OUT_DIR, f"cross_modal_dependency_summary{sfx}.json"), "w") as f:
        json.dump(detailed, f, indent=2)
    print(f"\n[DEPEND] DONE in {time.time()-t0:.1f}s -> {csv_path}")


if __name__ == "__main__":
    main()
