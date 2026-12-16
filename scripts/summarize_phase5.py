#!/usr/bin/env python3
"""
Phase 5 Comprehensive Aggregator, Stress/Noise Evaluator, Section 8.2 Recovery Audit,
and Section 9.3 Complexity / Latency / Peak-VRAM Benchmark.

Strictly Validation-Only (pops test split immediately; zero test keys verified).
"""
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path("/mnt/sda/ubuntu/lkx/papers/paper_fre1")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.eval_harness import RawSplitCache, LockedEvalDataset, compute_metrics
from exp_code.care_converge import CAREMSA_Converge
from exp_code.care_refine import CAREMSA_Refine
from exp_code.care_minimal import CAREMSA_Minimal
from exp_code.train_converge import compute_robust_train_stats

P5_DIR = ROOT / "results/convergence/phase5"
SCR_DIR = P5_DIR / "screening"
CKPT_DIR = P5_DIR / "checkpoints"
DIAG_DIR = P5_DIR / "diagnostics"
DIAG_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [1111, 1112]
RATES = [round(0.1 * i, 1) for i in range(10)]
MASK_SEEDS = [2026, 2027]
MODELS_ALL = [
    "C000", "C111", "P2B_C011_comp_rec", "P2A_C100_plain",
    "F02", "G01", "G02", "G03", "G04", "G05"
]
MODELS_P5B = ["F02", "G01", "G02", "G03", "G04", "G05"]
STRESS_CASES = [
    ("only_L", (0.0, 1.0, 1.0)),
    ("only_A", (1.0, 0.0, 1.0)),
    ("only_V", (1.0, 1.0, 0.0)),
    ("drop_L", (1.0, 0.0, 0.0)),
    ("drop_A", (0.0, 1.0, 0.0)),
    ("drop_V", (0.0, 0.0, 1.0)),
]
NOISE_MODES = ["Audio-only", "Vision-only", "Audio+Vision"]
NOISE_SIGMAS = [0.0, 0.1, 0.3, 0.5, 1.0]


def get_json_path(model_id, ds, seed):
    if model_id in ("C000", "C111"):
        return ROOT / f"results/convergence/phase1_factorial/{model_id}_{ds}_s{seed}.json"
    if model_id in ("P2B_C011_comp_rec", "P2A_C100_plain"):
        return ROOT / f"results/convergence/phase2_internal/{model_id}_{ds}_s{seed}.json"
    if model_id == "F02":
        return ROOT / f"results/convergence/phase4/screening/F02_{ds}_s{seed}.json"
    return SCR_DIR / f"{model_id}_{ds}_s{seed}.json"


def get_ckpt_path(model_id, ds, seed):
    if model_id in ("C000", "C111", "P2B_C011_comp_rec", "P2A_C100_plain"):
        return ROOT / f"results/convergence/checkpoints/{model_id}_{ds}_s{seed}.pt"
    if model_id == "F02":
        return ROOT / f"results/convergence/phase4/checkpoints/F02_{ds}_s{seed}.pt"
    return CKPT_DIR / f"{model_id}_{ds}_s{seed}.pt"


def extract_arch_metrics(d, ds):
    am = d["architecture_selection_metrics"]
    pr = d["per_rate_metrics"]
    def avg_r(rs):
        return float(np.mean([pr[f"{r:.1f}"]["MAE"] for r in rs]))
    acc2 = am["Has0_acc_2"] if ds == "mosi" else am["Mult_acc_2"]
    wf1 = am["Has0_F1"] if ds == "mosi" else am.get("F1_true", am.get("F1_legacy", 0.0))
    fg = am["Mult_acc_7"] if ds == "mosi" else am["Mult_acc_3"]
    return {
        "MAE": float(am["MAE"]),
        "Corr": float(am["Corr"]),
        "Acc2": float(acc2),
        "WF1": float(wf1),
        "Acc5": float(am["Mult_acc_5"]),
        "FG": float(fg),
        "Clean": avg_r([0.0]),
        "Low": avg_r([0.1, 0.2, 0.3]),
        "Med": avg_r([0.4, 0.5, 0.6]),
        "High": avg_r([0.7, 0.8, 0.9]),
        "Ext": avg_r([0.8, 0.9]),
    }


def load_model(model_id, ds, seed, device):
    js = json.loads(get_json_path(model_id, ds, seed).read_text(encoding="utf-8"))
    ck = torch.load(get_ckpt_path(model_id, ds, seed), map_location="cpu")
    cfg = ck.get("full_config", js["full_config"]) if isinstance(ck, dict) else js["full_config"]
    sd = ck["model_state_dict"] if isinstance(ck, dict) and "model_state_dict" in ck else ck

    if model_id in ("C000", "C111", "P2B_C011_comp_rec", "P2A_C100_plain"):
        model = CAREMSA_Converge(cfg)
    elif model_id == "F02":
        model = CAREMSA_Refine(cfg)
    else:
        model = CAREMSA_Minimal(cfg)
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()
    return model, cfg, js


@torch.no_grad()
def eval_stress_and_noise(model, valid_split, ds_name, a_std_t, v_std_t, device, batch_size=64):
    # 1. Six complete-drop stress cases
    stress_out = {}
    for cname, rates_t in STRESS_CASES:
        maes, uncs = [], []
        for ms in MASK_SEEDS:
            ds = LockedEvalDataset(valid_split, rates_t, mask_seed=ms, noise_std=0.0)
            loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
            ps, ys = [], []
            for b in loader:
                l, a, v = b["text_m"].to(device), b["audio_m"].to(device), b["vision_m"].to(device)
                am, vm = b["audio_valid_mask"].to(device), b["vision_valid_mask"].to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True):
                    out = model((v, a, l), complete_input=None, a_valid_mask=am, v_valid_mask=vm)
                ps.append(out["sentiment_preds"].float().view(-1).cpu().numpy())
                ys.append(b["labels"]["M"].numpy().reshape(-1))
            p = np.concatenate(ps)
            y = np.concatenate(ys)
            maes.append(float(compute_metrics(ds_name, p, y)["MAE"]))
            uncs.append(float(np.mean(np.abs(p - y))))
        stress_out[cname] = (float(np.mean(maes)), float(np.mean(uncs)))

    # 2. Scale-aware noise diagnostic (r=0.5, pre-norm observed-only, preserving exact masks)
    noise_out = {}
    for nmode in NOISE_MODES:
        for sg in NOISE_SIGMAS:
            maes = []
            for ms in MASK_SEEDS:
                ds = LockedEvalDataset(valid_split, (0.5, 0.5, 0.5), mask_seed=ms, noise_std=0.0)
                loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
                g_cpu = torch.Generator().manual_seed(ms * 10007 + int(round(sg * 100)) * 31 + NOISE_MODES.index(nmode))
                ps, ys = [], []
                for b in loader:
                    l, a, v = b["text_m"].to(device), b["audio_m"].to(device), b["vision_m"].to(device)
                    am, vm = b["audio_valid_mask"].to(device), b["vision_valid_mask"].to(device)
                    obs_a = (a.abs().sum(dim=-1) > 1e-7) & (am > 0.5)
                    obs_v = (v.abs().sum(dim=-1) > 1e-7) & (vm > 0.5)
                    if sg > 0.0:
                        if nmode in ("Audio-only", "Audio+Vision"):
                            eps_a = torch.randn(a.shape, generator=g_cpu, dtype=torch.float32).to(device)
                            a = (a + obs_a.unsqueeze(-1).float() * eps_a * a_std_t.view(1, 1, -1) * sg) * obs_a.unsqueeze(-1).to(a.dtype)
                        if nmode in ("Vision-only", "Audio+Vision"):
                            eps_v = torch.randn(v.shape, generator=g_cpu, dtype=torch.float32).to(device)
                            v = (v + obs_v.unsqueeze(-1).float() * eps_v * v_std_t.view(1, 1, -1) * sg) * obs_v.unsqueeze(-1).to(v.dtype)
                    assert torch.equal(obs_a, (a.abs().sum(dim=-1) > 1e-7) & (am > 0.5))
                    assert torch.equal(obs_v, (v.abs().sum(dim=-1) > 1e-7) & (vm > 0.5))
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True):
                        out = model((v, a, l), complete_input=None, a_valid_mask=am, v_valid_mask=vm)
                    ps.append(out["sentiment_preds"].float().view(-1).cpu().numpy())
                    ys.append(b["labels"]["M"].numpy().reshape(-1))
                p = np.concatenate(ps)
                y = np.concatenate(ys)
                maes.append(float(compute_metrics(ds_name, p, y)["MAE"]))
            noise_out[(nmode, sg)] = float(np.mean(maes))
    return stress_out, noise_out


@torch.no_grad()
def run_recovery_effectiveness_audit(model, valid_split, a_std_t, v_std_t, device, batch_size=64):
    """
    Section 8.2: Cross-Modal Recovery Effectiveness Audit on best minimal candidates.
    Evaluates Normal, Other-Drop, Other-Shuffle, and Other-Perturb-PreserveMask
    on both r=0.5 and target_dropped (c_target=0, other 2 modalities observable).
    """
    results = {}
    a_std_cpu = a_std_t.cpu()
    v_std_cpu = v_std_t.cpu()

    for setting_name, rate_mode in [("r0.5", "half"), ("target_dropped", "drop_tgt")]:
        results[setting_name] = {}
        for tgt_idx, tgt_mod in enumerate(["L", "A", "V"]):
            if rate_mode == "half":
                rates_t = (0.5, 0.5, 0.5)
            else:
                rates_t = (
                    1.0 if tgt_mod == "L" else 0.0,
                    1.0 if tgt_mod == "A" else 0.0,
                    1.0 if tgt_mod == "V" else 0.0,
                )
            ds = LockedEvalDataset(valid_split, rates_t, mask_seed=2026, noise_std=0.0)
            loader = DataLoader(ds, batch_size=len(ds), shuffle=False, num_workers=0)
            full_b = next(iter(loader))
            L0 = full_b["text_m"].clone()        # [N, 3, T_l] (ids, mask, type_ids)
            A0 = full_b["audio_m"].clone()       # [N, T_a, Da]
            V0 = full_b["vision_m"].clone()      # [N, T_v, Dv]
            AM0 = full_b["audio_valid_mask"].clone()
            VM0 = full_b["vision_valid_mask"].clone()
            Y0 = full_b["labels"]["M"].numpy().reshape(-1)
            N = len(Y0)

            rng_p = np.random.RandomState(20260 + tgt_idx)
            perm = rng_p.permutation(N)
            if N > 1 and (perm == np.arange(N)).any():
                perm = np.roll(np.arange(N), 1)
                rng_p.shuffle(perm)
            p_idx = torch.from_numpy(perm).long()

            # Infer mask token id from L0 (103 for BERT-base/Chinese)
            mask_tok_id = 103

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
                            L[:, 0, :] = torch.where(mid, torch.full_like(ids, mask_tok_id), ids)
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
                if cond == "Other-Perturb-PreserveMask":
                    g = torch.Generator().manual_seed(9090 + tgt_idx)
                    rng_tok = np.random.RandomState(9090 + tgt_idx)
                    for om in other_mods:
                        if om == "L":
                            ids = L[:, 0, :].clone()
                            att = L[:, 1, :]
                            is_obs = (att > 0) & (ids != 101) & (ids != 102) & (ids != 0) & (ids != mask_tok_id) & (ids != 100)
                            pool = ids[is_obs].numpy()
                            if len(pool) > 0:
                                repl = rng_tok.choice(pool, size=int(is_obs.sum().item()), replace=True)
                                ids[is_obs] = torch.from_numpy(repl).to(ids.dtype)
                            L[:, 0, :] = ids
                        elif om == "A":
                            obs_a = (A.abs().sum(dim=-1) > 1e-7) & (AM > 0.5)
                            eps = torch.randn(A.shape, generator=g, dtype=torch.float32)
                            A = (A + obs_a.unsqueeze(-1).float() * eps * a_std_cpu.view(1, 1, -1) * 1.0) * obs_a.unsqueeze(-1).to(A.dtype)
                        elif om == "V":
                            obs_v = (V.abs().sum(dim=-1) > 1e-7) & (VM > 0.5)
                            eps = torch.randn(V.shape, generator=g, dtype=torch.float32)
                            V = (V + obs_v.unsqueeze(-1).float() * eps * v_std_cpu.view(1, 1, -1) * 1.0) * obs_v.unsqueeze(-1).to(V.dtype)
                    return L, A, V, AM, VM
                raise ValueError(cond)

            def eval_variant(L, A, V, AM, VM):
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

            h0, mu0, p0 = eval_variant(*make_variant("Normal"))
            mae_br_0 = float(np.mean(np.abs(mu0 - Y0)))
            mae_fu_0 = float(np.mean(np.abs(p0 - Y0)))
            corr_br_0 = float(np.corrcoef(mu0, Y0)[0, 1]) if np.std(mu0) > 1e-8 else 0.0
            svar_0 = float(h0.var(dim=0).mean().item())

            mod_res = {
                "Normal": {
                    "branch_mae_unc": round(mae_br_0, 5),
                    "branch_corr": round(corr_br_0, 5),
                    "fused_mae_unc": round(mae_fu_0, 5),
                    "hat_inter_var": round(svar_0, 5),
                }
            }
            for cond in ["Other-Drop", "Other-Shuffle", "Other-Perturb-PreserveMask"]:
                hi, mui, pi = eval_variant(*make_variant(cond))
                cos_d = float((1.0 - F.cosine_similarity(h0, hi, dim=-1)).mean().item())
                mu_s = float(np.mean(np.abs(mu0 - mui)))
                mae_br_i = float(np.mean(np.abs(mui - Y0)))
                mae_fu_i = float(np.mean(np.abs(pi - Y0)))
                corr_br_i = float(np.corrcoef(mui, Y0)[0, 1]) if np.std(mui) > 1e-8 else 0.0
                svar_i = float(hi.var(dim=0).mean().item())
                mod_res[cond] = {
                    "hat_cos_dist": round(cos_d, 5),
                    "mu_sens": round(mu_s, 5),
                    "branch_mae_unc": round(mae_br_i, 5),
                    "branch_mae_delta": round(mae_br_i - mae_br_0, 5),
                    "branch_corr": round(corr_br_i, 5),
                    "fused_mae_unc": round(mae_fu_i, 5),
                    "fused_mae_delta": round(mae_fu_i - mae_fu_0, 5),
                    "hat_inter_var": round(svar_i, 5),
                }
            results[setting_name][tgt_mod] = mod_res
    return results


@torch.no_grad()
def benchmark_complexity(model_id, ds_name, valid_split, device):
    model, cfg, js = load_model(model_id, ds_name, 1111, device)
    total_p = sum(p.numel() for p in model.parameters())
    bert_p = sum(p.numel() for n, p in model.named_parameters() if n.startswith("bert.") or n.startswith("text_enc.bert."))
    non_bert_p = total_p - bert_p

    if hasattr(model, "count_parameters_phase5"):
        pc = model.count_parameters_phase5()
        tr_nb = pc["active_non_bert_parameters"]
        inf_nb = pc["inference_active_non_bert_parameters"]
    else:
        pc = js.get("parameter_counts", {})
        if "active_non_bert_parameters" in pc:
            tr_nb = pc["active_non_bert_parameters"]
        elif "active_parameters" in js:
            tr_nb = js["active_parameters"] - bert_p
        else:
            tr_nb = non_bert_p
        inf_nb = tr_nb

    rec_layers = cfg.get("rec_depth", 2) if cfg.get("use_cm_mlr", True) else 0
    fuse_layers = cfg.get("fuse_depth", 2) if cfg.get("use_syn_fusion", True) else 0
    tf_layers = rec_layers + fuse_layers

    aux_terms = []
    if cfg.get("use_corr_loss", True) and cfg.get("w_corr", 0.1) > 0:
        aux_terms.append("corr")
    if model_id in ("G01", "G02", "G03", "G04", "G05"):
        if cfg.get("use_branch_supervision", True):
            aux_terms.append("branch_sl1")
        if cfg.get("use_variance_head", False) and cfg.get("use_beta_nll", False):
            aux_terms.append("beta_nll")
        if cfg.get("use_ranking_loss", False) and cfg.get("w_rank", 0.0) > 0:
            aux_terms.append("rank")
        if cfg.get("use_complete_branch", False):
            if cfg.get("w_comp_task", 0.0) > 0:
                aux_terms.append("comp_task")
            if cfg.get("use_local_reconstruction", False) and cfg.get("w_rec", 0.0) > 0:
                aux_terms.append("local_rec")
    else:
        if cfg.get("use_evidential", True):
            if cfg.get("w_uni", 0.25) > 0:
                aux_terms.extend(["branch_sl1", "beta_nll"])
            if cfg.get("w_rank", 0.10) > 0:
                aux_terms.append("rank")
        if cfg.get("use_priv_distill", True):
            if cfg.get("w_comp_task", 0.50) > 0:
                aux_terms.append("comp_task")
            if cfg.get("w_rec", 0.30) > 0:
                aux_terms.append("local_rec")
            if cfg.get("w_distill", 0.0) > 0:
                aux_terms.append("global_distill")
            if cfg.get("w_rel", 0.0) > 0:
                aux_terms.append("rel_cons")

    train_secs, peak_train_mbs = [], []
    for s in SEEDS:
        d = json.loads(get_json_path(model_id, ds_name, s).read_text(encoding="utf-8"))
        train_secs.append(float(d.get("training_seconds", 0.0)))
        if "peak_gpu_memory_mb" in d:
            peak_train_mbs.append(float(d["peak_gpu_memory_mb"]))

    ds = LockedEvalDataset(valid_split, (0.5, 0.5, 0.5), mask_seed=2026)
    b = next(iter(DataLoader(ds, batch_size=64, shuffle=False)))
    l, a, v = b["text_m"].to(device), b["audio_m"].to(device), b["vision_m"].to(device)
    am, vm = b["audio_valid_mask"].to(device), b["vision_valid_mask"].to(device)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    for _ in range(10):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True):
            _ = model((v, a, l), complete_input=None, a_valid_mask=am, v_valid_mask=vm)
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    n_rep = 50
    for _ in range(n_rep):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True):
            _ = model((v, a, l), complete_input=None, a_valid_mask=am, v_valid_mask=vm)
    torch.cuda.synchronize(device)
    lat_ms = (time.perf_counter() - t0) * 1000.0 / n_rep
    peak_inf_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)

    del model
    torch.cuda.empty_cache()

    return {
        "dataset": ds_name,
        "model": model_id,
        "total_params": int(total_p),
        "non_bert_params": int(non_bert_p),
        "train_active_nb_params": int(tr_nb),
        "infer_active_nb_params": int(inf_nb),
        "rec_layers": int(rec_layers),
        "fuse_layers": int(fuse_layers),
        "total_tf_layers": int(tf_layers),
        "num_aux_losses": len(aux_terms),
        "aux_loss_list": "+".join(aux_terms),
        "train_seconds_mean": round(float(np.mean(train_secs)), 1),
        "peak_train_gpu_mb": round(float(np.mean(peak_train_mbs)), 1) if peak_train_mbs else None,
        "infer_latency_ms_b64": round(lat_ms, 3),
        "peak_infer_gpu_mb": round(peak_inf_mb, 1),
    }


def main():
    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    paired_rows = []
    per_rate_rows = []
    summary_by_ds = {}

    for ds_name in ["mosi", "sims"]:
        summary_by_ds[ds_name] = {}
        ref_f02 = [extract_arch_metrics(json.loads(get_json_path("F02", ds_name, s).read_text(encoding="utf-8")), ds_name) for s in SEEDS]
        ref_c111 = [extract_arch_metrics(json.loads(get_json_path("C111", ds_name, s).read_text(encoding="utf-8")), ds_name) for s in SEEDS]
        f02_mae = float(np.mean([r["MAE"] for r in ref_f02]))
        f02_high = float(np.mean([r["High"] for r in ref_f02]))
        f02_corr = float(np.mean([r["Corr"] for r in ref_f02]))
        f02_a5 = float(np.mean([r["Acc5"] for r in ref_f02]))
        f02_fg = float(np.mean([r["FG"] for r in ref_f02]))
        c111_mae = float(np.mean([r["MAE"] for r in ref_c111]))

        for m in MODELS_ALL:
            raws = [json.loads(get_json_path(m, ds_name, s).read_text(encoding="utf-8")) for s in SEEDS]
            ms = [extract_arch_metrics(r, ds_name) for r in raws]
            mae_s = [x["MAE"] for x in ms]
            mae_mean = float(np.mean(mae_s))
            mae_std = float(np.std(mae_s, ddof=0))
            high_mean = float(np.mean([x["High"] for x in ms]))
            corr_mean = float(np.mean([x["Corr"] for x in ms]))
            a5_mean = float(np.mean([x["Acc5"] for x in ms]))
            fg_mean = float(np.mean([x["FG"] for x in ms]))

            rel_f02 = (mae_mean - f02_mae) / f02_mae * 100.0
            rel_c111 = (mae_mean - c111_mae) / c111_mae * 100.0
            rel_high_f02 = (high_mean - f02_high) / f02_high * 100.0
            d_corr = corr_mean - f02_corr
            d_a5 = a5_mean - f02_a5
            d_fg = fg_mean - f02_fg

            diffs_f02 = [ms[i]["MAE"] - ref_f02[i]["MAE"] for i in range(2)]
            cons_f02 = "BOTH_BETTER" if all(d < 0 for d in diffs_f02) else ("BOTH_WORSE" if all(d > 0 for d in diffs_f02) else "MIXED")
            tol_ok = (rel_f02 <= 1.0) and (rel_high_f02 <= 2.0) and (d_corr >= -0.01) and (d_a5 >= -1.0) and (d_fg >= -1.0)

            row = {
                "dataset": ds_name,
                "model": m,
                "mae_s1111": round(mae_s[0], 5),
                "mae_s1112": round(mae_s[1], 5),
                "mae_mean": round(mae_mean, 5),
                "mae_std": round(mae_std, 5),
                "rel_vs_F02_pct": round(rel_f02, 3),
                "rel_vs_C111_pct": round(rel_c111, 3),
                "seed_cons_vs_F02": cons_f02,
                "clean_mae": round(float(np.mean([x["Clean"] for x in ms])), 5),
                "low_mae": round(float(np.mean([x["Low"] for x in ms])), 5),
                "med_mae": round(float(np.mean([x["Med"] for x in ms])), 5),
                "high_mae": round(high_mean, 5),
                "high_rel_vs_F02_pct": round(rel_high_f02, 3),
                "ext_mae": round(float(np.mean([x["Ext"] for x in ms])), 5),
                "corr": round(corr_mean, 5),
                "corr_delta_vs_F02": round(d_corr, 5),
                "acc2": round(float(np.mean([x["Acc2"] for x in ms])), 2),
                "wf1": round(float(np.mean([x["WF1"] for x in ms])), 2),
                "acc5": round(a5_mean, 2),
                "fg_acc": round(fg_mean, 2),
                "tol_ok_vs_F02": tol_ok,
            }
            paired_rows.append(row)
            summary_by_ds[ds_name][m] = row

            for r in RATES:
                rk = f"{r:.1f}"
                pr_mae = float(np.mean([raws[i]["per_rate_metrics"][rk]["MAE"] for i in range(2)]))
                pr_corr = float(np.mean([raws[i]["per_rate_metrics"][rk]["Corr"] for i in range(2)]))
                per_rate_rows.append({
                    "dataset": ds_name, "model": m, "rate": rk,
                    "mae": round(pr_mae, 5), "corr": round(pr_corr, 5),
                })

    with open(P5_DIR / "phase5_paired_comparisons.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(paired_rows[0].keys()))
        w.writeheader()
        w.writerows(paired_rows)

    with open(P5_DIR / "phase5_per_rate.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_rate_rows[0].keys()))
        w.writeheader()
        w.writerows(per_rate_rows)

    print("\n================ PHASE 5B PAIRED SUMMARY (SEEDS 1111, 1112) ================", flush=True)
    for ds_name in ["mosi", "sims"]:
        print(f"\n--- {ds_name.upper()} ---", flush=True)
        for m in MODELS_ALL:
            r = summary_by_ds[ds_name][m]
            print(f"  {m:18s} | s1111={r['mae_s1111']:.4f} s1112={r['mae_s1112']:.4f} | MAE={r['mae_mean']:.4f} ({r['rel_vs_F02_pct']:+.2f}% F02, {r['rel_vs_C111_pct']:+.2f}% C111) | High={r['high_mae']:.4f} | Corr={r['corr']:.4f} | A2={r['acc2']:.2f} A5={r['acc5']:.2f} FG={r['fg_acc']:.2f} | Tol={r['tol_ok_vs_F02']}", flush=True)

    print("\n--- CROSS-DATASET OVERALL SCORE VS F02 & C111 ---", flush=True)
    cross_scores = {}
    for m in MODELS_ALL:
        rf = 0.5 * (summary_by_ds["mosi"][m]["rel_vs_F02_pct"] + summary_by_ds["sims"][m]["rel_vs_F02_pct"])
        rc = 0.5 * (summary_by_ds["mosi"][m]["rel_vs_C111_pct"] + summary_by_ds["sims"][m]["rel_vs_C111_pct"])
        both_tol = summary_by_ds["mosi"][m]["tol_ok_vs_F02"] and summary_by_ds["sims"][m]["tol_ok_vs_F02"]
        cross_scores[m] = {"vs_F02_pct": round(rf, 3), "vs_C111_pct": round(rc, 3), "both_tol_ok": both_tol}
        print(f"  {m:18s} | Overall vs F02 = {rf:+.2f}% | Overall vs C111 = {rc:+.2f}% | BothTolOK = {both_tol}", flush=True)

    cand_pool = sorted(["G01", "G02", "G03", "G04", "G05"], key=lambda x: cross_scores[x]["vs_F02_pct"])
    audit_targets = []
    for c in cand_pool:
        if c not in audit_targets:
            audit_targets.append(c)
        if len(audit_targets) >= 2:
            break
    if "G02" not in audit_targets:
        audit_targets.append("G02")
    print(f"\n[Section 8.2] Selected minimal candidates for Recovery Effectiveness Audit: {audit_targets}", flush=True)

    stress_rows, noise_rows, complexity_rows = [], [], []
    recovery_audits = {}

    for ds_name in ["mosi", "sims"]:
        cache = RawSplitCache(ds_name)
        cache.splits.pop("test", None)
        assert "test" not in cache.splits
        valid_split = cache.splits["valid"]
        _, a_std = compute_robust_train_stats(cache.splits["train"]["audio"], cache.splits["train"]["audio_lengths"])
        _, v_std = compute_robust_train_stats(cache.splits["train"]["vision"], cache.splits["train"]["vision_lengths"])
        a_std_t = torch.from_numpy(a_std).float().to(device)
        v_std_t = torch.from_numpy(v_std).float().to(device)

        print(f"\n--- Section 9.3 Complexity & Latency Benchmark: {ds_name.upper()} ---", flush=True)
        for m in MODELS_ALL:
            crow = benchmark_complexity(m, ds_name, valid_split, device)
            complexity_rows.append(crow)
            print(f"  {m:18s} | NB={crow['non_bert_params']/1e6:.3f}M TrAct={crow['train_active_nb_params']/1e6:.3f}M InfAct={crow['infer_active_nb_params']/1e6:.3f}M | TF={crow['total_tf_layers']} Aux={crow['num_aux_losses']} | Train={crow['train_seconds_mean']:.0f}s Lat={crow['infer_latency_ms_b64']:.2f}ms InfGPU={crow['peak_infer_gpu_mb']:.0f}MB", flush=True)

        print(f"\n--- Stress (6 complete-drop) & Scale-Aware Noise on F02, G01..G05: {ds_name.upper()} ---", flush=True)
        for m in MODELS_P5B:
            stress_acc = {cname: [] for cname, _ in STRESS_CASES}
            noise_acc = {(nm, sig): [] for nm in NOISE_MODES for sig in NOISE_SIGMAS}

            for s in SEEDS:
                model, cfg, _ = load_model(m, ds_name, s, device)
                st_res, no_res = eval_stress_and_noise(model, valid_split, ds_name, a_std_t, v_std_t, device)
                for cname, _ in STRESS_CASES:
                    stress_acc[cname].append(st_res[cname][0])
                for k_no, v_no in no_res.items():
                    noise_acc[k_no].append(v_no)

                if m in audit_targets:
                    key = f"{m}_{ds_name}"
                    if key not in recovery_audits:
                        recovery_audits[key] = {}
                    recovery_audits[key][f"s{s}"] = run_recovery_effectiveness_audit(
                        model, valid_split, a_std_t, v_std_t, device
                    )

                del model
                torch.cuda.empty_cache()

            srow = {"dataset": ds_name, "model": m}
            vals = []
            for cname, _ in STRESS_CASES:
                v = float(np.mean(stress_acc[cname]))
                srow[cname] = round(v, 5)
                vals.append(v)
            srow["avg_stress"] = round(float(np.mean(vals)), 5)
            stress_rows.append(srow)
            print(f"  [Stress] {m:4s} | only_L={srow['only_L']:.4f} only_A={srow['only_A']:.4f} only_V={srow['only_V']:.4f} drop_L={srow['drop_L']:.4f} drop_A={srow['drop_A']:.4f} drop_V={srow['drop_V']:.4f} | AVG={srow['avg_stress']:.4f}", flush=True)

            for nm in NOISE_MODES:
                base = float(np.mean(noise_acc[(nm, 0.0)]))
                for sig in NOISE_SIGMAS:
                    cur = float(np.mean(noise_acc[(nm, sig)]))
                    deg = cur - base
                    deg_pct = (deg / base * 100.0) if base > 0 else 0.0
                    noise_rows.append({
                        "dataset": ds_name, "model": m, "noise_mode": nm, "sigma": sig,
                        "mae": round(cur, 5), "deg": round(deg, 5), "deg_pct": round(deg_pct, 3),
                    })

    recovery_summary = {}
    for key, sdict in recovery_audits.items():
        recovery_summary[key] = {"per_seed": sdict, "mean": {}}
        for setting in ["r0.5", "target_dropped"]:
            recovery_summary[key]["mean"][setting] = {}
            for mod in ["L", "A", "V"]:
                recovery_summary[key]["mean"][setting][mod] = {}
                for cond in ["Normal", "Other-Drop", "Other-Shuffle", "Other-Perturb-PreserveMask"]:
                    metrics_k = list(sdict["s1111"][setting][mod][cond].keys())
                    recovery_summary[key]["mean"][setting][mod][cond] = {
                        mk: round(float(np.mean([sdict[f"s{s}"][setting][mod][cond][mk] for s in SEEDS])), 5)
                        for mk in metrics_k
                    }

    with open(P5_DIR / "phase5_complexity_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(complexity_rows[0].keys()))
        w.writeheader()
        w.writerows(complexity_rows)

    with open(P5_DIR / "phase5b_stress_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(stress_rows[0].keys()))
        w.writeheader()
        w.writerows(stress_rows)

    with open(P5_DIR / "phase5b_noise_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(noise_rows[0].keys()))
        w.writeheader()
        w.writerows(noise_rows)

    (DIAG_DIR / "phase5_best_recovery_audit.json").write_text(
        json.dumps(recovery_summary, indent=2), encoding="utf-8"
    )

    forbidden_substrings = ["test_mae", "test_corr", "protocol_a", "protocol_b", "protocol_c", "test_metrics", "test_eval"]
    violations = []
    for jp in P5_DIR.rglob("*.json"):
        txt = jp.read_text(encoding="utf-8").lower()
        for bad in forbidden_substrings:
            if bad in txt:
                violations.append((str(jp), bad))
    assert len(violations) == 0, f"ZERO-TEST-KEY AUDIT FAILED: {violations}"

    master = {
        "phase": "phase5",
        "val_only_verified": True,
        "zero_test_key_violations": 0,
        "seeds": SEEDS,
        "eval_mask_seeds": MASK_SEEDS,
        "adaptive_rule_parent": json.loads((ROOT / "configs/convergence/phase5/G04.json").read_text(encoding="utf-8")).get("parent_config"),
        "cross_dataset_scores": cross_scores,
        "paired_summary_by_dataset": summary_by_ds,
        "stress_summary": stress_rows,
        "complexity_summary": complexity_rows,
        "recovery_audit_targets": audit_targets,
    }
    (P5_DIR / "phase5_summary.json").write_text(json.dumps(master, indent=2), encoding="utf-8")
    print(f"\n[SUMMARIZE PHASE 5] ALL DONE in {time.time() - t_start:.1f}s | Zero-Test-Key Violations = 0", flush=True)


if __name__ == "__main__":
    main()
