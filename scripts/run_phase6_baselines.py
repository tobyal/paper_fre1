#!/usr/bin/env python3
"""
Phase 6 External Baselines (P0.2) & CH-SIMS Preprocessing Control (P0.3) Runner.
Tasks:
  - mmt_sims_norm:   Baseline-MMT + Train-Split RobustNorm on CH-SIMS (seeds 1111-1113, 50 ep)
  - recap_sims_norm: Official RECAP-MSA + Train-Split RobustNorm on CH-SIMS (seeds 1111-1113, s1=100/s2=100)
  - recap_mosei:     Official RECAP-MSA on MOSEI (seeds 1111-1113, s1=15/s2=15)
  - lnln_mosei:      Official LNLN on MOSEI (seeds 1112-1113 -> completes 3 seeds with s1111, 20 ep)
  - almt:            Official ALMT (EMNLP 2023) on MOSI/SIMS (45 ep) & MOSEI (15 ep), seeds 1111-1113

All evaluated strictly under the locked leak-free `eval_harness.py` (checkpoint selected ONLY on valid).
"""
import argparse
import copy
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

torch.set_num_threads(4)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

ROOT = Path("/mnt/sda/ubuntu/lkx/papers/paper_fre1")
PY = "/mnt/sda/ubuntu/anaconda3/envs/lkx_torch2.1/bin/python"
OUT_DIR = ROOT / "results/convergence/phase6/baselines"
LOG_DIR = ROOT / "results/convergence/phase6/logs"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "exp_code"))

from scripts.eval_harness import (
    DATASET_META,
    RawSplitCache,
    DynamicTrainDataset,
    build_val_loaders,
    evaluate_val_avg,
    evaluate_all_protocols,
    setup_seed,
)
from phase6_restart import Recovery, long_attention
from exp_code.train_care import compute_robust_train_stats, FastTrainDataset, build_optimizer



def to_fp32_tree(obj):
    if isinstance(obj, torch.Tensor):
        return obj.float() if obj.is_floating_point() else obj
    if isinstance(obj, dict):
        return {k: to_fp32_tree(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_fp32_tree(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(to_fp32_tree(v) for v in obj)
    return obj


def apply_robust_norm_to_cache(cache: RawSplitCache):
    """Apply train-split robust standardization + clamp(-10, 10) while preserving exact zero-padded positions."""
    a_mean, a_std = compute_robust_train_stats(cache.splits["train"]["audio"], cache.splits["train"]["audio_lengths"])
    v_mean, v_std = compute_robust_train_stats(cache.splits["train"]["vision"], cache.splits["train"]["vision_lengths"])
    for sp in list(cache.splits.keys()):
        for key, mean, std, lkey in [
            ("audio", a_mean, a_std, "audio_lengths"),
            ("vision", v_mean, v_std, "vision_lengths"),
        ]:
            arr = cache.splits[sp][key].astype(np.float32, copy=True)
            lens = cache.splits[sp][lkey]
            # Preserve exact padding / zero-mask positions so missingness detection stays identical
            obs = (np.abs(arr).sum(axis=-1, keepdims=True) > 1e-7)
            normed = np.clip((arr - mean[None, None, :]) / std[None, None, :], -10.0, 10.0)
            arr = np.where(obs, normed, 0.0).astype(np.float32)
            for i, L in enumerate(lens):
                if int(L) < arr.shape[1]:
                    arr[i, int(L):, :] = 0.0
            cache.splits[sp][key] = arr
    return a_mean, a_std, v_mean, v_std


def run_mmt_sims_norm(seed: int, epochs: int, out_json: Path, device: torch.device, norm=True):
    """Matched pair in the Phase 6 driver. Historical CAREStar used a different scheduler and dataset class."""
    from exp_code.care_star import CAREStar, CAREStarLoss, PRESETS
    t0 = time.time()
    setup_seed(seed)
    cache = RawSplitCache("sims")
    meta = DATASET_META["sims"]
    cfg = copy.deepcopy(PRESETS["baseline_mmt"])
    cfg["bert_pretrained"] = meta["bert_pretrained"]
    cfg["input_length"] = list(meta["input_length"])
    cfg["input_dims"] = list(meta["input_dims"])
    cfg["use_input_norm"] = norm
    tag = "MMT+Norm" if norm else "MMT+RawMatched"

    a_mean, a_std = compute_robust_train_stats(cache.splits["train"]["audio"], cache.splits["train"]["audio_lengths"])
    v_mean, v_std = compute_robust_train_stats(cache.splits["train"]["vision"], cache.splits["train"]["vision_lengths"])
    train_label_std = float(np.std(cache.splits["train"]["labels"]))

    train_ds = FastTrainDataset(cache.splits["train"], base_seed=seed, whole_drop_prob=0.0)
    val_loaders = build_val_loaders(cache, batch_size=64, mask_seed=seed)

    model = CAREStar(cfg).to(device)
    model.set_input_stats(a_mean, a_std, v_mean, v_std)
    loss_fn = CAREStarLoss(cfg, label_std=train_label_std)
    opt = build_optimizer(model, lr_bert=2e-5, lr_head=3e-4, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)

    def make_pred(m):
        def _fn(batch):
            l = batch["text_m"].to(device)
            a = batch["audio_m"].to(device)
            v = batch["vision_m"].to(device)
            am = batch["audio_valid_mask"].to(device)
            vm = batch["vision_valid_mask"].to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = m((v, a, l), complete_input=None, a_valid_mask=am, v_valid_mask=vm)
            return out["sentiment_preds"].float()
        return _fn

    best_val_mae, best_val_ep, best_val_metrics, best_state = float("inf"), -1, None, None
    for ep in range(1, epochs + 1):
        train_ds.resample(ep)
        loader = DataLoader(train_ds, batch_size=64, shuffle=True, num_workers=0)
        model.train()
        tot_loss, nb = 0.0, 0
        for b in loader:
            l = b["text_m"].to(device)
            a = b["audio_m"].to(device)
            v = b["vision_m"].to(device)
            am = b["audio_valid_mask"].to(device)
            vm = b["vision_valid_mask"].to(device)
            y = b["labels"]["M"].to(device)
            opt.zero_grad()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model((v, a, l), complete_input=None, a_valid_mask=am, v_valid_mask=vm)
                loss_out = loss_fn(out, y)
                loss = loss_out[0] if isinstance(loss_out, tuple) else loss_out
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot_loss += float(loss.item())
            nb += 1
        sched.step()
        model.eval()
        val_avg, _ = evaluate_val_avg(make_pred(model), val_loaders, "sims")
        if val_avg["MAE"] < best_val_mae:
            best_val_mae, best_val_ep, best_val_metrics = val_avg["MAE"], ep, val_avg
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep % 10 == 0 or ep == 1 or ep == epochs:
            print(f"[{tag} sims s{seed}] ep={ep}/{epochs} val_MAE={val_avg['MAE']:.4f} best={best_val_mae:.4f}@ep{best_val_ep}", flush=True)

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    test_res = evaluate_all_protocols(make_pred(model), cache, "sims", mask_seed=seed, batch_size=64)
    payload = {
        "method": "Baseline-MMT+RobustNorm" if norm else "Baseline-MMT-RawMatched",
        "dataset": "sims",
        "seed": seed,
        "epochs": epochs,
        "use_input_norm": norm,
        "best_val_epoch": best_val_ep,
        "best_val_metrics": best_val_metrics,
        "total_seconds": round(time.time() - t0, 1),
        "test": test_res,
        "status": "completed",
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"=== DONE {tag} sims s{seed} ({payload['total_seconds']}s) | ProtoA={test_res['proto_A_avg']} ===", flush=True)


def run_recap_custom(dataset_name: str, seed: int, epochs_s1: int, epochs_s2: int,
                     use_robust_norm: bool, out_json: Path, device: torch.device):
    """Official RECAP-MSA runner with optional train-split RobustNorm (for P0.3 CH-SIMS control) & MOSEI support."""
    from scripts.run_baselines import load_upstream_recap
    t0 = time.time()
    cfg, build_model, LossS1, LossS2, get_scheduler = load_upstream_recap(dataset_name)
    cfg["base"]["batch_size"] = 32
    cfg["base"]["n_epochs_stage1"] = epochs_s1
    cfg["base"]["n_epochs"] = epochs_s1
    setup_seed(seed)
    cache = RawSplitCache(dataset_name)
    if use_robust_norm:
        apply_robust_norm_to_cache(cache)

    train_ds = DynamicTrainDataset(cache.splits["train"], base_seed=seed)
    val_loaders = build_val_loaders(cache, batch_size=cfg["base"]["batch_size"], mask_seed=seed)

    # Stage 1: Completion
    model = build_model(cfg).to(device)
    if cfg["dataset"]["datasetName"] == "mosei":
        long_attention(model)
    loss_fn_s1 = LossS1(cfg)
    opt_s1 = torch.optim.AdamW(model.parameters(), lr=cfg["base"]["lr"], weight_decay=cfg["base"]["weight_decay"])
    sched_s1 = get_scheduler(opt_s1, cfg)
    best_s1_loss, best_gen_state = float("inf"), None
    tag = f"RECAP{'+Norm' if use_robust_norm else ''} {dataset_name} s{seed}"
    r1 = Recovery(out_json, "completion", epochs_s1, model, opt_s1, sched_s1)
    start_ep, best_s1_loss, best_gen_state = r1.load(best_s1_loss, best_gen_state)
    for ep in range(start_ep, epochs_s1 + 1):
        train_ds.resample(ep)
        loader = DataLoader(train_ds, batch_size=cfg["base"]["batch_size"], shuffle=True, num_workers=0)
        model.train()
        tot_loss, nb = 0.0, 0
        for data in loader:
            comp = (data["vision"].to(device), data["audio"].to(device), data["text"].to(device))
            inc = (data["vision_m"].to(device), data["audio_m"].to(device), data["text_m"].to(device))
            y = data["labels"]["M"].to(device)
            out = model(comp, inc, y, mode="completion")
            l = loss_fn_s1(out, {"sentiment_labels": y})
            opt_s1.zero_grad()
            l["loss"].backward()
            opt_s1.step()
            tot_loss += float(l["loss"].item())
            nb += 1
        sched_s1.step()
        avg_l = tot_loss / max(1, nb)
        if avg_l < best_s1_loss:
            best_s1_loss = avg_l
            best_gen_state = copy.deepcopy(model.generator.state_dict())
        r1.save(ep, best_s1_loss, best_gen_state)
        if ep % max(1, epochs_s1 // 5) == 0 or ep == 1 or ep == epochs_s1:
            print(f"[{tag} S1] ep={ep}/{epochs_s1} loss={avg_l:.4f} elapsed={time.time()-t0:.1f}s", flush=True)

    s1_time = time.time() - t0
    del model, opt_s1, sched_s1, r1
    torch.cuda.empty_cache()

    # Stage 2: Fusion & Prediction
    cfg["base"]["n_epochs_stage2"] = epochs_s2
    cfg["base"]["n_epochs"] = epochs_s2
    setup_seed(seed)
    model = build_model(cfg).to(device)
    if cfg["dataset"]["datasetName"] == "mosei":
        long_attention(model)
    model.generator.load_state_dict(best_gen_state)
    for p in model.generator.parameters():
        p.requires_grad = False
    loss_fn_s2 = LossS2(cfg)
    opt_s2 = torch.optim.AdamW(model.parameters(), lr=cfg["base"]["lr"], weight_decay=cfg["base"]["weight_decay"])
    sched_s2 = get_scheduler(opt_s2, cfg)

    def predict_fn(batch):
        inc = (batch["vision_m"].to(device), batch["audio_m"].to(device), batch["text_m"].to(device))
        dummy_y = torch.zeros_like(batch["labels"]["M"]).to(device)
        out = model((None, None, None), inc, dummy_y, mode="fusion_prediction")
        return out["sentiment_preds"]

    best_val_mae, best_val_ep, best_val_metrics, best_state = float("inf"), -1, None, None
    resume = Recovery(out_json, "predict", epochs_s2, model, opt_s2, sched_s2)
    start_ep, best_val_mae, best_val_ep, best_val_metrics, best_state = resume.load(best_val_mae, best_val_ep, best_val_metrics, best_state)
    for ep in range(start_ep, epochs_s2 + 1):
        train_ds.resample(1000 + ep)
        loader = DataLoader(train_ds, batch_size=cfg["base"]["batch_size"], shuffle=True, num_workers=0)
        model.train()
        tot_loss, nb = 0.0, 0
        for data in loader:
            comp = (data["vision"].to(device), data["audio"].to(device), data["text"].to(device))
            inc = (data["vision_m"].to(device), data["audio_m"].to(device), data["text_m"].to(device))
            y = data["labels"]["M"].to(device)
            out = model(comp, inc, y, mode="fusion_prediction")
            l = loss_fn_s2(out, {"sentiment_labels": y})
            opt_s2.zero_grad()
            l["loss"].backward()
            opt_s2.step()
            tot_loss += float(l["loss"].item())
            nb += 1
        sched_s2.step()
        model.eval()
        val_avg, _ = evaluate_val_avg(predict_fn, val_loaders, dataset_name)
        if val_avg["MAE"] < best_val_mae:
            best_val_mae, best_val_ep, best_val_metrics = val_avg["MAE"], ep, val_avg
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        resume.save(ep, best_val_mae, best_val_ep, best_val_metrics, best_state)
        if ep % max(1, epochs_s2 // 5) == 0 or ep == 1 or ep == epochs_s2:
            print(f"[{tag} S2] ep={ep}/{epochs_s2} val_MAE={val_avg['MAE']:.4f} best={best_val_mae:.4f}@ep{best_val_ep} elapsed={time.time()-t0:.1f}s", flush=True)

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    test_res = evaluate_all_protocols(predict_fn, cache, dataset_name, mask_seed=seed, batch_size=cfg["base"]["batch_size"])
    payload = {
        "method": "RECAP+RobustNorm" if use_robust_norm else "RECAP_official",
        "dataset": dataset_name,
        "seed": seed,
        "use_robust_norm": use_robust_norm,
        "epochs_s1": epochs_s1,
        "epochs_s2": epochs_s2,
        "best_val_epoch": best_val_ep,
        "best_val_metrics": best_val_metrics,
        "s1_seconds": round(s1_time, 1),
        "total_seconds": round(time.time() - t0, 1),
        "test": test_res,
        "status": "completed",
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    temp = out_json.with_suffix(".partial")
    temp.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(out_json)
    print(f"=== DONE {tag} ({payload['total_seconds']}s) | ProtoA={test_res['proto_A_avg']} ===", flush=True)


def run_lnln_mosei(seed: int, epochs: int, out_json: Path, device: torch.device):
    from scripts.run_baselines import load_upstream_lnln
    t0 = time.time()
    cfg, build_model, LossFn, get_scheduler = load_upstream_lnln("mosei")
    cfg["base"]["batch_size"] = 32
    cfg["base"]["n_epochs"] = epochs
    setup_seed(seed)
    cache = RawSplitCache("mosei")
    train_ds = DynamicTrainDataset(cache.splits["train"], base_seed=seed)
    val_loaders = build_val_loaders(cache, batch_size=cfg["base"]["batch_size"], mask_seed=seed)
    model = build_model(cfg).to(device)
    loss_fn = LossFn(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["base"]["lr"], weight_decay=cfg["base"]["weight_decay"])
    sched = get_scheduler(opt, cfg)

    def predict_fn(batch):
        inc = (batch["vision_m"].to(device), batch["audio_m"].to(device), batch["text_m"].to(device))
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model((None, None, None), inc)
        return out["sentiment_preds"].float()

    best_val_mae, best_val_ep, best_val_metrics, best_state = float("inf"), -1, None, None
    resume = Recovery(out_json, "predict", epochs, model, opt, sched)
    start_ep, best_val_mae, best_val_ep, best_val_metrics, best_state = resume.load(best_val_mae, best_val_ep, best_val_metrics, best_state)
    for ep in range(start_ep, epochs + 1):
        train_ds.resample(ep)
        loader = DataLoader(train_ds, batch_size=cfg["base"]["batch_size"], shuffle=True, num_workers=0)
        model.train()
        tot_loss, nb = 0.0, 0
        for data in loader:
            comp = (data["vision"].to(device), data["audio"].to(device), data["text"].to(device))
            inc = (data["vision_m"].to(device), data["audio_m"].to(device), data["text_m"].to(device))
            label = {
                "sentiment_labels": data["labels"]["M"].to(device),
                "completeness_labels": 1.0 - data["labels"]["missing_rate_l"].to(device),
                "effectiveness_labels": torch.cat([
                    torch.ones(data["vision"].size(0) * 8, dtype=torch.long),
                    torch.zeros(data["vision"].size(0) * 8, dtype=torch.long),
                ]).to(device),
            }
            opt.zero_grad()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(comp, inc)
            l = loss_fn(to_fp32_tree(out), label)
            l["loss"].backward()
            opt.step()
            tot_loss += float(l["loss"].item())
            nb += 1
        sched.step()
        model.eval()
        val_avg, _ = evaluate_val_avg(predict_fn, val_loaders, "mosei")
        if val_avg["MAE"] < best_val_mae:
            best_val_mae, best_val_ep, best_val_metrics = val_avg["MAE"], ep, val_avg
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        resume.save(ep, best_val_mae, best_val_ep, best_val_metrics, best_state)
        if ep % 5 == 0 or ep == 1 or ep == epochs:
            print(f"[LNLN mosei s{seed}] ep={ep}/{epochs} val_MAE={val_avg['MAE']:.4f} best={best_val_mae:.4f}@ep{best_val_ep} elapsed={time.time()-t0:.1f}s", flush=True)

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    test_res = evaluate_all_protocols(predict_fn, cache, "mosei", mask_seed=seed, batch_size=cfg["base"]["batch_size"])
    payload = {
        "method": "LNLN_official",
        "dataset": "mosei",
        "seed": seed,
        "epochs": epochs,
        "best_val_epoch": best_val_ep,
        "best_val_metrics": best_val_metrics,
        "total_seconds": round(time.time() - t0, 1),
        "test": test_res,
        "status": "completed",
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    temp = out_json.with_suffix(".partial")
    temp.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(out_json)
    print(f"=== DONE LNLN mosei s{seed} ({payload['total_seconds']}s) | ProtoA={test_res['proto_A_avg']} ===", flush=True)


def dict_to_ns(d):
    if isinstance(d, dict):
        return SimpleNamespace(**{k: dict_to_ns(v) for k, v in d.items()})
    return d


def run_almt(dataset_name: str, seed: int, epochs: int, out_json: Path, device: torch.device):
    """Official Haoyu-ha/ALMT (EMNLP 2023) under locked eval_harness.py missing-modality protocol."""
    almt_repo = ROOT / "baseline/ALMT"
    if not almt_repo.exists():
        raise FileNotFoundError(f"Missing {almt_repo}; copy from /tmp/ext_check/ALMT first.")
    sys.path.insert(0, str(almt_repo))
    from models.almt import build_model as build_almt
    from core.scheduler import get_scheduler as get_almt_sched

    t0 = time.time()
    cfg = yaml.load(open(almt_repo / f"configs/{dataset_name}.yaml"), Loader=yaml.FullLoader)
    if dataset_name == "mosei":
        cfg["base"]["batch_size"] = 32
    cfg["base"]["n_epochs"] = epochs
    cfg["model"]["bert_pretrained"] = DATASET_META[dataset_name]["bert_pretrained"]
    cfg_ns = dict_to_ns(cfg)

    setup_seed(seed)
    cache = RawSplitCache(dataset_name)
    train_ds = DynamicTrainDataset(cache.splits["train"], base_seed=seed)
    val_loaders = build_val_loaders(cache, batch_size=cfg["base"]["batch_size"], mask_seed=seed)

    model = build_almt(cfg_ns).to(device)
    loss_fn = nn.MSELoss()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["base"]["lr"], weight_decay=cfg["base"]["weight_decay"])
    sched = get_almt_sched(opt, cfg_ns)

    def predict_fn(batch):
        v = batch["vision_m"].to(device)
        a = batch["audio_m"].to(device)
        l = batch["text_m"].to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(v, a, l)
        return out.float()

    best_val_mae, best_val_ep, best_val_metrics, best_state = float("inf"), -1, None, None
    resume = Recovery(out_json, "predict", epochs, model, opt, sched)
    start_ep, best_val_mae, best_val_ep, best_val_metrics, best_state = resume.load(best_val_mae, best_val_ep, best_val_metrics, best_state)
    for ep in range(start_ep, epochs + 1):
        train_ds.resample(ep)
        loader = DataLoader(train_ds, batch_size=cfg["base"]["batch_size"], shuffle=True, num_workers=0)
        model.train()
        tot_loss, nb = 0.0, 0
        for b in loader:
            v = b["vision_m"].to(device)
            a = b["audio_m"].to(device)
            l = b["text_m"].to(device)
            y = b["labels"]["M"].to(device).view(-1, 1).float()
            opt.zero_grad()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = model(v, a, l)
                loss = loss_fn(pred.float(), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot_loss += float(loss.item())
            nb += 1
        sched.step()
        model.eval()
        val_avg, _ = evaluate_val_avg(predict_fn, val_loaders, dataset_name)
        if val_avg["MAE"] < best_val_mae:
            best_val_mae, best_val_ep, best_val_metrics = val_avg["MAE"], ep, val_avg
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        resume.save(ep, best_val_mae, best_val_ep, best_val_metrics, best_state)
        if ep % max(1, epochs // 5) == 0 or ep == 1 or ep == epochs:
            print(f"[ALMT {dataset_name} s{seed}] ep={ep}/{epochs} val_MAE={val_avg['MAE']:.4f} best={best_val_mae:.4f}@ep{best_val_ep}", flush=True)

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    test_res = evaluate_all_protocols(predict_fn, cache, dataset_name, mask_seed=seed, batch_size=cfg["base"]["batch_size"])
    payload = {
        "method": "ALMT_official",
        "dataset": dataset_name,
        "seed": seed,
        "epochs": epochs,
        "best_val_epoch": best_val_ep,
        "best_val_metrics": best_val_metrics,
        "total_seconds": round(time.time() - t0, 1),
        "test": test_res,
        "status": "completed",
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    temp = out_json.with_suffix(".partial")
    temp.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(out_json)
    print(f"=== DONE ALMT {dataset_name} s{seed} ({payload['total_seconds']}s) | ProtoA={test_res['proto_A_avg']} ===", flush=True)


def run_scheduler(wave: str, gpus_str: str, max_per_gpu: int):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    gpus = [g.strip() for g in gpus_str.split(",") if g.strip()]

    jobs = []
    if wave in ("sims_norm_and_almt", "all"):
        for s in [1111, 1112, 1113]:
            jobs.append(("mmt_sims_norm", "sims", s, OUT_DIR / f"mmt_sims_norm_s{s}.json"))
        for s in [1111, 1112, 1113]:
            jobs.append(("recap_sims_norm", "sims", s, OUT_DIR / f"recap_sims_norm_s{s}.json"))
        for ds in ["mosi", "sims"]:
            for s in [1111, 1112, 1113]:
                jobs.append(("almt", ds, s, OUT_DIR / f"almt_{ds}_s{s}.json"))
    if wave in ("mosei_baselines", "all"):
        for s in [1111, 1112, 1113]:
            jobs.append(("almt", "mosei", s, OUT_DIR / f"almt_mosei_s{s}.json"))
        for s in [1112, 1113]:
            jobs.append(("lnln_mosei", "mosei", s, OUT_DIR / f"lnln_mosei_s{s}.json"))
        for s in [1111, 1112, 1113]:
            jobs.append(("recap_mosei", "mosei", s, OUT_DIR / f"recap_mosei_s{s}.json"))

    queue = []
    skipped = 0
    for j in jobs:
        if j[3].exists():
            try:
                d = json.loads(j[3].read_text())
                if "test" in d:
                    skipped += 1
                    continue
            except Exception:
                pass
        queue.append(j)

    print(f"[P6-BASE-SCHED:{wave}] Queued={len(queue)}, Skipped={skipped}, GPUs={gpus}", flush=True)
    active = []
    gpu_load = {g: 0 for g in gpus}
    done_cnt, failures = 0, []

    while queue or active:
        while queue:
            # Query live free VRAM so we never launch onto a GPU filled by other users
            free_mb = {}
            try:
                out_smi = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
                    text=True,
                )
                for ln in out_smi.strip().splitlines():
                    idx_s, mb_s = [x.strip() for x in ln.split(",")]
                    free_mb[idx_s] = int(mb_s)
            except Exception:
                free_mb = {gx: 99999 for gx in gpus}
            avail = [g for g in gpus if gpu_load[g] < max_per_gpu and free_mb.get(g, 0) >= 5200]
            if not avail:
                break
            g = sorted(avail, key=lambda x: (gpu_load[x], -free_mb.get(x, 0)))[0]
            task, ds, seed, out_json = queue.pop(0)
            log_path = LOG_DIR / f"base_{task}_{ds}_s{seed}.log"
            cmd = [
                PY, "-u", str(ROOT / "scripts/run_phase6_baselines.py"),
                "--task", task, "--dataset", ds, "--seed", str(seed), "--out", str(out_json),
            ]
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = g
            env["OMP_NUM_THREADS"] = "4"
            env["MKL_NUM_THREADS"] = "4"
            env["OPENBLAS_NUM_THREADS"] = "4"
            env["HF_HOME"] = str(ROOT / "data/hf_cache")
            env["HF_HUB_OFFLINE"] = "1"
            env["TRANSFORMERS_OFFLINE"] = "1"
            env["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"
            lf = open(log_path, "w")
            proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=str(ROOT))
            gpu_load[g] += 1
            active.append((proc, g, (task, ds, seed), time.time(), lf, log_path, out_json))
            print(f"[START GPU {g}] {task}_{ds}_s{seed} | running={len(active)} pending={len(queue)}", flush=True)
            time.sleep(2.0)

        time.sleep(5.0)
        still = []
        for item in active:
            proc, g, job, t0, lf, log_path, out_json = item
            rc = proc.poll()
            if rc is None:
                still.append(item)
                continue
            lf.close()
            gpu_load[g] -= 1
            task, ds, seed = job
            dt = time.time() - t0
            tail = ""
            try:
                lines = [ln.strip() for ln in log_path.read_text(errors="ignore").splitlines() if ln.strip()]
                tail = lines[-1] if lines else ""
            except Exception:
                pass
            if rc == 0 and out_json.exists():
                done_cnt += 1
                print(f"[OK {done_cnt} GPU {g} {dt:.0f}s] {tail}", flush=True)
            else:
                failures.append((task, ds, seed, rc))
                print(f"[FAIL GPU {g} rc={rc} {dt:.0f}s] {task}_{ds}_s{seed} | {tail}", flush=True)
        active = still

    if failures:
        print(f"[P6-BASE-SCHED:{wave}] FAILURES: {failures}", flush=True)
        sys.exit(1)
    print(f"[P6-BASE-SCHED:{wave}] ALL {done_cnt} RUNS COMPLETED!", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--schedule", type=str, default=None, choices=["mosei_baselines", "sims_norm_and_almt", "all"])
    ap.add_argument("--gpus", type=str, default="0,1,2,3")
    ap.add_argument("--max_per_gpu", type=int, default=1)
    ap.add_argument("--task", type=str, default=None)
    ap.add_argument("--dataset", type=str, default="sims")
    ap.add_argument("--seed", type=int, default=1111)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    if args.schedule:
        run_scheduler(args.schedule, args.gpus, args.max_per_gpu)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_p = Path(args.out)
    if out_p.exists():
        raise FileExistsError(out_p)
    if args.task == "mmt_sims_norm":
        run_mmt_sims_norm(args.seed, 50, out_p, device)
    elif args.task == "mmt_sims_raw_matched":
        run_mmt_sims_norm(args.seed, 50, out_p, device, norm=False)
    elif args.task == "recap_sims_norm":
        run_recap_custom("sims", args.seed, 100, 100, True, out_p, device)
    elif args.task == "recap_mosei":
        run_recap_custom("mosei", args.seed, 15, 15, False, out_p, device)
    elif args.task == "lnln_mosei":
        run_lnln_mosei(args.seed, 20, out_p, device)
    elif args.task == "almt":
        ep = 15 if args.dataset == "mosei" else 45
        run_almt(args.dataset, args.seed, ep, out_p, device)
    else:
        raise ValueError(f"Unknown task: {args.task}")


if __name__ == "__main__":
    main()
