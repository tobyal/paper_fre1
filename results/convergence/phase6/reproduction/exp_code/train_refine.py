"""
Phase 4B Controlled Refinement Trainer (Strictly Validation-Only).
Reuses `train_converge.py`'s exact data pipeline, RNG isolation, EMA, checkpoint selection,
and 10-rate x 2-mask-seed architecture validation protocol, swapping only CAREMSA_Converge -> CAREMSA_Refine.
NEVER loads or evaluates the `test` split.
"""
import os
import sys
import copy
import json
import math
import time
import csv
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = "/mnt/sda/ubuntu/lkx/papers/paper_fre1"
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
if os.path.join(ROOT, "exp_code") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "exp_code"))

from scripts.eval_harness import RawSplitCache, DATASET_META, setup_seed, build_val_loaders, evaluate_val_avg
from exp_code.train_care import FastTrainDataset, ModelEMA, compute_robust_train_stats, build_optimizer
from exp_code.train_converge import (
    ARCH_VAL_RATES,
    DEFAULT_EVAL_MASK_SEEDS,
    DATASET_SHA1,
    get_git_commit,
    evaluate_arch_val,
    make_predict_fn,
)
from exp_code.care_refine import CAREMSA_Refine, CARELoss_Converge


def append_phase4_ledger(row: dict):
    ledger_path = os.path.join(ROOT, "results/convergence/phase4/ledger.csv")
    os.makedirs(os.path.dirname(ledger_path), exist_ok=True)
    fields = [
        "experiment_id", "config_name", "dataset", "training_seed",
        "best_val_epoch", "checkpoint_type",
        "ckpt_sel_MAE", "arch_val_MAE", "arch_val_Corr",
        "clean_MAE", "low_MAE", "medium_MAE", "high_MAE", "extreme_MAE",
        "active_non_bert_params", "peak_gpu_mb", "training_seconds", "status", "out_json",
    ]
    write_hdr = not os.path.exists(ledger_path)
    with open(ledger_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if write_hdr:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in fields})


def run_train_val(args):
    if not args.val_only:
        raise RuntimeError("Phase 4B Refinement strictly requires --val_only (test-set evaluation is forbidden).")
    if args.dataset not in ("mosi", "sims"):
        raise ValueError(f"Phase 4B only permits mosi or sims, got {args.dataset}")

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    with open(args.config) as f:
        cfg = json.load(f)
    meta = DATASET_META[args.dataset]
    cfg["bert_pretrained"] = meta["bert_pretrained"]
    cfg["input_length"] = list(meta["input_length"])
    cfg["input_dims"] = list(meta["input_dims"])
    if args.epochs > 0:
        cfg["epochs"] = int(args.epochs)

    config_name = cfg["config_name"]
    seed = int(args.seed)
    eval_mask_seeds = [int(x) for x in args.eval_mask_seeds.split(",")]
    exp_id = f"{config_name}_{args.dataset}_s{seed}"

    # Strictly purge test split
    cache = RawSplitCache(args.dataset)
    cache.splits.pop("test", None)
    assert "test" not in cache.splits, "Hard guard violation: test split must not exist!"

    a_mean, a_std = compute_robust_train_stats(cache.splits["train"]["audio"], cache.splits["train"]["audio_lengths"])
    v_mean, v_std = compute_robust_train_stats(cache.splits["train"]["vision"], cache.splits["train"]["vision_lengths"])
    train_label_std = float(np.std(cache.splits["train"]["labels"]))

    # Separated RNG stream #1: Model init (identical to train_converge.py)
    setup_seed(seed)
    model = CAREMSA_Refine(cfg).to(device)
    model.set_input_stats(a_mean, a_std, v_mean, v_std)
    param_info = model.count_parameters_detailed()

    loss_fn = CARELoss_Converge(cfg, label_std=train_label_std)
    optimizer = build_optimizer(
        model,
        lr_bert=float(cfg["lr_bert"]),
        lr_head=float(cfg["lr_head"]),
        weight_decay=float(cfg["weight_decay"]),
    )
    ema = ModelEMA(model, decay=float(cfg["ema_decay"])) if float(cfg["ema_decay"]) > 0.0 else None

    total_epochs = int(cfg["epochs"])
    batch_size = int(cfg["batch_size"])
    use_bf16 = bool(cfg.get("bf16", True))
    use_comp_pass = bool(cfg["use_priv_distill"])

    warmup_epochs = max(1, int(0.1 * total_epochs))
    def lr_lambda(ep):
        if ep < warmup_epochs:
            return float(ep + 1) / float(warmup_epochs)
        prog = float(ep - warmup_epochs) / max(1.0, float(total_epochs - warmup_epochs))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    train_ds = FastTrainDataset(
        cache.splits["train"], base_seed=seed,
        train_mode=cfg["train_mode"], whole_drop_prob=float(cfg["whole_drop_prob"])
    )
    val_loaders = build_val_loaders(cache, batch_size=batch_size, mask_seed=seed)

    best_val_mae = float("inf")
    best_val_ep = -1
    best_ckpt_type = None
    best_val_metrics = None
    best_state = None
    best_epoch_loss_diag = None
    last_epoch_loss_diag = None
    ema_start_ep = max(2, total_epochs // 8)

    for ep in range(1, total_epochs + 1):
        train_ds.resample(ep)
        dl_gen = torch.Generator()
        dl_gen.manual_seed(seed * 100003 + ep)
        loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=False, generator=dl_gen)

        model.train()
        diag_sums = {}
        n_batches = 0
        for data in loader:
            inc = (data["vision_m"].to(device), data["audio_m"].to(device), data["text_m"].to(device))
            comp = (data["vision"].to(device), data["audio"].to(device), data["text"].to(device)) if use_comp_pass else None
            am = data["audio_valid_mask"].to(device)
            vm = data["vision_valid_mask"].to(device)
            y = data["labels"]["M"].to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                out = model(inc, comp, a_valid_mask=am, v_valid_mask=vm)
                loss, diag = loss_fn(out, y)

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss detected at ep={ep}: {diag}")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if ema is not None:
                ema.update(model)

            for k, v in diag.items():
                if v == "inactive":
                    diag_sums[k] = "inactive"
                else:
                    diag_sums[k] = diag_sums.get(k, 0.0) + float(v)
            n_batches += 1

        scheduler.step()
        ep_diag = {k: (v if v == "inactive" else round(v / max(n_batches, 1), 5)) for k, v in diag_sums.items()}
        last_epoch_loss_diag = ep_diag

        model.eval()
        val_raw, _ = evaluate_val_avg(make_predict_fn(model, device, use_bf16), val_loaders, args.dataset)
        if val_raw["MAE"] < best_val_mae:
            best_val_mae = val_raw["MAE"]
            best_val_ep = ep
            best_ckpt_type = "raw"
            best_val_metrics = val_raw
            best_epoch_loss_diag = copy.deepcopy(ep_diag)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        val_ema_mae = None
        if ema is not None and ep >= ema_start_ep:
            raw_backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
            ema.copy_to(model)
            model.eval()
            val_ema, _ = evaluate_val_avg(make_predict_fn(model, device, use_bf16), val_loaders, args.dataset)
            val_ema_mae = val_ema["MAE"]
            if val_ema["MAE"] < best_val_mae:
                best_val_mae = val_ema["MAE"]
                best_val_ep = ep
                best_ckpt_type = "ema"
                best_val_metrics = val_ema
                best_epoch_loss_diag = copy.deepcopy(ep_diag)
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(raw_backup)

        if ep == 1 or ep % 5 == 0 or ep == total_epochs:
            ema_str = f"{val_ema_mae:.4f}" if val_ema_mae is not None else "n/a"
            print(f"[P4B:{config_name} {args.dataset} s{seed}] ep={ep:2d}/{total_epochs} tr={ep_diag['total_loss']:.4f} rawVal={val_raw['MAE']:.4f} emaVal={ema_str} best={best_val_mae:.4f}@ep{best_val_ep}({best_ckpt_type}) t={time.time()-t0:.1f}s", flush=True)

    # Save & reload best checkpoint cleanly
    ckpt_path = args.checkpoint_path
    if args.save_checkpoint:
        if not ckpt_path:
            ckpt_path = os.path.join(ROOT, f"results/convergence/phase4/checkpoints/{exp_id}.pt")
        os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
        torch.save({
            "experiment_id": exp_id,
            "git_commit": get_git_commit(),
            "dataset": args.dataset,
            "training_seed": seed,
            "best_val_epoch": best_val_ep,
            "checkpoint_type": best_ckpt_type,
            "full_config": cfg,
            "train_label_std": train_label_std,
            "model_state_dict": best_state,
        }, ckpt_path)
        reloaded = torch.load(ckpt_path, map_location="cpu")
        model.load_state_dict(reloaded["model_state_dict"], strict=True)
    else:
        ckpt_path = None
        model.load_state_dict(best_state, strict=True)

    model.eval()
    pred_fn = make_predict_fn(model, device, use_bf16)
    reload_val, _ = evaluate_val_avg(pred_fn, val_loaders, args.dataset)
    reload_diff = abs(reload_val["MAE"] - best_val_mae)
    if reload_diff > 1e-4:
        raise RuntimeError(f"Checkpoint reload mismatch! saved={best_val_mae}, reloaded={reload_val['MAE']}")

    arch_res = evaluate_arch_val(pred_fn, cache.splits["valid"], args.dataset, eval_mask_seeds, batch_size=batch_size)
    peak_gpu_mb = round(torch.cuda.max_memory_allocated(device) / 1024**2, 2) if torch.cuda.is_available() else 0.0
    train_sec = round(time.time() - t0, 2)

    result = {
        "experiment_id": exp_id,
        "git_commit": get_git_commit(),
        "dataset": args.dataset,
        "training_seed": seed,
        "evaluation_mask_seeds": eval_mask_seeds,
        "full_config": cfg,
        "dataset_version": {"path": meta["data_path"], "sha1": DATASET_SHA1.get(args.dataset, "unknown")},
        "best_val_epoch": best_val_ep,
        "checkpoint_type": best_ckpt_type,
        "checkpoint_path": ckpt_path,
        "checkpoint_reload_mae_diff": round(reload_diff, 8),
        "checkpoint_selection_metrics": best_val_metrics,
        "architecture_selection_metrics": arch_res["architecture_selection_metrics"],
        "per_mask_seed_avg": arch_res["per_mask_seed_avg"],
        "per_rate_metrics": arch_res["per_rate_metrics"],
        "band_metrics": arch_res["band_metrics"],
        "loss_diagnostics": {
            "at_best_val_epoch": best_epoch_loss_diag,
            "at_final_epoch": last_epoch_loss_diag,
        },
        "parameter_counts": {
            "total_parameters": param_info["total_parameters"],
            "non_bert_parameters": param_info["non_bert_parameters"],
            "active_parameters": param_info["active_parameters"],
            "active_non_bert_parameters": param_info["active_non_bert_parameters"],
            "inactive_parameter_names": param_info["inactive_parameter_names"],
        },
        "total_parameters": param_info["total_parameters"],
        "non_bert_parameters": param_info["non_bert_parameters"],
        "active_parameters": param_info["active_parameters"],
        "active_non_bert_parameters": param_info["active_non_bert_parameters"],
        "peak_gpu_memory_mb": peak_gpu_mb,
        "training_seconds": train_sec,
        "status": "completed",
    }
    assert "test" not in result

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)

    bm = arch_res["band_metrics"]
    append_phase4_ledger({
        "experiment_id": exp_id,
        "config_name": config_name,
        "dataset": args.dataset,
        "training_seed": seed,
        "best_val_epoch": best_val_ep,
        "checkpoint_type": best_ckpt_type,
        "ckpt_sel_MAE": best_val_metrics["MAE"],
        "arch_val_MAE": arch_res["architecture_selection_metrics"]["MAE"],
        "arch_val_Corr": arch_res["architecture_selection_metrics"]["Corr"],
        "clean_MAE": bm["clean_0.0"]["MAE"],
        "low_MAE": bm["low_0.1_0.3"]["MAE"],
        "medium_MAE": bm["medium_0.4_0.6"]["MAE"],
        "high_MAE": bm["high_0.7_0.9"]["MAE"],
        "extreme_MAE": bm["extreme_0.8_0.9"]["MAE"],
        "active_non_bert_params": param_info["active_non_bert_parameters"],
        "peak_gpu_mb": peak_gpu_mb,
        "training_seconds": train_sec,
        "status": "completed",
        "out_json": args.out,
    })

    print(
        f"=== DONE P4B:{config_name} {args.dataset} s{seed} ({train_sec:.1f}s, activeNB={param_info['active_non_bert_parameters']/1e6:.2f}M, peakGPU={peak_gpu_mb:.0f}MB) | "
        f"bestEp={best_val_ep}({best_ckpt_type}) ckptMAE={best_val_mae:.4f} | "
        f"ArchVal(10r x 2ms): MAE={arch_res['architecture_selection_metrics']['MAE']:.4f} Corr={arch_res['architecture_selection_metrics']['Corr']:.4f} | "
        f"Clean={bm['clean_0.0']['MAE']:.4f} Low={bm['low_0.1_0.3']['MAE']:.4f} Med={bm['medium_0.4_0.6']['MAE']:.4f} "
        f"High={bm['high_0.7_0.9']['MAE']:.4f} Ext={bm['extreme_0.8_0.9']['MAE']:.4f} ===",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, required=True)
    p.add_argument("--dataset", type=str, required=True, choices=["mosi", "sims"])
    p.add_argument("--seed", type=int, default=1111)
    p.add_argument("--epochs", type=int, default=45)
    p.add_argument("--val_only", action="store_true", default=True)
    p.add_argument("--no_val_only", dest="val_only", action="store_false")
    p.add_argument("--save_checkpoint", action="store_true", default=False)
    p.add_argument("--checkpoint_path", type=str, default=None)
    p.add_argument("--eval_mask_seeds", type=str, default="2026,2027")
    p.add_argument("--out", type=str, required=True)
    args = p.parse_args()
    run_train_val(args)
