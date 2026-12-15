"""
Strict Validation-Only Controlled Convergence Trainer & Evaluator for CARE-MSA (Phase 1).

Hard Guarantees:
  1. --val_only (default True) deletes/forbids any access to the `test` split.
     Zero test-set inference or metrics can ever be generated.
  2. Separated RNG streams:
       - Model init: setup_seed(seed)
       - Training missingness masks: local np.random.RandomState(seed*10007 + ep*31 + 7)
       - DataLoader shuffle: dedicated torch.Generator().manual_seed(seed*100003 + ep)
       - Checkpoint selection valid masks: VAL_RATES=[0.0, 0.2, 0.5, 0.8], mask_seed=seed
       - Architecture selection valid masks: ARCH_VAL_RATES=[0.0..0.9], mask_seeds=[2026, 2027]
  3. Deep-copies best weights, explicitly records `checkpoint_type` ("raw" vs "ema"),
     persists `.pt` checkpoint to disk, reloads from disk, and runs 10-rate x 2-seed
     validation architecture evaluation.
"""
import os
import sys
import csv
import json
import math
import time
import fcntl
import hashlib
import argparse
import subprocess
import numpy as np
import torch
from torch.utils.data import DataLoader

torch.set_num_threads(4)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

ROOT = "/mnt/sda/ubuntu/lkx/papers/paper_fre1"
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "exp_code"))

from eval_harness import (
    DATASET_META,
    VAL_RATES,
    RawSplitCache,
    LockedEvalDataset,
    build_val_loaders,
    evaluate_val_avg,
    compute_metrics,
    setup_seed,
)
from care_converge import CAREMSA_Converge, CARELoss_Converge
from train_care import (
    FastTrainDataset,
    ModelEMA,
    compute_robust_train_stats,
    build_optimizer,
)

ARCH_VAL_RATES = [round(0.1 * i, 1) for i in range(10)]  # 0.0 .. 0.9
DEFAULT_EVAL_MASK_SEEDS = [2026, 2027]
DATASET_SHA1 = {
    "mosi": "5da0b8440fc5a7c3a457859af27458beb993e088",
    "sims": "a00c73e92f66896403c09dbad63e242d5af756f8",
    "mosei": "db3e2cff4d706a88ee156981c2100975513d4610",
}


def get_git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], text=True
        ).strip()
    except Exception:
        return "unknown"


@torch.no_grad()
def evaluate_arch_val(predict_fn, valid_split: dict, dataset_name: str, eval_mask_seeds: list, batch_size: int = 64):
    """
    Evaluate model on the `valid` split across all 10 missing rates (0.0..0.9)
    and all `eval_mask_seeds` (e.g., [2026, 2027]).
    """
    per_seed_per_rate = {}
    for mseed in eval_mask_seeds:
        skey = str(mseed)
        per_seed_per_rate[skey] = {}
        for r in ARCH_VAL_RATES:
            rkey = f"{r:.1f}"
            ds = LockedEvalDataset(valid_split, (r, r, r), mask_seed=int(mseed), noise_std=0.0)
            loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
            preds, trues = [], []
            for batch in loader:
                p = predict_fn(batch)
                preds.append(p.detach().cpu().numpy().reshape(-1))
                trues.append(batch["labels"]["M"].numpy().reshape(-1))
            per_seed_per_rate[skey][rkey] = compute_metrics(
                dataset_name, np.concatenate(preds), np.concatenate(trues)
            )

    # Average per missing rate across eval_mask_seeds
    metric_keys = list(next(iter(next(iter(per_seed_per_rate.values())).values())).keys())
    per_rate_avg = {}
    for r in ARCH_VAL_RATES:
        rkey = f"{r:.1f}"
        per_rate_avg[rkey] = {
            k: round(float(np.mean([per_seed_per_rate[str(ms)][rkey][k] for ms in eval_mask_seeds])), 4)
            for k in metric_keys
        }

    # Overall architecture selection metrics (mean over 10 rates x eval_mask_seeds)
    arch_avg = {
        k: round(float(np.mean([per_rate_avg[f"{r:.1f}"][k] for r in ARCH_VAL_RATES])), 4)
        for k in metric_keys
    }

    # Per-mask-seed overall average (for mask-seed variance inspection)
    per_mask_seed_avg = {}
    for ms in eval_mask_seeds:
        skey = str(ms)
        per_mask_seed_avg[skey] = {
            k: round(float(np.mean([per_seed_per_rate[skey][f"{r:.1f}"][k] for r in ARCH_VAL_RATES])), 4)
            for k in metric_keys
        }

    # Missing-rate bands
    bands_def = {
        "clean_0.0": ["0.0"],
        "low_0.1_0.3": ["0.1", "0.2", "0.3"],
        "medium_0.4_0.6": ["0.4", "0.5", "0.6"],
        "high_0.7_0.9": ["0.7", "0.8", "0.9"],
        "extreme_0.8_0.9": ["0.8", "0.9"],
    }
    band_metrics = {}
    for bname, rlist in bands_def.items():
        band_metrics[bname] = {
            k: round(float(np.mean([per_rate_avg[rk][k] for rk in rlist])), 4)
            for k in metric_keys
        }

    return {
        "architecture_selection_metrics": arch_avg,
        "per_mask_seed_avg": per_mask_seed_avg,
        "per_rate_metrics": per_rate_avg,
        "per_seed_per_rate_metrics": per_seed_per_rate,
        "band_metrics": band_metrics,
    }


def make_predict_fn(model, device, use_bf16: bool):
    def predict_fn(batch):
        inc = (batch["vision_m"].to(device), batch["audio_m"].to(device), batch["text_m"].to(device))
        am = batch["audio_valid_mask"].to(device)
        vm = batch["vision_valid_mask"].to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            out = model(inc, complete_input=None, a_valid_mask=am, v_valid_mask=vm)
        return out["sentiment_preds"].float()
    return predict_fn


def append_ledger(row: dict):
    ledger_path = os.path.join(ROOT, "results/convergence/ledger.csv")
    os.makedirs(os.path.dirname(ledger_path), exist_ok=True)
    fields = [
        "experiment_id", "config_name", "R", "D", "U", "dataset", "training_seed",
        "best_val_epoch", "checkpoint_type",
        "ckpt_sel_MAE", "arch_val_MAE", "arch_val_Corr",
        "clean_MAE", "low_MAE", "medium_MAE", "high_MAE", "extreme_MAE",
        "total_parameters", "non_bert_parameters", "active_parameters", "active_non_bert_parameters",
        "training_seconds", "status", "out_json"
    ]
    with open(ledger_path, "a+", newline="") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        f.seek(0)
        is_empty = len(f.read(1)) == 0
        f.seek(0, os.SEEK_END)
        writer = csv.DictWriter(f, fieldnames=fields)
        if is_empty:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in fields})
        f.flush()
        fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def run_eval_only(args):
    if not args.val_only:
        raise RuntimeError("Phase 1 Convergence forbids non-val_only execution! Always pass --val_only.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint_path, map_location="cpu")
    cfg = ckpt["full_config"]
    dataset = args.dataset or ckpt["dataset"]
    seed = args.seed if args.seed is not None else ckpt["training_seed"]
    eval_mask_seeds = [int(x) for x in args.eval_mask_seeds.split(",")]

    cache = RawSplitCache(dataset)
    # Hard guard: immediately purge test split!
    cache.splits.pop("test", None)
    assert "test" not in cache.splits

    model = CAREMSA_Converge(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    pred_fn = make_predict_fn(model, device, use_bf16=bool(cfg.get("bf16", True)))
    val_loaders = build_val_loaders(cache, batch_size=int(cfg["batch_size"]), mask_seed=seed)
    ckpt_sel_avg, _ = evaluate_val_avg(pred_fn, val_loaders, dataset)
    arch_res = evaluate_arch_val(pred_fn, cache.splits["valid"], dataset, eval_mask_seeds, batch_size=int(cfg["batch_size"]))

    out_payload = {
        "mode": "eval_only",
        "checkpoint_path": args.checkpoint_path,
        "dataset": dataset,
        "training_seed": seed,
        "evaluation_mask_seeds": eval_mask_seeds,
        "best_val_epoch": ckpt["best_val_epoch"],
        "checkpoint_type": ckpt["checkpoint_type"],
        "checkpoint_selection_metrics": ckpt_sel_avg,
        **arch_res,
    }
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(out_payload, f, indent=2)
    print(f"[EVAL_ONLY] ckpt={os.path.basename(args.checkpoint_path)} ckpt_sel_MAE={ckpt_sel_avg['MAE']:.4f} arch_val_MAE={arch_res['architecture_selection_metrics']['MAE']:.4f}", flush=True)
    return out_payload


def run_train_val(args):
    if not args.val_only:
        raise RuntimeError("Phase 1 Convergence strictly requires --val_only (test-set evaluation is forbidden).")
    if args.dataset not in ("mosi", "sims", "mosei"):
        raise ValueError(f"Phase 1 Convergence only permits mosi or sims, got {args.dataset}")

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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

    # 1. Load train & valid splits ONLY; immediately delete `test` split from memory!
    cache = RawSplitCache(args.dataset)
    cache.splits.pop("test", None)
    assert "test" not in cache.splits, "Hard guard violation: test split must not exist!"

    a_mean, a_std = compute_robust_train_stats(cache.splits["train"]["audio"], cache.splits["train"]["audio_lengths"])
    v_mean, v_std = compute_robust_train_stats(cache.splits["train"]["vision"], cache.splits["train"]["vision_lengths"])
    train_label_std = float(np.std(cache.splits["train"]["labels"]))

    # 2. Separated RNG stream #1: Model initialization
    setup_seed(seed)
    model = CAREMSA_Converge(cfg).to(device)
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

    # Separated RNG stream #2 (inside FastTrainDataset) & #4 (checkpoint val loaders)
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
        # Deterministic identical missingness masks across all 8 configs
        train_ds.resample(ep)
        # Separated RNG stream #3: Dedicated per-epoch DataLoader permutation generator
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
                out = model(inc, complete_input=comp, a_valid_mask=am, v_valid_mask=vm)
                loss, diag = loss_fn(out, y)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss detected at ep={ep}: {diag}")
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

        ep_loss_diag = {
            k: ("inactive" if v == "inactive" else round(v / max(1, n_batches), 5))
            for k, v in diag_sums.items()
        }
        last_epoch_loss_diag = ep_loss_diag

        # Evaluate Raw weights on fixed checkpoint-selection valid loaders
        model.eval()
        val_raw, _ = evaluate_val_avg(make_predict_fn(model, device, use_bf16), val_loaders, args.dataset)
        if val_raw["MAE"] < best_val_mae:
            best_val_mae = val_raw["MAE"]
            best_val_ep = ep
            best_ckpt_type = "raw"
            best_val_metrics = val_raw
            best_epoch_loss_diag = ep_loss_diag
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        # Evaluate EMA weights cleanly without mutating live weights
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
                best_epoch_loss_diag = ep_loss_diag
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(raw_backup)

        if ep % 5 == 0 or ep == 1 or ep == total_epochs:
            ema_str = f"{val_ema_mae:.4f}" if val_ema_mae is not None else "n/a"
            print(
                f"[CONV:{config_name} {args.dataset} s{seed}] ep={ep:2d}/{total_epochs} "
                f"tr={ep_loss_diag['total_loss']:.4f} rawVal={val_raw['MAE']:.4f} emaVal={ema_str} "
                f"best={best_val_mae:.4f}@ep{best_val_ep}({best_ckpt_type}) t={time.time()-t0:.1f}s",
                flush=True,
            )

    train_seconds = round(time.time() - t0, 1)

    # Persist real best checkpoint to disk if requested, then reload from disk for architecture eval
    ckpt_path = args.checkpoint_path
    if args.save_checkpoint:
        if not ckpt_path:
            ckpt_path = os.path.join(ROOT, "results/convergence/checkpoints", f"{exp_id}.pt")
        os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
        torch.save({
            "experiment_id": exp_id,
            "git_commit": get_git_commit(),
            "dataset": args.dataset,
            "training_seed": seed,
            "best_val_epoch": best_val_ep,
            "checkpoint_type": best_ckpt_type,
            "full_config": cfg,
            "model_state_dict": best_state,
        }, ckpt_path)
        reloaded = torch.load(ckpt_path, map_location="cpu")
        model.load_state_dict({k: v.to(device) for k, v in reloaded["model_state_dict"].items()})
    else:
        ckpt_path = None
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    model.eval()
    pred_fn = make_predict_fn(model, device, use_bf16)

    # Verify reloaded checkpoint matches checkpoint_selection MAE exactly
    recheck_val, _ = evaluate_val_avg(pred_fn, val_loaders, args.dataset)
    reload_mae_diff = abs(recheck_val["MAE"] - best_val_metrics["MAE"])
    if reload_mae_diff > 1e-4:
        raise RuntimeError(f"Checkpoint reload parity failed! diff={reload_mae_diff}")

    # Architecture Selection Evaluation: 10 missing rates (0.0..0.9) x EVAL_MASK_SEEDS on valid split ONLY
    arch_res = evaluate_arch_val(pred_fn, cache.splits["valid"], args.dataset, eval_mask_seeds, batch_size=batch_size)

    payload = {
        "experiment_id": exp_id,
        "git_commit": get_git_commit(),
        "dataset": args.dataset,
        "training_seed": seed,
        "evaluation_mask_seeds": eval_mask_seeds,
        "full_config": cfg,
        "dataset_version": {
            "path": meta["data_path"],
            "sha1": DATASET_SHA1.get(args.dataset, "unknown"),
            "train_samples": int(len(cache.splits["train"]["labels"])),
            "valid_samples": int(len(cache.splits["valid"]["labels"])),
        },
        "best_val_epoch": int(best_val_ep),
        "checkpoint_type": best_ckpt_type,
        "checkpoint_path": ckpt_path,
        "checkpoint_reload_mae_diff": round(float(reload_mae_diff), 6),
        "checkpoint_selection_metrics": best_val_metrics,
        "architecture_selection_metrics": arch_res["architecture_selection_metrics"],
        "per_mask_seed_avg": arch_res["per_mask_seed_avg"],
        "per_rate_metrics": arch_res["per_rate_metrics"],
        "band_metrics": arch_res["band_metrics"],
        "loss_diagnostics": {
            "at_best_val_epoch": best_epoch_loss_diag,
            "at_final_epoch": last_epoch_loss_diag,
        },
        "total_parameters": param_info["total_parameters"],
        "non_bert_parameters": param_info["non_bert_parameters"],
        "active_parameters": param_info["active_parameters"],
        "active_non_bert_parameters": param_info["active_non_bert_parameters"],
        "inactive_parameter_names": param_info["inactive_parameter_names"],
        "training_seconds": train_seconds,
        "status": "completed",
    }

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(payload, f, indent=2)

    bm = arch_res["band_metrics"]
    am = arch_res["architecture_selection_metrics"]
    append_ledger({
        "experiment_id": exp_id,
        "config_name": config_name,
        "R": cfg["factors"]["R"], "D": cfg["factors"]["D"], "U": cfg["factors"]["U"],
        "dataset": args.dataset, "training_seed": seed,
        "best_val_epoch": best_val_ep, "checkpoint_type": best_ckpt_type,
        "ckpt_sel_MAE": best_val_metrics["MAE"],
        "arch_val_MAE": am["MAE"], "arch_val_Corr": am["Corr"],
        "clean_MAE": bm["clean_0.0"]["MAE"],
        "low_MAE": bm["low_0.1_0.3"]["MAE"],
        "medium_MAE": bm["medium_0.4_0.6"]["MAE"],
        "high_MAE": bm["high_0.7_0.9"]["MAE"],
        "extreme_MAE": bm["extreme_0.8_0.9"]["MAE"],
        "total_parameters": param_info["total_parameters"],
        "non_bert_parameters": param_info["non_bert_parameters"],
        "active_parameters": param_info["active_parameters"],
        "active_non_bert_parameters": param_info["active_non_bert_parameters"],
        "training_seconds": train_seconds,
        "status": "completed",
        "out_json": args.out,
    })

    print(
        f"=== DONE CONV:{config_name} {args.dataset} s{seed} ({train_seconds}s, activeNB={param_info['active_non_bert_parameters']/1e6:.2f}M) | "
        f"bestEp={best_val_ep}({best_ckpt_type}) ckptMAE={best_val_metrics['MAE']:.4f} | "
        f"ArchVal(10r x 2ms): MAE={am['MAE']:.4f} Corr={am['Corr']:.4f} | "
        f"Clean={bm['clean_0.0']['MAE']:.4f} Low={bm['low_0.1_0.3']['MAE']:.4f} Med={bm['medium_0.4_0.6']['MAE']:.4f} "
        f"High={bm['high_0.7_0.9']['MAE']:.4f} Ext={bm['extreme_0.8_0.9']['MAE']:.4f} ===",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default=None)
    p.add_argument("--dataset", type=str, default=None, choices=["mosi", "sims", "mosei"])
    p.add_argument("--seed", type=int, default=1111)
    p.add_argument("--epochs", type=int, default=45)
    p.add_argument("--val_only", action="store_true", default=True)
    p.add_argument("--no_val_only", dest="val_only", action="store_false")
    p.add_argument("--save_checkpoint", action="store_true", default=False)
    p.add_argument("--checkpoint_path", type=str, default=None)
    p.add_argument("--eval_only", action="store_true", default=False)
    p.add_argument("--eval_mask_seeds", type=str, default="2026,2027")
    p.add_argument("--out", type=str, required=True)
    args = p.parse_args()
    if args.eval_only:
        run_eval_only(args)
    else:
        if not args.config or not args.dataset:
            raise ValueError("--config and --dataset are required unless --eval_only is set.")
        run_train_val(args)
