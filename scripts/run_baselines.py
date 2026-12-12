"""
Faithful runner for untouched upstream baselines:
  - recap: Official Taylor-HHT/RECAP-MSA (AAAI 2026 Oral)
  - lnln:  Official Haoyu-ha/LNLN (NeurIPS 2024)

Both are trained with their exact upstream model architectures, losses, optimizers,
and schedulers, and evaluated through the locked leak-free `eval_harness.py`
(selecting the SINGLE best checkpoint purely on `valid` avg MAE over r={0.0,0.2,0.5,0.8}).
"""
import os
import sys
import time
import copy
import json
import yaml
import argparse
import importlib.util
import torch
torch.set_num_threads(4)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
from torch.utils.data import DataLoader

sys.path.insert(0, "/mnt/sda/ubuntu/lkx/papers/paper_fre1/scripts")
from eval_harness import (
    DATASET_META,
    RawSplitCache,
    DynamicTrainDataset,
    build_val_loaders,
    evaluate_val_avg,
    evaluate_all_protocols,
    setup_seed,
)


def load_upstream_recap(dataset_name: str):
    repo = "/mnt/sda/ubuntu/lkx/papers/paper_fre1/baseline/RECAP-MSA"
    sys.path.insert(0, repo)
    base_ds = "mosi" if dataset_name.startswith("mosi") else dataset_name
    with open(os.path.join(repo, f"configs/train_{base_ds}.yaml")) as f:
        cfg = yaml.load(f, Loader=yaml.FullLoader)
    cfg["dataset"]["dataPath"] = DATASET_META[dataset_name]["data_path"]
    cfg["model"]["feature_extractor"]["input_length"] = list(DATASET_META[dataset_name]["input_length"])
    cfg["model"]["feature_extractor"]["input_dims"] = list(DATASET_META[dataset_name]["input_dims"])
    from models.recap import build_model
    from core.losses import MultimodalLoss_stage1, MultimodalLoss_stage2
    from core.scheduler import get_scheduler
    return cfg, build_model, MultimodalLoss_stage1, MultimodalLoss_stage2, get_scheduler


def load_upstream_lnln(dataset_name: str):
    repo = "/mnt/sda/ubuntu/lkx/papers/paper_fre1/baseline/LNLN"
    sys.path.insert(0, repo)
    base_ds = "mosi" if dataset_name.startswith("mosi") else dataset_name
    with open(os.path.join(repo, f"configs/train_{base_ds}.yaml")) as f:
        cfg = yaml.load(f, Loader=yaml.FullLoader)
    cfg["dataset"]["dataPath"] = DATASET_META[dataset_name]["data_path"]
    cfg["model"]["feature_extractor"]["input_length"] = list(DATASET_META[dataset_name]["input_length"])
    cfg["model"]["feature_extractor"]["input_dims"] = list(DATASET_META[dataset_name]["input_dims"])
    from models.lnln import build_model
    from core.losses import MultimodalLoss
    from core.scheduler import get_scheduler
    return cfg, build_model, MultimodalLoss, get_scheduler


def run_recap(dataset_name: str, seed: int, epochs_s1: int, epochs_s2: int, out_json: str, device: torch.device):
    t0 = time.time()
    cfg, build_model, LossS1, LossS2, get_scheduler = load_upstream_recap(dataset_name)
    if epochs_s1 > 0:
        cfg["base"]["n_epochs_stage1"] = epochs_s1
        cfg["base"]["n_epochs"] = epochs_s1
    setup_seed(seed)
    cache = RawSplitCache(dataset_name)
    train_ds = DynamicTrainDataset(cache.splits["train"], base_seed=seed)
    val_loaders = build_val_loaders(cache, batch_size=cfg["base"]["batch_size"], mask_seed=seed)

    # --- Stage 1: Completion ---
    model = build_model(cfg).to(device)
    loss_fn_s1 = LossS1(cfg)
    opt_s1 = torch.optim.AdamW(model.parameters(), lr=cfg["base"]["lr"], weight_decay=cfg["base"]["weight_decay"])
    sched_s1 = get_scheduler(opt_s1, cfg)

    best_s1_loss = float("inf")
    best_gen_state = None
    for ep in range(1, cfg["base"]["n_epochs_stage1"] + 1):
        train_ds.resample(ep)
        loader = DataLoader(train_ds, batch_size=cfg["base"]["batch_size"], shuffle=True, num_workers=0)
        model.train()
        tot_loss, n_batches = 0.0, 0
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
            n_batches += 1
        sched_s1.step()
        avg_l = tot_loss / max(1, n_batches)
        if avg_l < best_s1_loss:
            best_s1_loss = avg_l
            best_gen_state = copy.deepcopy(model.generator.state_dict())
        if ep % 10 == 0 or ep == 1 or ep == cfg["base"]["n_epochs_stage1"]:
            print(f"[RECAP-S1 {dataset_name} s{seed}] ep={ep}/{cfg['base']['n_epochs_stage1']} loss={avg_l:.4f} elapsed={time.time()-t0:.1f}s", flush=True)

    s1_time = time.time() - t0
    del model, opt_s1, sched_s1
    torch.cuda.empty_cache()

    # --- Stage 2: Fusion & Prediction (exact upstream: fresh model + load frozen generator) ---
    if epochs_s2 > 0:
        cfg["base"]["n_epochs_stage2"] = epochs_s2
        cfg["base"]["n_epochs"] = epochs_s2
    setup_seed(seed)
    model = build_model(cfg).to(device)
    model.generator.load_state_dict(best_gen_state)
    for p in model.generator.parameters():
        p.requires_grad = False

    loss_fn_s2 = LossS2(cfg)
    opt_s2 = torch.optim.AdamW(model.parameters(), lr=cfg["base"]["lr"], weight_decay=cfg["base"]["weight_decay"])
    sched_s2 = get_scheduler(opt_s2, cfg)

    best_val_mae = float("inf")
    best_val_ep = -1
    best_val_metrics = None
    best_state = None

    def predict_fn(batch):
        inc = (batch["vision_m"].to(device), batch["audio_m"].to(device), batch["text_m"].to(device))
        # Pass zeros as dummy labels at eval time to guarantee ZERO label leakage!
        dummy_y = torch.zeros_like(batch["labels"]["M"]).to(device)
        out = model((None, None, None), inc, dummy_y, mode="fusion_prediction")
        return out["sentiment_preds"]

    for ep in range(1, cfg["base"]["n_epochs_stage2"] + 1):
        train_ds.resample(1000 + ep)
        loader = DataLoader(train_ds, batch_size=cfg["base"]["batch_size"], shuffle=True, num_workers=0)
        model.train()
        tot_loss, n_batches = 0.0, 0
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
            n_batches += 1
        sched_s2.step()

        model.eval()
        val_avg, _ = evaluate_val_avg(predict_fn, val_loaders, dataset_name)
        if val_avg["MAE"] < best_val_mae:
            best_val_mae = val_avg["MAE"]
            best_val_ep = ep
            best_val_metrics = val_avg
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}
        if ep % 10 == 0 or ep == 1 or ep == cfg["base"]["n_epochs_stage2"]:
            print(f"[RECAP-S2 {dataset_name} s{seed}] ep={ep}/{cfg['base']['n_epochs_stage2']} tr={tot_loss/n_batches:.4f} val_MAE={val_avg['MAE']:.4f} best={best_val_mae:.4f}@ep{best_val_ep} elapsed={time.time()-t0:.1f}s", flush=True)

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    test_res = evaluate_all_protocols(predict_fn, cache, dataset_name, mask_seed=seed, batch_size=cfg["base"]["batch_size"])
    total_time = time.time() - t0
    payload = {
        "method": "RECAP_official",
        "dataset": dataset_name,
        "seed": seed,
        "epochs_s1": cfg["base"]["n_epochs_stage1"],
        "epochs_s2": cfg["base"]["n_epochs_stage2"],
        "best_val_epoch": best_val_ep,
        "best_val_metrics": best_val_metrics,
        "s1_seconds": round(s1_time, 1),
        "total_seconds": round(total_time, 1),
        "test": test_res,
    }
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"=== DONE RECAP {dataset_name} s{seed} ({total_time:.1f}s) | ProtoA={test_res['proto_A_avg']} | ProtoB={test_res['proto_B_avg']} | ProtoC={test_res['proto_C_noisy']} ===", flush=True)


def run_lnln(dataset_name: str, seed: int, epochs: int, out_json: str, device: torch.device):
    t0 = time.time()
    cfg, build_model, LossFn, get_scheduler = load_upstream_lnln(dataset_name)
    if epochs > 0:
        cfg["base"]["n_epochs"] = epochs
    setup_seed(seed)
    cache = RawSplitCache(dataset_name)
    train_ds = DynamicTrainDataset(cache.splits["train"], base_seed=seed)
    val_loaders = build_val_loaders(cache, batch_size=cfg["base"]["batch_size"], mask_seed=seed)

    model = build_model(cfg).to(device)
    loss_fn = LossFn(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["base"]["lr"], weight_decay=cfg["base"]["weight_decay"])
    sched = get_scheduler(opt, cfg)

    best_val_mae = float("inf")
    best_val_ep = -1
    best_val_metrics = None
    best_state = None

    def predict_fn(batch):
        inc = (batch["vision_m"].to(device), batch["audio_m"].to(device), batch["text_m"].to(device))
        out = model((None, None, None), inc)
        return out["sentiment_preds"]

    for ep in range(1, cfg["base"]["n_epochs"] + 1):
        train_ds.resample(ep)
        loader = DataLoader(train_ds, batch_size=cfg["base"]["batch_size"], shuffle=True, num_workers=0)
        model.train()
        tot_loss, n_batches = 0.0, 0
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
            out = model(comp, inc)
            l = loss_fn(out, label)
            opt.zero_grad()
            l["loss"].backward()
            opt.step()
            tot_loss += float(l["loss"].item())
            n_batches += 1
        sched.step()

        model.eval()
        val_avg, _ = evaluate_val_avg(predict_fn, val_loaders, dataset_name)
        if val_avg["MAE"] < best_val_mae:
            best_val_mae = val_avg["MAE"]
            best_val_ep = ep
            best_val_metrics = val_avg
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}
        if ep % 10 == 0 or ep == 1 or ep == cfg["base"]["n_epochs"]:
            print(f"[LNLN {dataset_name} s{seed}] ep={ep}/{cfg['base']['n_epochs']} tr={tot_loss/n_batches:.4f} val_MAE={val_avg['MAE']:.4f} best={best_val_mae:.4f}@ep{best_val_ep} elapsed={time.time()-t0:.1f}s", flush=True)

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    test_res = evaluate_all_protocols(predict_fn, cache, dataset_name, mask_seed=seed, batch_size=cfg["base"]["batch_size"])
    total_time = time.time() - t0
    payload = {
        "method": "LNLN_official",
        "dataset": dataset_name,
        "seed": seed,
        "epochs": cfg["base"]["n_epochs"],
        "best_val_epoch": best_val_ep,
        "best_val_metrics": best_val_metrics,
        "total_seconds": round(total_time, 1),
        "test": test_res,
    }
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"=== DONE LNLN {dataset_name} s{seed} ({total_time:.1f}s) | ProtoA={test_res['proto_A_avg']} | ProtoB={test_res['proto_B_avg']} | ProtoC={test_res['proto_C_noisy']} ===", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--method", choices=["recap", "lnln"], required=True)
    p.add_argument("--dataset", choices=["mosi", "sims", "mosei", "mosi_ssl", "mosi_hubert", "mosi_marlin"], required=True)
    p.add_argument("--seed", type=int, default=1111)
    p.add_argument("--epochs_s1", type=int, default=0)
    p.add_argument("--epochs_s2", type=int, default=0)
    p.add_argument("--epochs", type=int, default=0)
    p.add_argument("--out", type=str, required=True)
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.method == "recap":
        run_recap(args.dataset, args.seed, args.epochs_s1, args.epochs_s2, args.out, device)
    else:
        run_lnln(args.dataset, args.seed, args.epochs, args.out, device)
