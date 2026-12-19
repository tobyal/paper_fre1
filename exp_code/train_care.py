"""
Leak-free, BF16-accelerated Autoresearch trainer for CARE-MSA v3.
Single locked hyperparameter configuration across MOSI, CH-SIMS, and MOSEI.
"""
import os
import sys
import csv
import time
import json
import math
import argparse
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

torch.set_num_threads(4)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

sys.path.insert(0, "/mnt/sda/ubuntu/lkx/papers/paper_fre1/scripts")
sys.path.insert(0, "/mnt/sda/ubuntu/lkx/papers/paper_fre1/exp_code")
from eval_harness import (
    DATASET_META,
    WHOLE_MODALITY_CASES,
    RawSplitCache,
    build_val_loaders,
    evaluate_val_avg,
    evaluate_all_protocols,
    setup_seed,
)
from care_msa import CAREMSA, CARELoss


PRESETS = {
    # --- Wave 3 Controlled Comparisons (all share identical v3 backbone & scale-safe beta-NLL) ---
    "v3_raw": {
        "use_input_norm": True, "text_mask_mode": "raw",
        "use_multilayer_bert": True, "use_masked_moments": True, "use_cls_anchor": True,
        "use_cm_mlr": True, "use_priv_distill": True, "use_evidential": True,
        "use_syn_fusion": True, "use_cons_gate": True, "use_corr_loss": True,
        "train_mode": "hybrid", "whole_drop_prob": 0.15, "ema_decay": 0.985,
    },
    "v3_mlm": {
        "use_input_norm": True, "text_mask_mode": "mlm_mask",
        "use_multilayer_bert": True, "use_masked_moments": True, "use_cls_anchor": True,
        "use_cm_mlr": True, "use_priv_distill": True, "use_evidential": True,
        "use_syn_fusion": True, "use_cons_gate": True, "use_corr_loss": True,
        "train_mode": "hybrid", "whole_drop_prob": 0.15, "ema_decay": 0.985,
    },
    "v3_obs": {
        "use_input_norm": True, "text_mask_mode": "obs_attn",
        "use_multilayer_bert": True, "use_masked_moments": True, "use_cls_anchor": True,
        "use_cm_mlr": True, "use_priv_distill": True, "use_evidential": True,
        "use_syn_fusion": True, "use_cons_gate": True, "use_corr_loss": True,
        "train_mode": "hybrid", "whole_drop_prob": 0.15, "ema_decay": 0.985,
    },
    "v3_raw_lnlnsched": {
        "use_input_norm": True, "text_mask_mode": "raw",
        "use_multilayer_bert": True, "use_masked_moments": True, "use_cls_anchor": True,
        "use_cm_mlr": True, "use_priv_distill": True, "use_evidential": True,
        "use_syn_fusion": True, "use_cons_gate": True, "use_corr_loss": True,
        "train_mode": "lnln", "whole_drop_prob": 0.10, "ema_decay": 0.985,
    },
    "v3_mlm_lnlnsched": {
        "use_input_norm": True, "text_mask_mode": "mlm_mask",
        "use_multilayer_bert": True, "use_masked_moments": True, "use_cls_anchor": True,
        "use_cm_mlr": True, "use_priv_distill": True, "use_evidential": True,
        "use_syn_fusion": True, "use_cons_gate": True, "use_corr_loss": True,
        "train_mode": "lnln", "whole_drop_prob": 0.10, "ema_decay": 0.985,
    },
    # --- Clean Ablations of v3_mlm (for Table 3 Ablation Study!) ---
    "abl_no_norm": {
        "use_input_norm": False, "text_mask_mode": "mlm_mask",
        "use_multilayer_bert": True, "use_masked_moments": True, "use_cls_anchor": True,
        "use_cm_mlr": True, "use_priv_distill": True, "use_evidential": True,
        "use_syn_fusion": True, "use_cons_gate": True, "use_corr_loss": True,
        "train_mode": "lnln", "whole_drop_prob": 0.10, "ema_decay": 0.985,
    },
    "abl_no_moments": {
        "use_input_norm": True, "text_mask_mode": "mlm_mask",
        "use_multilayer_bert": True, "use_masked_moments": False, "use_cls_anchor": True,
        "use_cm_mlr": True, "use_priv_distill": True, "use_evidential": True,
        "use_syn_fusion": True, "use_cons_gate": True, "use_corr_loss": True,
        "train_mode": "lnln", "whole_drop_prob": 0.10, "ema_decay": 0.985,
    },
    "abl_no_cm_mlr": {
        "use_input_norm": True, "text_mask_mode": "mlm_mask",
        "use_multilayer_bert": True, "use_masked_moments": True, "use_cls_anchor": True,
        "use_cm_mlr": False, "use_priv_distill": True, "use_evidential": True,
        "use_syn_fusion": True, "use_cons_gate": True, "use_corr_loss": True,
        "train_mode": "lnln", "whole_drop_prob": 0.10, "ema_decay": 0.985,
    },
    "abl_no_distill": {
        "use_input_norm": True, "text_mask_mode": "mlm_mask",
        "use_multilayer_bert": True, "use_masked_moments": True, "use_cls_anchor": True,
        "use_cm_mlr": True, "use_priv_distill": False, "use_evidential": True,
        "use_syn_fusion": True, "use_cons_gate": True, "use_corr_loss": True,
        "train_mode": "lnln", "whole_drop_prob": 0.10, "ema_decay": 0.985,
    },
    "abl_no_evidential": {
        "use_input_norm": True, "text_mask_mode": "mlm_mask",
        "use_multilayer_bert": True, "use_masked_moments": True, "use_cls_anchor": True,
        "use_cm_mlr": True, "use_priv_distill": True, "use_evidential": False,
        "use_syn_fusion": True, "use_cons_gate": False, "use_corr_loss": True,
        "train_mode": "lnln", "whole_drop_prob": 0.10, "ema_decay": 0.985,
    },
    "abl_no_syn": {
        "use_input_norm": True, "text_mask_mode": "mlm_mask",
        "use_multilayer_bert": True, "use_masked_moments": True, "use_cls_anchor": True,
        "use_cm_mlr": True, "use_priv_distill": True, "use_evidential": True,
        "use_syn_fusion": False, "use_cons_gate": False, "use_corr_loss": True,
        "train_mode": "lnln", "whole_drop_prob": 0.10, "ema_decay": 0.985,
    },
    "abl_no_whole_drop": {
        "use_input_norm": True, "text_mask_mode": "mlm_mask",
        "use_multilayer_bert": True, "use_masked_moments": True, "use_cls_anchor": True,
        "use_cm_mlr": True, "use_priv_distill": True, "use_evidential": True,
        "use_syn_fusion": True, "use_cons_gate": True, "use_corr_loss": True,
        "train_mode": "lnln", "whole_drop_prob": 0.0, "ema_decay": 0.985,
    },
    "abl_no_multilayer": {
        "use_input_norm": True, "text_mask_mode": "mlm_mask",
        "use_multilayer_bert": False, "use_masked_moments": True, "use_cls_anchor": False,
        "use_cm_mlr": True, "use_priv_distill": True, "use_evidential": True,
        "use_syn_fusion": True, "use_cons_gate": True, "use_corr_loss": True,
        "train_mode": "lnln", "whole_drop_prob": 0.10, "ema_decay": 0.985,
    },
}


class FastTrainDataset(Dataset):
    def __init__(self, split_dict, base_seed: int, train_mode: str = "hybrid", whole_drop_prob: float = 0.15):
        self.text = split_dict["text"]
        self.vision = split_dict["vision"]
        self.audio = split_dict["audio"]
        self.labels = split_dict["labels"]
        self.labels_T = split_dict.get("labels_T", None)
        self.labels_A = split_dict.get("labels_A", None)
        self.labels_V = split_dict.get("labels_V", None)
        self.base_seed = base_seed
        self.train_mode = train_mode
        self.whole_drop_prob = whole_drop_prob

        Ta = self.audio.shape[1]
        Tv = self.vision.shape[1]
        al = split_dict["audio_lengths"].reshape(-1, 1)
        vl = split_dict["vision_lengths"].reshape(-1, 1)
        self.audio_valid_mask = (np.arange(Ta)[None, :] < al).astype(np.float32)
        self.vision_valid_mask = (np.arange(Tv)[None, :] < vl).astype(np.float32)
        self.text_valid_mask = self.text[:, 1, :].astype(np.float32)
        has_zero = (self.text_valid_mask == 0).any(axis=1)
        self.text_len = np.where(has_zero, np.argmin(self.text_valid_mask, axis=1), self.text.shape[2])
        self.resample(0)

    def resample(self, epoch: int):
        N = len(self.labels)
        rng = np.random.RandomState(self.base_seed * 10007 + epoch * 31 + 7)
        if self.train_mode == "hybrid":
            # 35% clean r=0, 65% uniform U(0.05, 0.95) with 30% synchronized across L/A/V
            mrs = [rng.uniform(0.05, 0.95, size=(N, 1)).astype(np.float32) for _ in range(3)]
            for i in range(3):
                zero_idx = rng.choice(N, size=int(0.35 * N), replace=False)
                mrs[i][zero_idx] = 0.0
            sync_idx = rng.choice(N, size=int(0.30 * N), replace=False)
            sync_r = rng.uniform(0.0, 0.95, size=(len(sync_idx), 1)).astype(np.float32)
            for i in range(3):
                mrs[i][sync_idx] = sync_r
        else:
            # Official LNLN/RECAP 50% clean + 50% U(0, 1)
            mrs = [rng.uniform(0.0, 1.0, size=(N, 1)).astype(np.float32) for _ in range(3)]
            for i in range(3):
                zero_idx = rng.choice(N, size=N // 2, replace=False)
                mrs[i][zero_idx] = 0.0

        if self.whole_drop_prob > 0.0:
            drop_indices = np.where(rng.rand(N) < self.whole_drop_prob)[0]
            case_probs = [0.10, 0.20, 0.20, 0.10, 0.10, 0.30]
            chosen = rng.choice(len(WHOLE_MODALITY_CASES), size=len(drop_indices), p=case_probs)
            for idx, c_i in zip(drop_indices, chosen):
                rl, ra, rv = WHOLE_MODALITY_CASES[c_i][1]
                mrs[0][idx, 0], mrs[1][idx, 0], mrs[2][idx, 0] = rl, ra, rv

        self.mr_l, self.mr_a, self.mr_v = mrs

        u_l = rng.uniform(size=self.text_valid_mask.shape)
        m_l = (u_l > self.mr_l).astype(np.float32) * self.text_valid_mask
        m_l[:, 0] = 1.0
        last_pos = np.clip(self.text_len - 1, 0, m_l.shape[1] - 1)
        m_l[np.arange(N), last_pos] = 1.0
        text_ids_m = m_l * self.text[:, 0, :] + 100.0 * (self.text_valid_mask - m_l)
        self.text_m = np.stack([text_ids_m, self.text_valid_mask, self.text[:, 2, :]], axis=1).astype(np.float32)

        u_a = rng.uniform(size=self.audio_valid_mask.shape)
        m_a = (u_a > self.mr_a).astype(np.float32) * self.audio_valid_mask
        self.audio_m = (m_a[:, :, None] * self.audio).astype(np.float32)

        u_v = rng.uniform(size=self.vision_valid_mask.shape)
        m_v = (u_v > self.mr_v).astype(np.float32) * self.vision_valid_mask
        self.vision_m = (m_v[:, :, None] * self.vision).astype(np.float32)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "text": torch.from_numpy(self.text[idx]),
            "text_m": torch.from_numpy(self.text_m[idx]),
            "audio": torch.from_numpy(self.audio[idx]),
            "audio_m": torch.from_numpy(self.audio_m[idx]),
            "audio_valid_mask": torch.from_numpy(self.audio_valid_mask[idx]),
            "vision": torch.from_numpy(self.vision[idx]),
            "vision_m": torch.from_numpy(self.vision_m[idx]),
            "vision_valid_mask": torch.from_numpy(self.vision_valid_mask[idx]),
            "labels": (
                {
                    "M": torch.tensor([self.labels[idx]], dtype=torch.float32),
                    "T": torch.tensor([self.labels_T[idx]], dtype=torch.float32),
                    "A": torch.tensor([self.labels_A[idx]], dtype=torch.float32),
                    "V": torch.tensor([self.labels_V[idx]], dtype=torch.float32),
                }
                if self.labels_T is not None and self.labels_A is not None and self.labels_V is not None
                else {"M": torch.tensor([self.labels[idx]], dtype=torch.float32)}
            ),
        }


class ModelEMA:
    def __init__(self, model: torch.nn.Module, decay: float = 0.985):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: torch.nn.Module):
        d = self.decay
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(d).add_(v.detach(), alpha=1.0 - d)
            else:
                self.shadow[k].copy_(v)

    def copy_to(self, model: torch.nn.Module):
        model.load_state_dict(self.shadow, strict=True)


def compute_robust_train_stats(arr: np.ndarray, lengths: np.ndarray):
    N, T, D = arr.shape
    # Subsample rows if N > 4000 (e.g., MOSEI N=16326) so stats run in <1s without 10GB temporary copy
    step = max(1, N // 3000)
    sub_arr = arr[::step]
    sub_len = lengths[::step]
    mask = np.arange(T)[None, :] < sub_len.reshape(-1, 1)
    valid = sub_arr[mask]
    lo = np.percentile(valid, 0.5, axis=0)
    hi = np.percentile(valid, 99.5, axis=0)
    clipped = np.clip(valid, lo, hi)
    med = np.median(clipped, axis=0).astype(np.float32)
    q75 = np.percentile(clipped, 75, axis=0)
    q25 = np.percentile(clipped, 25, axis=0)
    iqr_std = ((q75 - q25) / 1.349).astype(np.float32)
    emp_std = clipped.std(axis=0).astype(np.float32)
    std = np.where(iqr_std > 1e-4, iqr_std, emp_std)
    std = np.maximum(std, 1e-3).astype(np.float32)
    return med, std


def build_optimizer(model, lr_bert: float, lr_head: float, weight_decay: float):
    no_decay = ("bias", "LayerNorm.weight", "norm")
    bert_decay, bert_nodecay = [], []
    head_decay, head_nodecay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_nd = any(nd in n for nd in no_decay)
        if n.startswith("bert."):
            (bert_nodecay if is_nd else bert_decay).append(p)
        else:
            (head_nodecay if is_nd else head_decay).append(p)
    groups = [
        {"params": bert_decay, "lr": lr_bert, "weight_decay": weight_decay},
        {"params": bert_nodecay, "lr": lr_bert, "weight_decay": 0.0},
        {"params": head_decay, "lr": lr_head, "weight_decay": weight_decay},
        {"params": head_nodecay, "lr": lr_head, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups)


def run_experiment(args):
    t0 = time.time()
    setup_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta = DATASET_META[args.dataset]

    cfg = {
        "bert_pretrained": meta["bert_pretrained"],
        "input_length": meta["input_length"],
        "input_dims": meta["input_dims"],
        "hidden_dim": args.hidden_dim,
        "num_tokens": args.num_tokens,
        "heads": args.heads,
        "dropout": args.dropout,
        "rec_depth": args.rec_depth,
        "fuse_depth": args.fuse_depth,
        "w_corr": args.w_corr,
        "w_comp_task": args.w_comp_task,
        "w_rec": args.w_rec,
        "w_distill": args.w_distill,
        "w_rel": args.w_rel,
        "w_uni": args.w_uni,
        "w_rank": args.w_rank,
    }
    cfg.update(PRESETS[args.preset])
    if args.whole_drop_prob >= 0.0:
        cfg["whole_drop_prob"] = args.whole_drop_prob

    cache = RawSplitCache(args.dataset)
    a_mean, a_std = compute_robust_train_stats(cache.splits["train"]["audio"], cache.splits["train"]["audio_lengths"])
    v_mean, v_std = compute_robust_train_stats(cache.splits["train"]["vision"], cache.splits["train"]["vision_lengths"])
    train_label_std = float(np.std(cache.splits["train"]["labels"]))

    train_ds = FastTrainDataset(
        cache.splits["train"], base_seed=args.seed,
        train_mode=cfg["train_mode"], whole_drop_prob=cfg["whole_drop_prob"]
    )
    val_loaders = build_val_loaders(cache, batch_size=args.batch_size, mask_seed=args.seed)

    model = CAREMSA(cfg).to(device)
    model.set_input_stats(a_mean, a_std, v_mean, v_std)
    loss_fn = CARELoss(cfg, label_std=train_label_std)
    optimizer = build_optimizer(model, lr_bert=args.lr_bert, lr_head=args.lr_head, weight_decay=args.weight_decay)

    ema = ModelEMA(model, decay=cfg["ema_decay"]) if cfg["ema_decay"] > 0.0 else None

    # Step-budget-aware default epochs: MOSEI has 12x more samples per epoch than MOSI/SIMS!
    total_epochs = args.epochs
    if total_epochs <= 0:
        total_epochs = 12 if args.dataset == "mosei" else 45
    warmup_epochs = max(1, int(0.1 * total_epochs))

    def lr_lambda(ep):
        if ep < warmup_epochs:
            return float(ep + 1) / float(warmup_epochs)
        prog = float(ep - warmup_epochs) / max(1.0, float(total_epochs - warmup_epochs))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    def make_predict_fn(m):
        def predict_fn(batch):
            inc = (batch["vision_m"].to(device), batch["audio_m"].to(device), batch["text_m"].to(device))
            am = batch["audio_valid_mask"].to(device)
            vm = batch["vision_valid_mask"].to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=args.bf16):
                out = m(inc, complete_input=None, a_valid_mask=am, v_valid_mask=vm)
            return out["sentiment_preds"].float()
        return predict_fn

    best_val_mae = float("inf")
    best_val_ep = -1
    best_val_metrics = None
    best_state = None
    use_comp_pass = cfg["use_priv_distill"]

    for ep in range(1, total_epochs + 1):
        train_ds.resample(ep)
        loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=False)
        model.train()
        tot_loss, n_batches = 0.0, 0
        for data in loader:
            inc = (data["vision_m"].to(device), data["audio_m"].to(device), data["text_m"].to(device))
            comp = (data["vision"].to(device), data["audio"].to(device), data["text"].to(device)) if use_comp_pass else None
            am = data["audio_valid_mask"].to(device)
            vm = data["vision_valid_mask"].to(device)
            y = data["labels"]["M"].to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=args.bf16):
                out = model(inc, complete_input=comp, a_valid_mask=am, v_valid_mask=vm)
                loss, _ = loss_fn(out, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if ema is not None:
                ema.update(model)
            tot_loss += float(loss.item())
            n_batches += 1
        scheduler.step()

        model.eval()
        val_avg, _ = evaluate_val_avg(make_predict_fn(model), val_loaders, args.dataset)
        if val_avg["MAE"] < best_val_mae:
            best_val_mae = val_avg["MAE"]
            best_val_ep = ep
            best_val_metrics = val_avg
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}

        if ema is not None and ep >= max(2, total_epochs // 8):
            raw_backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
            ema.copy_to(model)
            model.eval()
            val_ema, _ = evaluate_val_avg(make_predict_fn(model), val_loaders, args.dataset)
            if val_ema["MAE"] < best_val_mae:
                best_val_mae = val_ema["MAE"]
                best_val_ep = ep
                best_val_metrics = val_ema
                best_state = {k: v.cpu() for k, v in model.state_dict().items()}
            model.load_state_dict(raw_backup)

        if ep % 5 == 0 or ep == 1 or ep == total_epochs:
            print(f"[CARE:{args.preset} {args.dataset} s{args.seed}] ep={ep}/{total_epochs} tr={tot_loss/n_batches:.4f} val_MAE={val_avg['MAE']:.4f} val_Corr={val_avg['Corr']:.4f} best={best_val_mae:.4f}@ep{best_val_ep} elapsed={time.time()-t0:.1f}s", flush=True)

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    test_res = evaluate_all_protocols(make_predict_fn(model), cache, args.dataset, mask_seed=args.seed, batch_size=args.batch_size)
    total_time = time.time() - t0

    n_total = sum(p.numel() for p in model.parameters())
    n_non_bert = sum(p.numel() for n, p in model.named_parameters() if not n.startswith("bert."))

    payload = {
        "method": f"CARE_{args.preset}",
        "preset": args.preset,
        "dataset": args.dataset,
        "seed": args.seed,
        "epochs": total_epochs,
        "cfg": cfg,
        "train_label_std": round(train_label_std, 4),
        "params_total": n_total,
        "params_non_bert": n_non_bert,
        "best_val_epoch": best_val_ep,
        "best_val_metrics": best_val_metrics,
        "total_seconds": round(total_time, 1),
        "test": test_res,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(payload, f, indent=2)

    ledger_path = "/mnt/sda/ubuntu/lkx/papers/paper_fre1/results/ledger.csv"
    write_hdr = not os.path.exists(ledger_path)
    with open(ledger_path, "a", newline="") as f:
        w = csv.writer(f)
        if write_hdr:
            w.writerow(["method", "dataset", "seed", "best_val_ep", "val_MAE", "val_Corr", "testA_MAE", "testA_Corr", "testB_MAE", "testC_MAE", "seconds", "out_json"])
        w.writerow([
            payload["method"], args.dataset, args.seed, best_val_ep,
            best_val_metrics["MAE"], best_val_metrics["Corr"],
            test_res["proto_A_avg"]["MAE"], test_res["proto_A_avg"]["Corr"],
            test_res["proto_B_avg"]["MAE"], test_res["proto_C_noisy"]["MAE"],
            payload["total_seconds"], args.out,
        ])

    print(f"=== DONE CARE:{args.preset} {args.dataset} s{args.seed} ({total_time:.1f}s, nonBERT={n_non_bert/1e6:.2f}M) | Val={best_val_metrics} | ProtoA={test_res['proto_A_avg']} | ProtoB={test_res['proto_B_avg']} | ProtoC={test_res['proto_C_noisy']} ===", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--preset", type=str, default="v3_mlm", choices=list(PRESETS.keys()))
    p.add_argument("--dataset", type=str, required=True, choices=["mosi", "sims", "mosei", "mosi_ssl", "mosi_hubert", "mosi_marlin", "mosi_hubert_fer7", "mosi_hubert_fer768"])
    p.add_argument("--seed", type=int, default=1111)
    p.add_argument("--epochs", type=int, default=0)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr_bert", type=float, default=2e-5)
    p.add_argument("--lr_head", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=1e-2)
    p.add_argument("--hidden_dim", type=int, default=128)
    p.add_argument("--num_tokens", type=int, default=8)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--rec_depth", type=int, default=2)
    p.add_argument("--fuse_depth", type=int, default=2)
    p.add_argument("--w_corr", type=float, default=0.10)
    p.add_argument("--w_comp_task", type=float, default=0.50)
    p.add_argument("--w_rec", type=float, default=0.30)
    p.add_argument("--w_distill", type=float, default=0.25)
    p.add_argument("--w_rel", type=float, default=0.20)
    p.add_argument("--w_uni", type=float, default=0.25)
    p.add_argument("--w_rank", type=float, default=0.10)
    p.add_argument("--whole_drop_prob", type=float, default=-1.0)
    p.add_argument("--bf16", action="store_true", default=True)
    p.add_argument("--out", type=str, required=True)
    args = p.parse_args()
    run_experiment(args)
