"""
CARE-MSA-DeID: Tackling the Visual SSL Speaker-Identity Shortcut Trap
via First-Principles Dual-Mechanism De-Identification:
  1) Missing-Aware Dynamic Visual Channel (Masked Utterance-Centered Residual
     + Nearest-Observed Temporal Difference Delta_obs V): deterministically
     cancels additive static speaker identity u_{s_i} at EVERY missing rate r in [0, 0.9]
     using strictly single-utterance observed frames (zero cross-utterance/test leakage).
  2) Lightweight Visual Speaker-Identity Gradient Reversal Layer (Visual-GRL):
     adversarially purges multiplicative speaker-dependent Jacobian subspaces J_ViT(I_{s_i})
     from BOTH incomplete and privileged complete visual Perceiver latents (h_V, h_V^*)
     during training only (ZERO inference overhead).

Also includes post-training mechanistic audit of learned visual latent h_V:
  - 62-way training Speaker-ID 3-fold linear probe accuracy (measures true identity erasure)
  - Full zero-leakage Protocols A, B, C evaluation + reliability calibration probe.
"""
import os
import sys
import math
import time
import json
import copy
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

torch.set_num_threads(4)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

sys.path.insert(0, "/mnt/sda/ubuntu/lkx/papers/paper_fre1/scripts")
sys.path.insert(0, "/mnt/sda/ubuntu/lkx/papers/paper_fre1/exp_code")

from eval_harness import (
    DATASET_META,
    RawSplitCache,
    LockedEvalDataset,
    build_val_loaders,
    evaluate_val_avg,
    evaluate_all_protocols,
    setup_seed,
)
from care_msa import CAREMSA, CARELoss
from train_care import (
    PRESETS as BASE_PRESETS,
    FastTrainDataset,
    ModelEMA,
    compute_robust_train_stats,
    build_optimizer,
)


class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambd: float):
        ctx.lambd = float(lambd)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambd * grad_output, None


def grad_reverse(x: torch.Tensor, lambd: float) -> torch.Tensor:
    return _GradReverse.apply(x, lambd)


def compute_missing_aware_dynamics(v_in: torch.Tensor, obs_v: torch.Tensor):
    """
    Strictly single-utterance, missing-aware identity-cancelling visual dynamics:
      - centered: v_t - mean_{obs}(v)  (cancels additive static identity u_{s_i} for all r)
      - delta_obs: v_t - v_{prev_obs}  (nearest-observed temporal velocity, resilient to random masking)
    Inputs:
      v_in:  (B, T, D) standardized visual features (unobserved frames already zeroed)
      obs_v: (B, T) bool mask of observed valid frames
    Returns:
      centered:  (B, T, D)
      delta_obs: (B, T, D)
    """
    B, T, D = v_in.shape
    m = obs_v.unsqueeze(-1).to(v_in.dtype)  # (B, T, 1)
    cnt = m.sum(dim=1, keepdim=True).clamp(min=1.0)
    v_mean = (v_in * m).sum(dim=1, keepdim=True) / cnt
    centered = (v_in - v_mean) * m
    # If <=1 observed frame in an utterance, centered is already 0.

    # Vectorized nearest-previous-observed index for each timestep t
    t_idx = torch.arange(T, device=v_in.device).unsqueeze(0).expand(B, T)  # (B, T)
    obs_idx = torch.where(obs_v, t_idx, torch.full_like(t_idx, -1))
    # Running maximum of strictly previous observed indices: shift right by 1
    prev_obs_idx = torch.full_like(obs_idx, -1)
    if T > 1:
        prev_obs_idx[:, 1:] = torch.cummax(obs_idx[:, :-1], dim=1).values
    has_prev = obs_v & (prev_obs_idx >= 0)  # (B, T)
    safe_idx = prev_obs_idx.clamp(min=0).unsqueeze(-1).expand(B, T, D)
    prev_v = torch.gather(v_in, dim=1, index=safe_idx)
    delta_obs = (v_in - prev_v) * has_prev.unsqueeze(-1).to(v_in.dtype)
    return centered, delta_obs


class DynamicVisualStem(nn.Module):
    """
    Maps identity-free dynamic visual channels (centered residual + nearest-obs delta)
    and optionally heavily regularized gated static channel into compact D=128 visual stream.
    """
    def __init__(self, in_dim: int, out_dim: int = 128, mode: str = "delta_only", dropout: float = 0.3):
        super().__init__()
        self.mode = mode
        self.proj_centered = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim),
        )
        self.proj_delta = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim),
        )
        if mode == "dual_gated":
            self.proj_static = nn.Sequential(
                nn.Dropout(min(0.5, dropout + 0.15)),
                nn.Linear(in_dim, out_dim),
                nn.LayerNorm(out_dim),
            )
            # Initialize static gate small (~0.12) so dynamics dominate unless static truly helps
            self.static_gate_logit = nn.Parameter(torch.tensor(-2.0))
        self.out_norm = nn.LayerNorm(out_dim)

    def forward(self, v_in: torch.Tensor, obs_v: torch.Tensor) -> torch.Tensor:
        centered, delta_obs = compute_missing_aware_dynamics(v_in, obs_v)
        h_dyn = F.silu(self.proj_centered(centered) + self.proj_delta(delta_obs))
        if self.mode == "dual_gated":
            g = torch.sigmoid(self.static_gate_logit)
            h_stat = F.silu(self.proj_static(v_in))
            h = self.out_norm(h_dyn + g * h_stat)
        else:
            h = self.out_norm(h_dyn)
        return h * obs_v.unsqueeze(-1).to(h.dtype)


class CAREMSADeID(CAREMSA):
    """
    CARE-MSA extended with:
      - Missing-aware DynamicVisualStem (mode: 'raw' | 'delta_only' | 'dual_gated')
      - Lightweight Visual Speaker-Identity Discriminator + GRL (training-only)
    """
    def __init__(self, cfg: dict):
        self.v_stream_mode = cfg.get("v_stream_mode", "delta_only")
        self.use_v_grl = cfg.get("use_v_grl", True)
        self.num_speakers = int(cfg.get("num_speakers", 62))
        self.v_stem_dim = int(cfg.get("hidden_dim", 128))
        orig_v_dim = cfg["input_dims"][1]

        # If using DynamicVisualStem, enc_v receives compact v_stem_dim instead of raw 768d
        cfg_super = copy.deepcopy(cfg)
        if self.v_stream_mode in ("delta_only", "dual_gated"):
            cfg_super["input_dims"] = [cfg["input_dims"][0], self.v_stem_dim, cfg["input_dims"][2]]
        super().__init__(cfg_super)

        # Restore v_mean/v_std buffers to match raw orig_v_dim!
        self.register_buffer("v_mean", torch.zeros(1, 1, orig_v_dim))
        self.register_buffer("v_std", torch.ones(1, 1, orig_v_dim))

        if self.v_stream_mode in ("delta_only", "dual_gated"):
            self.v_dyn_stem = DynamicVisualStem(
                in_dim=orig_v_dim,
                out_dim=self.v_stem_dim,
                mode=self.v_stream_mode,
                dropout=float(cfg.get("v_stem_dropout", 0.30)),
            )
        else:
            self.v_dyn_stem = None

        if self.use_v_grl:
            D = self.D
            self.spk_disc = nn.Sequential(
                nn.Linear(D, D),
                nn.LayerNorm(D),
                nn.SiLU(),
                nn.Dropout(0.2),
                nn.Linear(D, self.num_speakers),
            )
        else:
            self.spk_disc = None
        self._grl_lambda = 0.0

    def set_grl_lambda(self, lambd: float):
        self._grl_lambda = float(lambd)

    def _encode_modalities(self, text_m, audio_m, vision_m, a_valid_mask=None, v_valid_mask=None):
        text_valid, obs_l, is_unk, obs_a, obs_v, c_l, c_a, c_v = self._compute_observable_masks(
            text_m, audio_m, vision_m, a_valid_mask, v_valid_mask
        )
        if self.use_norm:
            a_in = torch.clamp((audio_m - self.a_mean) / self.a_std, -10.0, 10.0) * obs_a.unsqueeze(-1).to(audio_m.dtype)
            v_in = torch.clamp((vision_m - self.v_mean) / self.v_std, -10.0, 10.0) * obs_v.unsqueeze(-1).to(vision_m.dtype)
        else:
            a_in, v_in = audio_m, vision_m

        if self.v_dyn_stem is not None:
            v_feat = self.v_dyn_stem(v_in, obs_v)
        else:
            v_feat = v_in

        bert_out, l_attend_mask, l_obs_mask, l_unk = self._encode_text_bert(text_m, text_valid, obs_l, is_unk)
        h_l = self.enc_l(bert_out, attend_mask=l_attend_mask, completeness=c_l, unk_mask=l_unk, obs_text_mask=l_obs_mask)
        h_a = self.enc_a(a_in, attend_mask=obs_a, completeness=c_a)
        h_v = self.enc_v(v_feat, attend_mask=obs_v, completeness=c_v)
        self._hv_trace.append(h_v)
        return h_l, h_a, h_v, torch.stack([c_l, c_a, c_v], dim=1)

    def forward(self, incomplete_input, complete_input=None, a_valid_mask=None, v_valid_mask=None):
        self._hv_trace = []
        out = super().forward(incomplete_input, complete_input, a_valid_mask, v_valid_mask)
        hv_inc = self._hv_trace[0]  # (B, K, D)
        out["hv_raw"] = hv_inc
        if self.spk_disc is not None and self.training:
            out["spk_logits_inc"] = self.spk_disc(grad_reverse(hv_inc.mean(dim=1), self._grl_lambda))
            if len(self._hv_trace) >= 2:
                hv_comp = self._hv_trace[1]
                out["spk_logits_comp"] = self.spk_disc(grad_reverse(hv_comp.mean(dim=1), self._grl_lambda))
        self._hv_trace = []
        return out


class FastTrainSpeakerDataset(FastTrainDataset):
    """Extends FastTrainDataset with strictly training-only speaker integer IDs."""
    def __init__(self, split_dict, base_seed: int, train_mode: str = "lnln", whole_drop_prob: float = 0.10):
        super().__init__(split_dict, base_seed=base_seed, train_mode=train_mode, whole_drop_prob=whole_drop_prob)
        vids = [sid.split("$_$")[0] for sid in split_dict["ids"]]
        uniq = sorted(set(vids))
        self.vid2idx = {v: i for i, v in enumerate(uniq)}
        self.num_speakers = len(uniq)
        self.spk_ids = np.array([self.vid2idx[v] for v in vids], dtype=np.int64)

    def __getitem__(self, idx):
        item = super().__getitem__(idx)
        item["spk_id"] = torch.tensor(self.spk_ids[idx], dtype=torch.long)
        return item


DEID_PRESETS = {
    "baseline_no_deid": {
        "v_stream_mode": "raw",
        "use_v_grl": False,
        "w_grl": 0.0,
        "grl_max_lambda": 0.0,
    },
    "deid_grl_only": {
        "v_stream_mode": "raw",
        "use_v_grl": True,
        "w_grl": 0.30,
        "grl_max_lambda": 1.0,
    },
    "deid_delta_only": {
        "v_stream_mode": "delta_only",
        "use_v_grl": False,
        "w_grl": 0.0,
        "grl_max_lambda": 0.0,
    },
    "deid_delta_grl": {
        "v_stream_mode": "delta_only",
        "use_v_grl": True,
        "w_grl": 0.30,
        "grl_max_lambda": 1.0,
    },
    "deid_dual_grl": {
        "v_stream_mode": "dual_gated",
        "use_v_grl": True,
        "w_grl": 0.30,
        "grl_max_lambda": 1.0,
    },
    "deid_delta_grl_strong": {
        "v_stream_mode": "delta_only",
        "use_v_grl": True,
        "w_grl": 0.50,
        "grl_max_lambda": 1.5,
    },
}


@torch.no_grad()
def audit_learned_hv(model, cache, device, seed=1111):
    """
    Mechanistic post-training audit of learned visual Perceiver latent h_V (dim=128):
      1. 62-way Speaker-ID 3-fold linear classification accuracy on `train` (identity erasure proof)
      2. Unseen-speaker Ridge affective probe on `test` h_V (true visual micro-expression SNR)
    """
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import cross_val_score

    model.eval()
    hv_splits = {}
    for sp in ("train", "valid", "test"):
        ds = LockedEvalDataset(cache.splits[sp], (0.0, 0.0, 0.0), mask_seed=seed, noise_std=0.0)
        vecs = []
        for b in DataLoader(ds, batch_size=64, shuffle=False):
            inc = (b["vision_m"].to(device), b["audio_m"].to(device), b["text_m"].to(device))
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(inc, None, b["audio_valid_mask"].to(device), b["vision_valid_mask"].to(device))
            vecs.append(out["hv_raw"].mean(dim=1).float().cpu().numpy())
        hv_splits[sp] = np.concatenate(vecs, axis=0)

    vids_tr = np.array([sid.split("$_$")[0] for sid in cache.splits["train"]["ids"]])
    sc = StandardScaler().fit(hv_splits["train"])
    Xtr = sc.transform(hv_splits["train"])
    Xva = sc.transform(hv_splits["valid"])
    Xte = sc.transform(hv_splits["test"])

    spk_acc = float(cross_val_score(LogisticRegression(C=0.1, max_iter=300), Xtr, vids_tr, cv=3).mean())
    y_tr = cache.splits["train"]["labels"]
    y_va = cache.splits["valid"]["labels"]
    y_te = cache.splits["test"]["labels"]
    best_a, best_vm = 100.0, 1e9
    for a in [1.0, 10.0, 100.0, 1000.0, 5000.0]:
        reg = Ridge(alpha=a).fit(Xtr, y_tr)
        vm = float(np.mean(np.abs(reg.predict(Xva) - y_va)))
        if vm < best_vm:
            best_vm, best_a = vm, a
    reg = Ridge(alpha=best_a).fit(Xtr, y_tr)
    pred_te = reg.predict(Xte)
    te_mae = float(np.mean(np.abs(pred_te - y_te)))
    te_corr = float(np.corrcoef(pred_te, y_te)[0, 1]) if np.std(pred_te) > 1e-8 else 0.0
    static_gate = float(torch.sigmoid(model.v_dyn_stem.static_gate_logit).item()) if (
        model.v_dyn_stem is not None and hasattr(model.v_dyn_stem, "static_gate_logit")
    ) else None

    return {
        "hv_train_spk_id_acc_pct": round(spk_acc * 100.0, 2),
        "hv_val_ridge_mae": round(best_vm, 4),
        "hv_test_ridge_mae": round(te_mae, 4),
        "hv_test_ridge_corr": round(te_corr, 4),
        "static_gate_sigmoid": round(static_gate, 4) if static_gate is not None else None,
    }


def run_deid(args):
    t0 = time.time()
    device = torch.device("cuda")
    setup_seed(args.seed)
    meta = DATASET_META[args.dataset]

    cfg = {
        "bert_pretrained": meta["bert_pretrained"],
        "input_length": meta["input_length"],
        "input_dims": meta["input_dims"],
        "hidden_dim": 128, "num_tokens": 8, "heads": 4, "dropout": 0.2,
        "rec_depth": 2, "fuse_depth": 2,
        "w_corr": 0.10, "w_comp_task": 0.50, "w_rec": 0.30,
        "w_distill": 0.25, "w_rel": 0.20, "w_uni": 0.25, "w_rank": 0.10,
    }
    cfg.update(BASE_PRESETS["v3_mlm_lnlnsched"])
    cfg.update(DEID_PRESETS[args.preset])

    cache = RawSplitCache(args.dataset)
    a_mean, a_std = compute_robust_train_stats(cache.splits["train"]["audio"], cache.splits["train"]["audio_lengths"])
    v_mean, v_std = compute_robust_train_stats(cache.splits["train"]["vision"], cache.splits["train"]["vision_lengths"])
    label_std = float(np.std(cache.splits["train"]["labels"]))

    train_ds = FastTrainSpeakerDataset(
        cache.splits["train"], base_seed=args.seed,
        train_mode=cfg["train_mode"], whole_drop_prob=cfg["whole_drop_prob"]
    )
    cfg["num_speakers"] = train_ds.num_speakers
    val_loaders = build_val_loaders(cache, batch_size=args.batch_size, mask_seed=args.seed)

    model = CAREMSADeID(cfg).to(device)
    model.set_input_stats(a_mean, a_std, v_mean, v_std)
    loss_fn = CARELoss(cfg, label_std=label_std)
    opt = build_optimizer(model, lr_bert=args.lr_bert, lr_head=args.lr_head, weight_decay=args.weight_decay)
    ema = ModelEMA(model, decay=cfg["ema_decay"])

    total_epochs = args.epochs
    warmup_ep = 4
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda ep: (ep + 1) / warmup_ep if ep < warmup_ep else 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (ep - warmup_ep) / max(1, total_epochs - warmup_ep)))
    )

    n_total = sum(p.numel() for p in model.parameters())
    n_non_bert = sum(p.numel() for n, p in model.named_parameters() if "bert" not in n and "spk_disc" not in n)
    n_spk_disc = sum(p.numel() for n, p in model.named_parameters() if "spk_disc" in n)

    def mk_pred(m):
        def fn(b):
            inc = (b["vision_m"].to(device), b["audio_m"].to(device), b["text_m"].to(device))
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = m(inc, None, b["audio_valid_mask"].to(device), b["vision_valid_mask"].to(device))
            return out["sentiment_preds"].float()
        return fn

    best_val_mae = float("inf")
    best_val_metrics = None
    best_ep = 0
    best_state = None
    w_grl = float(cfg["w_grl"])
    grl_max = float(cfg["grl_max_lambda"])

    for ep in range(1, total_epochs + 1):
        p = float(ep - 1) / max(1, total_epochs - 1)
        grl_lam = grl_max * (2.0 / (1.0 + math.exp(-10.0 * p)) - 1.0) if cfg["use_v_grl"] else 0.0
        model.set_grl_lambda(grl_lam)

        train_ds.resample(ep)
        loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
        model.train()
        tr_sum, spk_sum, n_b = 0.0, 0.0, 0
        for data in loader:
            inc = (data["vision_m"].to(device), data["audio_m"].to(device), data["text_m"].to(device))
            comp = (data["vision"].to(device), data["audio"].to(device), data["text"].to(device))
            am = data["audio_valid_mask"].to(device)
            vm = data["vision_valid_mask"].to(device)
            y = data["labels"]["M"].to(device)
            spk_y = data["spk_id"].to(device)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(inc, comp, am, vm)
                loss, _ = loss_fn(out, y)
                loss_spk = torch.tensor(0.0, device=device)
                if w_grl > 0.0 and "spk_logits_inc" in out:
                    has_v = (out["comp"][:, 2] > 0.05)
                    l_s1 = F.cross_entropy(out["spk_logits_inc"][has_v], spk_y[has_v]) if has_v.any() else torch.tensor(0.0, device=device)
                    l_s2 = F.cross_entropy(out["spk_logits_comp"], spk_y) if "spk_logits_comp" in out else l_s1
                    loss_spk = 0.5 * (l_s1 + l_s2)
                    loss = loss + w_grl * loss_spk
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ema.update(model)
            tr_sum += float(loss.item())
            spk_sum += float(loss_spk.item())
            n_b += 1
        sched.step()

        model.eval()
        va, _ = evaluate_val_avg(mk_pred(model), val_loaders, args.dataset)
        if va["MAE"] < best_val_mae:
            best_val_mae, best_val_metrics, best_ep = va["MAE"], va, ep
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}
        if ep >= 5:
            bk = {k: v.detach().clone() for k, v in model.state_dict().items()}
            ema.copy_to(model)
            model.eval()
            ve, _ = evaluate_val_avg(mk_pred(model), val_loaders, args.dataset)
            if ve["MAE"] < best_val_mae:
                best_val_mae, best_val_metrics, best_ep = ve["MAE"], ve, ep
                best_state = {k: v.cpu() for k, v in model.state_dict().items()}
            model.load_state_dict(bk)

        if ep % 10 == 0 or ep == 1 or ep == total_epochs:
            print(f"[DeID:{args.preset} {args.dataset} s{args.seed}] ep={ep:2d}/{total_epochs} tr={tr_sum/n_b:.4f} spkCE={spk_sum/n_b:.3f} lam={grl_lam:.2f} val={va['MAE']:.4f} best={best_val_mae:.4f}@ep{best_ep} t={time.time()-t0:.1f}s", flush=True)

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    test_res = evaluate_all_protocols(mk_pred(model), cache, args.dataset, mask_seed=args.seed, batch_size=args.batch_size)
    hv_audit = audit_learned_hv(model, cache, device, seed=args.seed)

    # Also compute reliability probe on 6 key probes (clean, r0.5, r0.9, drop_L, only_A, only_V)
    probes = [
        ("clean_r0.0", (0.0, 0.0, 0.0)),
        ("severe_r0.9", (0.9, 0.9, 0.9)),
        ("drop_L", (1.0, 0.0, 0.0)),
        ("only_A", (1.0, 0.0, 1.0)),
        ("only_V", (1.0, 1.0, 0.0)),
    ]
    rel_audit = {}
    with torch.no_grad():
        for pname, rates in probes:
            ds = LockedEvalDataset(cache.splits["test"], rates, mask_seed=args.seed, noise_std=0.0)
            pis, vars_, errs = [], [], []
            for b in DataLoader(ds, batch_size=64, shuffle=False):
                inc = (b["vision_m"].to(device), b["audio_m"].to(device), b["text_m"].to(device))
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(inc, None, b["audio_valid_mask"].to(device), b["vision_valid_mask"].to(device))
                pis.append(out["pi"].float().cpu().numpy())
                vars_.append(out["uni_var"].float().cpu().numpy())
                y = b["labels"]["M"].numpy().reshape(-1, 1)
                errs.append(np.abs(out["sentiment_preds"].float().cpu().numpy() - y))
            rel_audit[pname] = {
                "pi_LAV": [round(float(x), 4) for x in np.concatenate(pis).mean(axis=0)],
                "var_LAV": [round(float(x), 4) for x in np.concatenate(vars_).mean(axis=0)],
                "fused_MAE": round(float(np.concatenate(errs).mean()), 4),
            }

    payload = {
        "method": f"CARE_DeID_{args.preset}",
        "preset": args.preset,
        "dataset": args.dataset,
        "seed": args.seed,
        "epochs": total_epochs,
        "cfg": cfg,
        "params_total": n_total,
        "params_non_bert_infer": n_non_bert,
        "params_spk_disc_train_only": n_spk_disc,
        "best_val_epoch": best_ep,
        "best_val_metrics": best_val_metrics,
        "total_seconds": round(time.time() - t0, 1),
        "hv_audit": hv_audit,
        "rel_audit": rel_audit,
        "test": test_res,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(payload, f, indent=2)

    pa = test_res["proto_A_avg"]
    pb = test_res["proto_B_avg"]
    pc = test_res["proto_C_noisy"]
    r89 = 0.5 * (test_res["proto_A_per_r"]["0.8"]["MAE"] + test_res["proto_A_per_r"]["0.9"]["MAE"])
    print(
        f"=== DONE DeID:{args.preset} {args.dataset} s{args.seed} ({payload['total_seconds']}s, inferNB={n_non_bert/1e6:.2f}M) | "
        f"Val={best_val_mae:.4f} | A={pa['MAE']:.4f} Corr={pa['Corr']:.4f} r>=0.8={r89:.4f} | "
        f"B={pb['MAE']:.4f} dropL={test_res['proto_B_per_case']['drop_L']['MAE']:.4f} onlyV={test_res['proto_B_per_case']['only_V']['MAE']:.4f} | "
        f"C={pc['MAE']:.4f} | hV_SpkID={hv_audit['hv_train_spk_id_acc_pct']:.1f}% hV_Corr={hv_audit['hv_test_ridge_corr']:+.4f} ===",
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=list(DEID_PRESETS.keys()), required=True)
    ap.add_argument("--dataset", choices=["mosi", "mosi_ssl", "mosi_hubert", "mosi_marlin", "mosi_hubert_fer7", "mosi_hubert_fer768"], required=True)
    ap.add_argument("--seed", type=int, default=1111)
    ap.add_argument("--epochs", type=int, default=45)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr_bert", type=float, default=2e-5)
    ap.add_argument("--lr_head", type=float, default=3e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-2)
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()
    run_deid(args)
