"""
CARE-MSA v4: Coherent Affective Recovery & Reliability-Calibrated Fusion
========================================================================
Clean, self-contained, single-hyperparameter flagship framework combining every
validated discovery from Waves 1-3:
  1. Train-split robust standardization (cures CH-SIMS 2.76e7 outlier explosion)
  2. Mask-Aware Perceiver Bottleneck Encoders + Zero-Param Sinusoidal PosEnc
     + Sampling-Invariant Masked Temporal Moment Anchor ([mean_obs, std_obs, max_obs])
     + Optional BERT Multi-Layer Aggregation (4 learnable scalars)
  3. Joint Cross-Modal Masked Latent Recovery (CM-MLR) with strong log-completeness key bias
  4. Unified Single-Stage Privileged Complete-to-Incomplete Distillation:
     - Missingness-weighted local latent alignment (Cosine + LN-SmoothL1)
     - Complete-Anchored Affective InfoNCE (CA-InfoNCE): sentiment-distance-weighted
       contrastive alignment pulling corrupted Z_inc to complete Z_comp while repelling
       opposite-sentiment utterances!
     - Batch affective relational geometry MSE + logit distillation
  5. Scale-Safe Heteroscedastic beta-NLL (ICLR'22, beta=0.5, var >= 0.05) + True Calibrated MIR
  6. Reliability-Biased Synergistic Cross-Modal Fusion + Gated Precision Consensus Head
  7. BERT Layer-Wise Learning Rate Decay (LLRD=0.88) + Evaluation Weight EMA
"""
import os
import sys
import csv
import math
import time
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import BertModel

torch.set_num_threads(4)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

sys.path.insert(0, "/mnt/sda/ubuntu/lkx/papers/paper_fre1/scripts")
from eval_harness import (
    DATASET_META,
    WHOLE_MODALITY_CASES,
    RawSplitCache,
    build_val_loaders,
    evaluate_val_avg,
    evaluate_all_protocols,
    setup_seed,
)


def build_sinusoidal_pos_emb(max_len: int, dim: int) -> torch.Tensor:
    pe = torch.zeros(max_len, dim)
    position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / dim))
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe.unsqueeze(0)


class BiasedMultiheadAttention(nn.Module):
    def __init__(self, dim: int, heads: int = 4, dropout: float = 0.15):
        super().__init__()
        assert dim % heads == 0
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.scale = self.head_dim ** -0.5
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, q, k, v, key_padding_mask=None, key_bias=None):
        B, Tq, D = q.shape
        Tk = k.shape[1]
        qh = self.q_proj(q).view(B, Tq, self.heads, self.head_dim).transpose(1, 2)
        kh = self.k_proj(k).view(B, Tk, self.heads, self.head_dim).transpose(1, 2)
        vh = self.v_proj(v).view(B, Tk, self.heads, self.head_dim).transpose(1, 2)
        logits = torch.matmul(qh, kh.transpose(-2, -1)) * self.scale
        if key_bias is not None:
            logits = logits + key_bias[:, None, None, :]
        if key_padding_mask is not None:
            all_masked = key_padding_mask.all(dim=-1, keepdim=True)
            safe_mask = key_padding_mask & (~all_masked)
            logits = logits.masked_fill(safe_mask[:, None, None, :], -1e4)
        attn = self.drop(F.softmax(logits, dim=-1))
        if key_padding_mask is not None:
            all_masked = key_padding_mask.all(dim=-1)
            if all_masked.any():
                attn = attn.masked_fill(all_masked[:, None, None, None], 0.0)
        out = torch.matmul(attn, vh).transpose(1, 2).contiguous().view(B, Tq, D)
        return self.out_proj(out)


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, heads: int = 4, mlp_ratio: float = 2.0, dropout: float = 0.15):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = BiasedMultiheadAttention(dim, heads=heads, dropout=dropout)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x, key_padding_mask=None, key_bias=None):
        h = self.norm1(x)
        x = x + self.attn(h, h, h, key_padding_mask=key_padding_mask, key_bias=key_bias)
        x = x + self.ffn(self.norm2(x))
        return x


class MaskAwarePerceiverEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, max_len: int, num_tokens: int = 8,
                 heads: int = 4, dropout: float = 0.15, is_text: bool = False,
                 use_masked_moments: bool = True):
        super().__init__()
        self.is_text = is_text
        self.hidden_dim = hidden_dim
        self.num_tokens = num_tokens
        self.use_masked_moments = use_masked_moments and (not is_text)

        self.in_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        if not is_text:
            self.local_conv = nn.Sequential(
                nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1, groups=4),
                nn.GELU(),
                nn.Conv1d(hidden_dim, hidden_dim, kernel_size=1),
            )
            self.conv_norm = nn.LayerNorm(hidden_dim)
            if self.use_masked_moments:
                self.moment_mlp = nn.Sequential(
                    nn.Linear(input_dim * 3, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                )
        else:
            self.unk_emb = nn.Parameter(torch.zeros(1, 1, hidden_dim))
            nn.init.normal_(self.unk_emb, std=0.02)

        self.register_buffer("sin_pos", build_sinusoidal_pos_emb(max_len + 4, hidden_dim))
        self.latents = nn.Parameter(torch.zeros(1, num_tokens, hidden_dim))
        nn.init.normal_(self.latents, std=0.02)
        self.absent_tokens = nn.Parameter(torch.zeros(1, num_tokens, hidden_dim))
        nn.init.normal_(self.absent_tokens, std=0.02)

        self.q_norm = nn.LayerNorm(hidden_dim)
        self.kv_norm = nn.LayerNorm(hidden_dim)
        self.cross_attn = BiasedMultiheadAttention(hidden_dim, heads=heads, dropout=dropout)
        self.cross_ffn_norm = nn.LayerNorm(hidden_dim)
        self.cross_ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Dropout(dropout),
        )
        self.self_block = TransformerBlock(hidden_dim, heads=heads, mlp_ratio=2.0, dropout=dropout)

    def _compute_masked_moments(self, x, mask):
        mf = mask.unsqueeze(-1).float()
        cnt = mf.sum(dim=1).clamp(min=1.0)
        xf = x.float()
        mean = (xf * mf).sum(dim=1) / cnt
        var = (((xf - mean.unsqueeze(1)).pow(2)) * mf).sum(dim=1) / cnt
        std = torch.sqrt(var.clamp(min=1e-6))
        mx = xf.masked_fill(~mask.unsqueeze(-1), -1e4).max(dim=1).values
        mx = mx * (mask.sum(dim=1, keepdim=True) > 0).float()
        return self.moment_mlp(torch.cat([mean, std, mx], dim=-1).to(x.dtype))

    def forward(self, x, attend_mask, completeness, unk_mask=None):
        B, T, _ = x.shape
        h = self.in_proj(x)
        anchor = None
        if not self.is_text:
            m = attend_mask.unsqueeze(-1).to(h.dtype)
            h = h * m
            hc = self.local_conv(h.transpose(1, 2)).transpose(1, 2)
            h = self.conv_norm(h + hc) * m
            if self.use_masked_moments:
                anchor = self._compute_masked_moments(x, attend_mask)
        else:
            if unk_mask is not None:
                h = h + unk_mask.unsqueeze(-1).to(h.dtype) * self.unk_emb

        h = h + self.sin_pos[:, :T, :].to(h.dtype)
        q = self.latents.expand(B, -1, -1)
        q = q + self.cross_attn(self.q_norm(q), self.kv_norm(h), self.kv_norm(h), key_padding_mask=~attend_mask)
        q = q + self.cross_ffn(self.cross_ffn_norm(q))
        if anchor is not None:
            q = q + 0.35 * anchor.unsqueeze(1)
        q = self.self_block(q)

        is_present = (completeness > 1e-4).view(B, 1, 1).to(q.dtype)
        return is_present * q + (1.0 - is_present) * self.absent_tokens.expand(B, -1, -1)


class AttentionPool(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(dim, dim // 2), nn.Tanh(), nn.Linear(dim // 2, 1))

    def forward(self, x):
        w = F.softmax(self.score(x), dim=1)
        return (x * w).sum(dim=1)


class CAREV4(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = cfg
        D = cfg.get("hidden_dim", 128)
        K = cfg.get("num_tokens", 8)
        heads = cfg.get("heads", 4)
        dropout = cfg.get("dropout", 0.15)
        self.D = D
        self.K = K

        self.use_norm = cfg.get("use_input_norm", True)
        self.text_mask_mode = cfg.get("text_mask_mode", "raw")
        self.use_multilayer_bert = cfg.get("use_multilayer_bert", True)
        self.use_masked_moments = cfg.get("use_masked_moments", True)
        self.use_cm_mlr = cfg.get("use_cm_mlr", True)
        self.use_evidential = cfg.get("use_evidential", True)
        self.use_syn_fusion = cfg.get("use_syn_fusion", True)
        self.use_cons_gate = cfg.get("use_cons_gate", True)

        dim_l, dim_v, dim_a = cfg["input_dims"]
        len_l, len_v, len_a = cfg["input_length"]
        self.register_buffer("a_mean", torch.zeros(dim_a))
        self.register_buffer("a_std", torch.ones(dim_a))
        self.register_buffer("v_mean", torch.zeros(dim_v))
        self.register_buffer("v_std", torch.ones(dim_v))

        self.bert = BertModel.from_pretrained(cfg["bert_pretrained"], output_hidden_states=True)
        if self.use_multilayer_bert:
            self.bert_layer_weights = nn.Parameter(torch.tensor([0.05, 0.15, 0.30, 0.50]))

        self.enc_l = MaskAwarePerceiverEncoder(dim_l, D, len_l, K, heads, dropout, is_text=True, use_masked_moments=False)
        self.enc_a = MaskAwarePerceiverEncoder(dim_a, D, len_a, K, heads, dropout, is_text=False, use_masked_moments=self.use_masked_moments)
        self.enc_v = MaskAwarePerceiverEncoder(dim_v, D, len_v, K, heads, dropout, is_text=False, use_masked_moments=self.use_masked_moments)

        self.comp_mlp = nn.Sequential(nn.Linear(3, D // 2), nn.GELU(), nn.Linear(D // 2, D))
        self.mod_type_emb = nn.Parameter(torch.zeros(3, 1, D))
        nn.init.normal_(self.mod_type_emb, std=0.02)

        if self.use_cm_mlr:
            self.rec_blocks = nn.ModuleList([TransformerBlock(D, heads, 2.0, dropout) for _ in range(cfg.get("rec_depth", 2))])
            self.rec_norm = nn.LayerNorm(D)
            self.rec_delta_cross = nn.Linear(D, D)
            self.rec_delta_refine = nn.Linear(D, D)
            self.rec_key_bias_scale = nn.Parameter(torch.tensor(0.8))
            self.rec_alpha_keep = nn.Parameter(torch.tensor(0.7))

        self.uni_pools = nn.ModuleList([AttentionPool(D) for _ in range(3)])
        self.uni_heads = nn.ModuleList([
            nn.Sequential(nn.Linear(D * 2, D), nn.LayerNorm(D), nn.GELU(), nn.Dropout(dropout), nn.Linear(D, 2))
            for _ in range(3)
        ])
        self.rel_temp = nn.Parameter(torch.tensor(1.0))
        self.rel_comp_bias = nn.Parameter(torch.tensor([0.5, 0.5, 0.5]))
        self.rel_prior = nn.Parameter(torch.tensor([0.2, 0.0, 0.0]))

        self.fuse_token = nn.Parameter(torch.zeros(1, 1, D))
        nn.init.normal_(self.fuse_token, std=0.02)
        if self.use_syn_fusion:
            self.fuse_blocks = nn.ModuleList([TransformerBlock(D, heads, 2.0, dropout) for _ in range(cfg.get("fuse_depth", 2))])
            self.fuse_key_bias_scale = nn.Parameter(torch.tensor(0.6))
        self.fuse_norm = nn.LayerNorm(D)
        self.syn_pred_head = nn.Sequential(nn.Linear(D, D // 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(D // 2, 1))
        self.cons_gate = nn.Sequential(nn.Linear(D + 6, D // 2), nn.GELU(), nn.Linear(D // 2, 1))

    def set_input_stats(self, a_mean, a_std, v_mean, v_std):
        self.a_mean.copy_(torch.as_tensor(a_mean, dtype=torch.float32))
        self.a_std.copy_(torch.as_tensor(a_std, dtype=torch.float32))
        self.v_mean.copy_(torch.as_tensor(v_mean, dtype=torch.float32))
        self.v_std.copy_(torch.as_tensor(v_std, dtype=torch.float32))

    def _compute_observable_masks(self, text_m, audio_m, vision_m, a_valid_mask=None, v_valid_mask=None):
        input_ids = text_m[:, 0, :].long()
        text_valid = text_m[:, 1, :] > 0.5
        is_unk = text_valid & (input_ids == 100)
        obs_l = (text_valid & (~is_unk)).clone()
        obs_l[:, 0] = True
        content_valid_l = (text_valid.sum(dim=1).float() - 2.0).clamp(min=1.0)
        content_obs_l = (obs_l.sum(dim=1).float() - 2.0).clamp(min=0.0)
        c_l = (content_obs_l / content_valid_l).clamp(0.0, 1.0)

        obs_a = audio_m.abs().sum(dim=-1) > 1e-7
        obs_v = vision_m.abs().sum(dim=-1) > 1e-7
        if a_valid_mask is not None:
            a_val = a_valid_mask > 0.5
            obs_a = obs_a & a_val
            c_a = (obs_a.sum(dim=1).float() / a_val.sum(dim=1).float().clamp(min=1.0)).clamp(0.0, 1.0)
        else:
            c_a = (obs_a.sum(dim=1).float() / float(audio_m.size(1))).clamp(0.0, 1.0)
        if v_valid_mask is not None:
            v_val = v_valid_mask > 0.5
            obs_v = obs_v & v_val
            c_v = (obs_v.sum(dim=1).float() / v_val.sum(dim=1).float().clamp(min=1.0)).clamp(0.0, 1.0)
        else:
            c_v = (obs_v.sum(dim=1).float() / float(vision_m.size(1))).clamp(0.0, 1.0)
        return text_valid, obs_l, is_unk, obs_a, obs_v, c_l, c_a, c_v

    def _run_bert(self, input_ids, attention_mask, token_type_ids):
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)
        if self.use_multilayer_bert:
            hs = out.hidden_states[-4:]
            w = F.softmax(self.bert_layer_weights, dim=0)
            return sum(w[i] * hs[i] for i in range(4))
        return out.last_hidden_state

    def _forward_single_branch(self, text_in, audio_in, vision_in, a_valid_mask=None, v_valid_mask=None):
        B = text_in.size(0)
        text_valid, obs_l, is_unk, obs_a, obs_v, c_l, c_a, c_v = self._compute_observable_masks(
            text_in, audio_in, vision_in, a_valid_mask, v_valid_mask
        )

        if self.use_norm:
            a_in = torch.clamp((audio_in - self.a_mean) / self.a_std, -10.0, 10.0) * obs_a.unsqueeze(-1).to(audio_in.dtype)
            v_in = torch.clamp((vision_in - self.v_mean) / self.v_std, -10.0, 10.0) * obs_v.unsqueeze(-1).to(vision_in.dtype)
        else:
            a_in, v_in = audio_in, vision_in

        input_ids = text_in[:, 0, :].long()
        attn_mask = text_in[:, 1, :].float()
        seg_ids = text_in[:, 2, :].long()
        if self.text_mask_mode == "mlm_mask":
            ids_use = torch.where(is_unk, torch.full_like(input_ids, 103), input_ids)
            bert_out = self._run_bert(ids_use, attn_mask, seg_ids)
            l_att, l_unk = text_valid, is_unk
        elif self.text_mask_mode == "obs_attn":
            bert_out = self._run_bert(input_ids, obs_l.float(), seg_ids)
            l_att, l_unk = obs_l, None
        else:
            bert_out = self._run_bert(input_ids, attn_mask, seg_ids)
            l_att, l_unk = text_valid, is_unk

        h_l = self.enc_l(bert_out, attend_mask=l_att, completeness=c_l, unk_mask=l_unk)
        h_a = self.enc_a(a_in, attend_mask=obs_a, completeness=c_a)
        h_v = self.enc_v(v_in, attend_mask=obs_v, completeness=c_v)
        comp = torch.stack([c_l, c_a, c_v], dim=1)
        raw_latents = [h_l, h_a, h_v]

        comp_feats = torch.stack([comp, 1.0 - comp, torch.log(comp + 0.05)], dim=-1)
        c_emb = self.comp_mlp(comp_feats)

        if self.use_cm_mlr:
            tokens, key_biases = [], []
            bias_scale = F.softplus(self.rec_key_bias_scale)
            for m_idx, hm in enumerate(raw_latents):
                tokens.append(hm + self.mod_type_emb[m_idx] + c_emb[:, m_idx:m_idx+1, :])
                key_biases.append(bias_scale * torch.log(comp[:, m_idx:m_idx+1] + 0.01).expand(B, self.K))
            x_rec = torch.cat(tokens, dim=1)
            kb_rec = torch.cat(key_biases, dim=1)
            for blk in self.rec_blocks:
                x_rec = blk(x_rec, key_bias=kb_rec)
            x_rec = self.rec_norm(x_rec)
            rec_chunks = x_rec.chunk(3, dim=1)
            alpha_keep = torch.sigmoid(self.rec_alpha_keep)
            hat_latents = [
                hm + (1.0 - alpha_keep * comp[:, m_idx].view(B, 1, 1)) * self.rec_delta_cross(rc) + 0.1 * self.rec_delta_refine(rc)
                for m_idx, (hm, rc) in enumerate(zip(raw_latents, rec_chunks))
            ]
        else:
            hat_latents = raw_latents

        u_list = [self.uni_pools[i](hat_latents[i]) for i in range(3)]
        uni_mu, uni_var = [], []
        for i in range(3):
            out_i = self.uni_heads[i](torch.cat([u_list[i], c_emb[:, i, :]], dim=-1))
            uni_mu.append(out_i[:, 0])
            uni_var.append((0.05 + F.softplus(out_i[:, 1])).clamp(0.05, 10.0))
        uni_mu = torch.stack(uni_mu, dim=1)
        uni_var = torch.stack(uni_var, dim=1)
        uni_logvar = torch.log(uni_var)

        if self.use_evidential:
            inv_temp = F.softplus(self.rel_temp).clamp(0.1, 5.0)
            rel_logits = inv_temp * (-uni_logvar) + self.rel_comp_bias.unsqueeze(0) * torch.log(comp + 0.05) + self.rel_prior.unsqueeze(0)
            pi = F.softmax(rel_logits, dim=-1)
        else:
            pi = F.softmax(torch.log(comp + 0.05), dim=-1)

        u_stack = torch.stack(u_list, dim=1)
        z_rel = (pi.unsqueeze(-1) * u_stack).sum(dim=1)
        y_cons = (pi * uni_mu).sum(dim=1, keepdim=True)

        if self.use_syn_fusion:
            fuse_tok = self.fuse_token.expand(B, -1, -1)
            seq = torch.cat([
                fuse_tok,
                hat_latents[0] + self.mod_type_emb[0],
                hat_latents[1] + self.mod_type_emb[1],
                hat_latents[2] + self.mod_type_emb[2],
            ], dim=1)
            f_scale = F.softplus(self.fuse_key_bias_scale)
            kb_f = torch.cat([
                torch.zeros(B, 1, device=seq.device, dtype=seq.dtype),
                f_scale * torch.log(pi[:, 0:1] + 1e-4).expand(B, self.K),
                f_scale * torch.log(pi[:, 1:2] + 1e-4).expand(B, self.K),
                f_scale * torch.log(pi[:, 2:3] + 1e-4).expand(B, self.K),
            ], dim=1)
            for blk in self.fuse_blocks:
                seq = blk(seq, key_bias=kb_f)
            z_fused = self.fuse_norm(seq[:, 0, :] + z_rel)
        else:
            z_fused = self.fuse_norm(z_rel)

        y_syn = self.syn_pred_head(z_fused)
        if self.use_cons_gate and self.use_evidential:
            g = torch.sigmoid(self.cons_gate(torch.cat([z_fused, pi, comp], dim=-1)))
            y_final = (1.0 - g) * y_syn + g * y_cons
        else:
            y_final = y_syn

        return {
            "sentiment_preds": y_final,
            "uni_mu": uni_mu,
            "uni_var": uni_var,
            "pi": pi,
            "comp": comp,
            "hat_latents": hat_latents,
            "z_fused": z_fused,
        }

    def forward(self, incomplete_input, complete_input=None, a_valid_mask=None, v_valid_mask=None):
        v_m, a_m, l_m = incomplete_input
        inc_out = self._forward_single_branch(l_m, a_m, v_m, a_valid_mask, v_valid_mask)
        if complete_input is not None:
            v_c, a_c, l_c = complete_input
            inc_out["comp_out"] = self._forward_single_branch(l_c, a_c, v_c, a_valid_mask, v_valid_mask)
        return inc_out


def beta_nll_loss(mu, var, target, beta=0.5):
    nll = 0.5 * ((target - mu).pow(2) / var + torch.log(var))
    return (var.detach().pow(beta) * nll).mean()


def ca_infonce_loss(z_stu: torch.Tensor, z_tea: torch.Tensor, y: torch.Tensor, label_std: float, tau: float = 0.15) -> torch.Tensor:
    """
    Complete-Anchored Affective InfoNCE (CA-InfoNCE):
    Pulls corrupted sample i toward its stop-grad complete anchor z_tea[i],
    while repelling sentiment-dissimilar utterances j weighted by |y_i - y_j| / label_std.
    """
    B = z_stu.size(0)
    if B < 4:
        return z_stu.new_tensor(0.0)
    zs = F.normalize(z_stu.float(), dim=-1)
    zt = F.normalize(z_tea.detach().float(), dim=-1)
    sim = torch.matmul(zs, zt.t()) / tau  # (B, B)
    y_f = y.view(-1).float()
    dist_y = (y_f.unsqueeze(1) - y_f.unsqueeze(0)).abs() / max(label_std, 0.1)  # (B, B)
    eye = torch.eye(B, device=z_stu.device, dtype=torch.bool)
    neg_w = (0.2 + dist_y).masked_fill(eye, 0.0)  # (B, B)
    # Numerically stable log-softmax with sentiment-weighted negative denominator
    max_s = sim.max(dim=1, keepdim=True).values.detach()
    exp_s = torch.exp(sim - max_s)
    pos = exp_s.diag()
    denom = pos + (exp_s * neg_w).sum(dim=1)
    loss = -torch.log((pos + 1e-8) / (denom + 1e-8)).mean()
    return loss


class CAREV4Loss(nn.Module):
    def __init__(self, cfg: dict, label_std: float = 1.0):
        super().__init__()
        self.label_std = max(float(label_std), 0.1)
        self.beta_l1 = 0.15 * self.label_std
        self.use_priv_distill = cfg.get("use_priv_distill", True)
        self.use_evidential = cfg.get("use_evidential", True)
        self.use_ca_nce = cfg.get("use_ca_nce", True)

        # Cleanly balanced relative to O(1) normalized task loss!
        self.w_comp_task = cfg.get("w_comp_task", 0.50)
        self.w_rec = cfg.get("w_rec", 0.18)
        self.w_distill = cfg.get("w_distill", 0.15)
        self.w_rel = cfg.get("w_rel", 0.12)
        self.w_ca_nce = cfg.get("w_ca_nce", 0.08)
        self.w_uni = cfg.get("w_uni", 0.15)
        self.w_rank = cfg.get("w_rank", 0.05)

    def _task(self, pred, y):
        return F.smooth_l1_loss(pred.view(-1), y.view(-1), beta=self.beta_l1) / self.label_std

    def forward(self, out: dict, y: torch.Tensor):
        y = y.view(-1).float()
        pred = out["sentiment_preds"].view(-1).float()
        total = self._task(pred, y)

        if self.use_evidential:
            mu = out["uni_mu"].float()
            var = out["uni_var"].float()
            y3 = y.unsqueeze(1).expand_as(mu)
            l_uni = beta_nll_loss(mu / self.label_std, var, y3 / self.label_std, beta=0.5) + \
                    0.5 * F.smooth_l1_loss(mu, y3, beta=self.beta_l1) / self.label_std
            total = total + self.w_uni * l_uni

            err = (mu.detach() - y3).abs() / self.label_std
            pi = out["pi"].float()
            l_rank = pred.new_tensor(0.0)
            cnt = 0
            for i in range(3):
                for j in range(3):
                    if i == j:
                        continue
                    vp = (err[:, i] + 0.05 < err[:, j]).float()
                    if vp.sum() > 0:
                        l_rank = l_rank + (F.relu(0.05 - (pi[:, i] - pi[:, j])) * vp).sum() / (vp.sum() + 1e-6)
                        cnt += 1
            if cnt > 0:
                total = total + self.w_rank * (l_rank / cnt)

        if self.use_priv_distill and ("comp_out" in out):
            co = out["comp_out"]
            l_comp = self._task(co["sentiment_preds"].view(-1).float(), y)
            if self.use_evidential:
                mu_c, var_c = co["uni_mu"].float(), co["uni_var"].float()
                y3 = y.unsqueeze(1).expand_as(mu_c)
                l_comp = l_comp + 0.25 * (beta_nll_loss(mu_c / self.label_std, var_c, y3 / self.label_std, beta=0.5) +
                                          0.5 * F.smooth_l1_loss(mu_c, y3, beta=self.beta_l1) / self.label_std)
            total = total + self.w_comp_task * l_comp

            comp_ratio = out["comp"].float()
            l_rec = pred.new_tensor(0.0)
            for m_idx in range(3):
                hs = out["hat_latents"][m_idx].float()
                ht = co["hat_latents"][m_idx].detach().float()
                wm = (0.5 + (1.0 - comp_ratio[:, m_idx])).view(-1, 1)
                cos_d = (1.0 - F.cosine_similarity(hs, ht, dim=-1)) * wm
                sl1 = F.smooth_l1_loss(F.layer_norm(hs, (hs.size(-1),)), F.layer_norm(ht, (ht.size(-1),)), reduction="none", beta=0.5).mean(dim=-1) * wm
                l_rec = l_rec + (cos_d.mean() + sl1.mean()) / 3.0
            total = total + self.w_rec * l_rec

            zs, zt = out["z_fused"].float(), co["z_fused"].detach().float()
            l_dist = (1.0 - F.cosine_similarity(zs, zt, dim=-1)).mean() + \
                     F.smooth_l1_loss(pred, co["sentiment_preds"].detach().view(-1).float(), beta=self.beta_l1) / self.label_std
            total = total + self.w_distill * l_dist

            zsu, ztu = F.normalize(zs, dim=-1), F.normalize(zt, dim=-1)
            l_rel = F.mse_loss(torch.matmul(zsu, zsu.t()), torch.matmul(ztu, ztu.t()))
            total = total + self.w_rel * l_rel

            if self.use_ca_nce:
                total = total + self.w_ca_nce * ca_infonce_loss(zs, zt, y, self.label_std, tau=0.15)

        return total


class FastTrainDataset(Dataset):
    def __init__(self, split_dict, base_seed: int, whole_drop_prob: float = 0.08):
        self.text = split_dict["text"]
        self.vision = split_dict["vision"]
        self.audio = split_dict["audio"]
        self.labels = split_dict["labels"]
        self.base_seed = base_seed
        self.whole_drop_prob = whole_drop_prob

        Ta, Tv = self.audio.shape[1], self.vision.shape[1]
        self.audio_valid_mask = (np.arange(Ta)[None, :] < split_dict["audio_lengths"].reshape(-1, 1)).astype(np.float32)
        self.vision_valid_mask = (np.arange(Tv)[None, :] < split_dict["vision_lengths"].reshape(-1, 1)).astype(np.float32)
        self.text_valid_mask = self.text[:, 1, :].astype(np.float32)
        has_zero = (self.text_valid_mask == 0).any(axis=1)
        self.text_len = np.where(has_zero, np.argmin(self.text_valid_mask, axis=1), self.text.shape[2])
        self.resample(0)

    def resample(self, epoch: int):
        N = len(self.labels)
        rng = np.random.RandomState(self.base_seed * 10007 + epoch * 31 + 7)
        # Official LNLN distribution (50% clean + 50% U(0,1)) + mild whole-modality drop (8%)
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
            "labels": {"M": torch.tensor([self.labels[idx]], dtype=torch.float32)},
        }


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.985):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: nn.Module):
        d = self.decay
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(d).add_(v.detach(), alpha=1.0 - d)
            else:
                self.shadow[k].copy_(v)

    def copy_to(self, model: nn.Module):
        model.load_state_dict(self.shadow, strict=True)


def compute_robust_train_stats(arr: np.ndarray, lengths: np.ndarray):
    N, T, D = arr.shape
    step = max(1, N // 3000)
    sub_arr, sub_len = arr[::step], lengths[::step]
    mask = np.arange(T)[None, :] < sub_len.reshape(-1, 1)
    valid = sub_arr[mask]
    lo, hi = np.percentile(valid, 0.5, axis=0), np.percentile(valid, 99.5, axis=0)
    clipped = np.clip(valid, lo, hi)
    med = np.median(clipped, axis=0).astype(np.float32)
    iqr_std = ((np.percentile(clipped, 75, axis=0) - np.percentile(clipped, 25, axis=0)) / 1.349).astype(np.float32)
    emp_std = clipped.std(axis=0).astype(np.float32)
    std = np.maximum(np.where(iqr_std > 1e-4, iqr_std, emp_std), 1e-3).astype(np.float32)
    return med, std


def build_llrd_optimizer(model, lr_bert: float, lr_head: float, weight_decay: float, llrd: float = 0.88):
    no_decay = ("bias", "LayerNorm.weight", "norm")
    param_groups = {}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        wd = 0.0 if any(nd in n for nd in no_decay) else weight_decay
        if n.startswith("bert."):
            if "embeddings" in n:
                layer_id = 0
            elif "encoder.layer." in n:
                layer_id = int(n.split("encoder.layer.")[1].split(".")[0]) + 1
            else:
                layer_id = 12
            lr = lr_bert * (llrd ** (12 - layer_id))
        else:
            lr = lr_head
        key = (round(lr, 10), wd)
        param_groups.setdefault(key, []).append(p)
    return torch.optim.AdamW([{"params": ps, "lr": lr, "weight_decay": wd} for (lr, wd), ps in param_groups.items()])


PRESETS = {
    "v4_raw_llrd": {
        "text_mask_mode": "raw", "use_input_norm": True, "use_multilayer_bert": True,
        "use_masked_moments": True, "use_cm_mlr": True, "use_priv_distill": True,
        "use_evidential": True, "use_syn_fusion": True, "use_cons_gate": True,
        "use_ca_nce": True, "whole_drop_prob": 0.08, "ema_decay": 0.985, "llrd": 0.88,
    },
    "v4_mlm_llrd": {
        "text_mask_mode": "mlm_mask", "use_input_norm": True, "use_multilayer_bert": True,
        "use_masked_moments": True, "use_cm_mlr": True, "use_priv_distill": True,
        "use_evidential": True, "use_syn_fusion": True, "use_cons_gate": True,
        "use_ca_nce": True, "whole_drop_prob": 0.08, "ema_decay": 0.985, "llrd": 0.88,
    },
    # Ablations of v4_raw_llrd (single locked flagship!)
    "abl_no_norm": {
        "text_mask_mode": "raw", "use_input_norm": False, "use_multilayer_bert": True,
        "use_masked_moments": True, "use_cm_mlr": True, "use_priv_distill": True,
        "use_evidential": True, "use_syn_fusion": True, "use_cons_gate": True,
        "use_ca_nce": True, "whole_drop_prob": 0.08, "ema_decay": 0.985, "llrd": 0.88,
    },
    "abl_no_moments": {
        "text_mask_mode": "raw", "use_input_norm": True, "use_multilayer_bert": True,
        "use_masked_moments": False, "use_cm_mlr": True, "use_priv_distill": True,
        "use_evidential": True, "use_syn_fusion": True, "use_cons_gate": True,
        "use_ca_nce": True, "whole_drop_prob": 0.08, "ema_decay": 0.985, "llrd": 0.88,
    },
    "abl_no_cm_mlr": {
        "text_mask_mode": "raw", "use_input_norm": True, "use_multilayer_bert": True,
        "use_masked_moments": True, "use_cm_mlr": False, "use_priv_distill": True,
        "use_evidential": True, "use_syn_fusion": True, "use_cons_gate": True,
        "use_ca_nce": True, "whole_drop_prob": 0.08, "ema_decay": 0.985, "llrd": 0.88,
    },
    "abl_no_distill": {
        "text_mask_mode": "raw", "use_input_norm": True, "use_multilayer_bert": True,
        "use_masked_moments": True, "use_cm_mlr": True, "use_priv_distill": False,
        "use_evidential": True, "use_syn_fusion": True, "use_cons_gate": True,
        "use_ca_nce": False, "whole_drop_prob": 0.08, "ema_decay": 0.985, "llrd": 0.88,
    },
    "abl_no_ca_nce": {
        "text_mask_mode": "raw", "use_input_norm": True, "use_multilayer_bert": True,
        "use_masked_moments": True, "use_cm_mlr": True, "use_priv_distill": True,
        "use_evidential": True, "use_syn_fusion": True, "use_cons_gate": True,
        "use_ca_nce": False, "whole_drop_prob": 0.08, "ema_decay": 0.985, "llrd": 0.88,
    },
    "abl_no_evidential": {
        "text_mask_mode": "raw", "use_input_norm": True, "use_multilayer_bert": True,
        "use_masked_moments": True, "use_cm_mlr": True, "use_priv_distill": True,
        "use_evidential": False, "use_syn_fusion": True, "use_cons_gate": False,
        "use_ca_nce": True, "whole_drop_prob": 0.08, "ema_decay": 0.985, "llrd": 0.88,
    },
    "abl_no_syn": {
        "text_mask_mode": "raw", "use_input_norm": True, "use_multilayer_bert": True,
        "use_masked_moments": True, "use_cm_mlr": True, "use_priv_distill": True,
        "use_evidential": True, "use_syn_fusion": False, "use_cons_gate": False,
        "use_ca_nce": True, "whole_drop_prob": 0.08, "ema_decay": 0.985, "llrd": 0.88,
    },
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--preset", type=str, default="v4_raw_llrd", choices=list(PRESETS.keys()))
    p.add_argument("--dataset", type=str, required=True, choices=["mosi", "sims", "mosei"])
    p.add_argument("--seed", type=int, default=1111)
    p.add_argument("--epochs", type=int, default=0)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr_bert", type=float, default=2.5e-5)
    p.add_argument("--lr_head", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=1e-2)
    p.add_argument("--out", type=str, required=True)
    args = p.parse_args()

    t0 = time.time()
    setup_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta = DATASET_META[args.dataset]
    cfg = {
        "bert_pretrained": meta["bert_pretrained"],
        "input_length": meta["input_length"],
        "input_dims": meta["input_dims"],
        "hidden_dim": 128, "num_tokens": 8, "heads": 4, "dropout": 0.15,
        "rec_depth": 2, "fuse_depth": 2,
    }
    cfg.update(PRESETS[args.preset])

    cache = RawSplitCache(args.dataset)
    a_mean, a_std = compute_robust_train_stats(cache.splits["train"]["audio"], cache.splits["train"]["audio_lengths"])
    v_mean, v_std = compute_robust_train_stats(cache.splits["train"]["vision"], cache.splits["train"]["vision_lengths"])
    label_std = float(np.std(cache.splits["train"]["labels"]))

    train_ds = FastTrainDataset(cache.splits["train"], base_seed=args.seed, whole_drop_prob=cfg["whole_drop_prob"])
    val_loaders = build_val_loaders(cache, batch_size=args.batch_size, mask_seed=args.seed)

    model = CAREV4(cfg).to(device)
    model.set_input_stats(a_mean, a_std, v_mean, v_std)
    loss_fn = CAREV4Loss(cfg, label_std=label_std)
    optimizer = build_llrd_optimizer(model, args.lr_bert, args.lr_head, args.weight_decay, llrd=cfg["llrd"])
    ema = ModelEMA(model, decay=cfg["ema_decay"]) if cfg["ema_decay"] > 0.0 else None

    total_epochs = args.epochs if args.epochs > 0 else (10 if args.dataset == "mosei" else 50)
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
            am, vm = batch["audio_valid_mask"].to(device), batch["vision_valid_mask"].to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = m(inc, complete_input=None, a_valid_mask=am, v_valid_mask=vm)
            return out["sentiment_preds"].float()
        return predict_fn

    best_val_mae = float("inf")
    best_val_ep, best_val_metrics, best_state = -1, None, None
    use_comp = cfg["use_priv_distill"]

    for ep in range(1, total_epochs + 1):
        train_ds.resample(ep)
        loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
        model.train()
        tot_loss, nb = 0.0, 0
        for data in loader:
            inc = (data["vision_m"].to(device), data["audio_m"].to(device), data["text_m"].to(device))
            comp = (data["vision"].to(device), data["audio"].to(device), data["text"].to(device)) if use_comp else None
            am, vm = data["audio_valid_mask"].to(device), data["vision_valid_mask"].to(device)
            y = data["labels"]["M"].to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(inc, complete_input=comp, a_valid_mask=am, v_valid_mask=vm)
                loss = loss_fn(out, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if ema is not None:
                ema.update(model)
            tot_loss += float(loss.item())
            nb += 1
        scheduler.step()

        model.eval()
        val_avg, _ = evaluate_val_avg(make_predict_fn(model), val_loaders, args.dataset)
        if val_avg["MAE"] < best_val_mae:
            best_val_mae, best_val_ep, best_val_metrics = val_avg["MAE"], ep, val_avg
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}

        if ema is not None and ep >= max(2, total_epochs // 8):
            raw_bk = {k: v.detach().clone() for k, v in model.state_dict().items()}
            ema.copy_to(model)
            model.eval()
            val_ema, _ = evaluate_val_avg(make_predict_fn(model), val_loaders, args.dataset)
            if val_ema["MAE"] < best_val_mae:
                best_val_mae, best_val_ep, best_val_metrics = val_ema["MAE"], ep, val_ema
                best_state = {k: v.cpu() for k, v in model.state_dict().items()}
            model.load_state_dict(raw_bk)

        if ep % 5 == 0 or ep == 1 or ep == total_epochs:
            print(f"[CAREv4:{args.preset} {args.dataset} s{args.seed}] ep={ep}/{total_epochs} tr={tot_loss/nb:.4f} val_MAE={val_avg['MAE']:.4f} val_Corr={val_avg['Corr']:.4f} best={best_val_mae:.4f}@ep{best_val_ep} elapsed={time.time()-t0:.1f}s", flush=True)

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    test_res = evaluate_all_protocols(make_predict_fn(model), cache, args.dataset, mask_seed=args.seed, batch_size=args.batch_size)
    total_time = time.time() - t0
    n_total = sum(p.numel() for p in model.parameters())
    n_non_bert = sum(p.numel() for n, p in model.named_parameters() if not n.startswith("bert."))

    payload = {
        "method": f"CAREv4_{args.preset}",
        "preset": args.preset,
        "dataset": args.dataset,
        "seed": args.seed,
        "epochs": total_epochs,
        "cfg": cfg,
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
    print(f"=== DONE CAREv4:{args.preset} {args.dataset} s{args.seed} ({total_time:.1f}s, nonBERT={n_non_bert/1e6:.2f}M) | Val={best_val_metrics} | ProtoA={test_res['proto_A_avg']} | ProtoB={test_res['proto_B_avg']} | ProtoC={test_res['proto_C_noisy']} ===", flush=True)


if __name__ == "__main__":
    main()
