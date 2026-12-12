"""
CARE-MSA v3: Coherent Affective Recovery & Reliability-Calibrated Fusion
for Missing-Modality Multimodal Sentiment Analysis.

Unified, single-hyperparameter, first-principles architecture:
  1. Train-split robust standardization (cures CH-SIMS 2.76e7 OpenFace outlier explosion)
  2. Multi-Layer Weighted BERT (last 4 layers) + Direct [CLS]+ObsMean Anchor
     + Observable Mask-Aware Text Encoding (`raw` | `obs_attn` | `mlm_mask`)
  3. Mask-Aware Perceiver Bottleneck Encoders with Zero-Param Sinusoidal PosEnc
     + Sampling-Invariant Masked Temporal Moment Token ([mean_obs, std_obs, max_obs])
  4. Joint Cross-Modal Masked Latent Recovery (CM-MLR) conditioned on observable completeness c_m
  5. Unified Single-Stage Privileged Complete-to-Incomplete Distillation
     (missingness-weighted local cosine+SL1 + fused distillation + affective relational geometry)
  6. Scale-Safe Heteroscedastic beta-NLL Unimodal Reliability (ICLR'22 beta=0.5, var >= 0.05)
     + True Calibrated MIR Ranking + Reliability-Biased Synergistic Fusion & Precision Consensus Gate
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BertModel


def build_sinusoidal_pos_emb(max_len: int, dim: int) -> torch.Tensor:
    pe = torch.zeros(max_len, dim)
    position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / dim))
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe.unsqueeze(0)  # (1, max_len, dim)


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
    """
    Compresses variable-length (potentially heavily missing) sequence (B, T, D_in)
    into K coherent affective latent tokens (B, K, D).
    Upgrades in v3:
      - Zero-parameter sinusoidal positional encoding (eliminates 64K-param overfitting on T=500)
      - Sampling-invariant masked temporal moment anchor ([mean_obs, std_obs, max_obs]) for A/V
      - Direct [CLS] + Observed-Mean semantic anchor for Text
    """
    def __init__(self, input_dim: int, hidden_dim: int, max_len: int, num_tokens: int = 8,
                 heads: int = 4, dropout: float = 0.15, is_text: bool = False,
                 use_masked_moments: bool = True, use_cls_anchor: bool = True):
        super().__init__()
        self.is_text = is_text
        self.hidden_dim = hidden_dim
        self.num_tokens = num_tokens
        self.use_masked_moments = use_masked_moments and (not is_text)
        self.use_cls_anchor = use_cls_anchor and is_text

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
                # Maps dropout-invariant [mean_obs, std_obs, max_obs] (3 * input_dim) -> hidden_dim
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
            if self.use_cls_anchor:
                self.cls_anchor_proj = nn.Sequential(
                    nn.Linear(input_dim * 2, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                )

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
        # x: (B, T, D_in), mask: (B, T) bool
        mf = mask.unsqueeze(-1).float()  # (B, T, 1)
        cnt = mf.sum(dim=1).clamp(min=1.0)  # (B, 1)
        x_f = x.float()
        mean = (x_f * mf).sum(dim=1) / cnt
        var = (((x_f - mean.unsqueeze(1)).pow(2)) * mf).sum(dim=1) / cnt
        std = torch.sqrt(var.clamp(min=1e-6))
        # Safe masked max
        x_for_max = x_f.masked_fill(~mask.unsqueeze(-1), -1e4)
        mx = x_for_max.max(dim=1).values
        has_any = (mask.sum(dim=1, keepdim=True) > 0).float()
        mx = mx * has_any
        stats = torch.cat([mean, std, mx], dim=-1).to(x.dtype)
        return self.moment_mlp(stats)  # (B, D)

    def forward(self, x, attend_mask, completeness, unk_mask=None, obs_text_mask=None):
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
            if self.use_cls_anchor:
                cls_vec = x[:, 0, :]  # (B, 768)
                om = obs_text_mask if obs_text_mask is not None else attend_mask
                omf = om.unsqueeze(-1).to(x.dtype)
                obs_mean = (x * omf).sum(dim=1) / omf.sum(dim=1).clamp(min=1.0)
                anchor = self.cls_anchor_proj(torch.cat([cls_vec, obs_mean], dim=-1))

        h = h + self.sin_pos[:, :T, :].to(h.dtype)

        q = self.latents.expand(B, -1, -1)
        key_padding_mask = ~attend_mask
        q = q + self.cross_attn(self.q_norm(q), self.kv_norm(h), self.kv_norm(h), key_padding_mask=key_padding_mask)
        q = q + self.cross_ffn(self.cross_ffn_norm(q))
        if anchor is not None:
            # Inject dropout-invariant global anchor into token 0 (and softly across tokens)
            q = q + 0.5 * anchor.unsqueeze(1)
        q = self.self_block(q)

        is_present = (completeness > 1e-4).view(B, 1, 1).to(q.dtype)
        absent = self.absent_tokens.expand(B, -1, -1)
        return is_present * q + (1.0 - is_present) * absent


class AttentionPool(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(dim, dim // 2), nn.Tanh(), nn.Linear(dim // 2, 1))

    def forward(self, x):
        w = F.softmax(self.score(x), dim=1)
        return (x * w).sum(dim=1)


class CAREMSA(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = cfg
        D = cfg.get("hidden_dim", 128)
        K = cfg.get("num_tokens", 8)
        heads = cfg.get("heads", 4)
        dropout = cfg.get("dropout", 0.2)
        self.D = D
        self.K = K

        self.use_norm = cfg.get("use_input_norm", True)
        self.text_mask_mode = cfg.get("text_mask_mode", "raw")
        self.use_multilayer_bert = cfg.get("use_multilayer_bert", True)
        self.use_masked_moments = cfg.get("use_masked_moments", True)
        self.use_cls_anchor = cfg.get("use_cls_anchor", True)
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
            self.bert_layer_weights = nn.Parameter(torch.tensor([0.1, 0.2, 0.3, 0.4]))

        self.enc_l = MaskAwarePerceiverEncoder(
            dim_l, D, len_l, num_tokens=K, heads=heads, dropout=dropout,
            is_text=True, use_masked_moments=False, use_cls_anchor=self.use_cls_anchor
        )
        self.enc_a = MaskAwarePerceiverEncoder(
            dim_a, D, len_a, num_tokens=K, heads=heads, dropout=dropout,
            is_text=False, use_masked_moments=self.use_masked_moments, use_cls_anchor=False
        )
        self.enc_v = MaskAwarePerceiverEncoder(
            dim_v, D, len_v, num_tokens=K, heads=heads, dropout=dropout,
            is_text=False, use_masked_moments=self.use_masked_moments, use_cls_anchor=False
        )

        self.comp_mlp = nn.Sequential(
            nn.Linear(3, D // 2),
            nn.GELU(),
            nn.Linear(D // 2, D),
        )
        self.mod_type_emb = nn.Parameter(torch.zeros(3, 1, D))
        nn.init.normal_(self.mod_type_emb, std=0.02)

        if self.use_cm_mlr:
            rec_depth = cfg.get("rec_depth", 2)
            self.rec_blocks = nn.ModuleList([
                TransformerBlock(D, heads=heads, mlp_ratio=2.0, dropout=dropout)
                for _ in range(rec_depth)
            ])
            self.rec_norm = nn.LayerNorm(D)
            self.rec_delta_cross = nn.Linear(D, D)
            self.rec_delta_refine = nn.Linear(D, D)
            self.rec_key_bias_scale = nn.Parameter(torch.tensor(0.5))
            self.rec_alpha_keep = nn.Parameter(torch.tensor(0.7))

        self.uni_pools = nn.ModuleList([AttentionPool(D) for _ in range(3)])
        self.uni_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(D * 2, D),
                nn.LayerNorm(D),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(D, 2),  # [mu_m, raw_var_m]
            ) for _ in range(3)
        ])
        self.rel_temp = nn.Parameter(torch.tensor(1.0))
        self.rel_comp_bias = nn.Parameter(torch.tensor([0.5, 0.5, 0.5]))
        self.rel_prior = nn.Parameter(torch.tensor([0.2, 0.0, 0.0]))

        self.fuse_token = nn.Parameter(torch.zeros(1, 1, D))
        nn.init.normal_(self.fuse_token, std=0.02)
        if self.use_syn_fusion:
            fuse_depth = cfg.get("fuse_depth", 2)
            self.fuse_blocks = nn.ModuleList([
                TransformerBlock(D, heads=heads, mlp_ratio=2.0, dropout=dropout)
                for _ in range(fuse_depth)
            ])
            self.fuse_key_bias_scale = nn.Parameter(torch.tensor(0.5))
        self.fuse_norm = nn.LayerNorm(D)
        self.syn_pred_head = nn.Sequential(
            nn.Linear(D, D // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(D // 2, 1),
        )
        self.cons_gate = nn.Sequential(
            nn.Linear(D + 6, D // 2),
            nn.GELU(),
            nn.Linear(D // 2, 1),
        )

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
            hs = out.hidden_states[-4:]  # tuple of 4 tensors (B, T, 768)
            w = F.softmax(self.bert_layer_weights, dim=0)
            return sum(w[i] * hs[i] for i in range(4))
        return out.last_hidden_state

    def _encode_text_bert(self, text_m, text_valid, obs_l, is_unk):
        input_ids = text_m[:, 0, :].long()
        attn_mask = text_m[:, 1, :].float()
        seg_ids = text_m[:, 2, :].long()

        if self.text_mask_mode == "raw":
            bert_out = self._run_bert(input_ids, attn_mask, seg_ids)
            return bert_out, text_valid, obs_l, is_unk
        elif self.text_mask_mode == "obs_attn":
            bert_out = self._run_bert(input_ids, obs_l.float(), seg_ids)
            return bert_out, obs_l, obs_l, None
        elif self.text_mask_mode == "mlm_mask":
            ids_mlm = torch.where(is_unk, torch.full_like(input_ids, 103), input_ids)
            bert_out = self._run_bert(ids_mlm, attn_mask, seg_ids)
            return bert_out, text_valid, obs_l, is_unk
        else:
            raise ValueError(f"Unknown text_mask_mode: {self.text_mask_mode}")

    def _encode_modalities(self, text_m, audio_m, vision_m, a_valid_mask=None, v_valid_mask=None):
        text_valid, obs_l, is_unk, obs_a, obs_v, c_l, c_a, c_v = self._compute_observable_masks(
            text_m, audio_m, vision_m, a_valid_mask, v_valid_mask
        )

        if self.use_norm:
            a_in = torch.clamp((audio_m - self.a_mean) / self.a_std, -10.0, 10.0) * obs_a.unsqueeze(-1).to(audio_m.dtype)
            v_in = torch.clamp((vision_m - self.v_mean) / self.v_std, -10.0, 10.0) * obs_v.unsqueeze(-1).to(vision_m.dtype)
        else:
            a_in, v_in = audio_m, vision_m

        bert_out, l_attend_mask, l_obs_mask, l_unk = self._encode_text_bert(text_m, text_valid, obs_l, is_unk)
        h_l = self.enc_l(bert_out, attend_mask=l_attend_mask, completeness=c_l, unk_mask=l_unk, obs_text_mask=l_obs_mask)
        h_a = self.enc_a(a_in, attend_mask=obs_a, completeness=c_a)
        h_v = self.enc_v(v_in, attend_mask=obs_v, completeness=c_v)
        return h_l, h_a, h_v, torch.stack([c_l, c_a, c_v], dim=1)

    def _forward_single_branch(self, text_in, audio_in, vision_in, a_valid_mask=None, v_valid_mask=None):
        B = text_in.size(0)
        h_l, h_a, h_v, comp = self._encode_modalities(text_in, audio_in, vision_in, a_valid_mask, v_valid_mask)
        raw_latents = [h_l, h_a, h_v]

        comp_feats = torch.stack([comp, 1.0 - comp, torch.log(comp + 0.05)], dim=-1)
        c_emb = self.comp_mlp(comp_feats)

        # Cross-Modal Masked Latent Recovery (CM-MLR)
        if self.use_cm_mlr:
            tokens, key_biases = [], []
            bias_scale = F.softplus(self.rec_key_bias_scale)
            for m_idx, hm in enumerate(raw_latents):
                tok = hm + self.mod_type_emb[m_idx] + c_emb[:, m_idx:m_idx+1, :]
                tokens.append(tok)
                kb = bias_scale * torch.log(comp[:, m_idx:m_idx+1] + 0.05).expand(B, self.K)
                key_biases.append(kb)
            x_rec = torch.cat(tokens, dim=1)
            kb_rec = torch.cat(key_biases, dim=1)
            for blk in self.rec_blocks:
                x_rec = blk(x_rec, key_bias=kb_rec)
            x_rec = self.rec_norm(x_rec)
            rec_chunks = x_rec.chunk(3, dim=1)
            alpha_keep = torch.sigmoid(self.rec_alpha_keep)
            hat_latents = []
            for m_idx, (hm, rc) in enumerate(zip(raw_latents, rec_chunks)):
                cm = comp[:, m_idx].view(B, 1, 1)
                hat_m = hm + (1.0 - alpha_keep * cm) * self.rec_delta_cross(rc) + 0.1 * self.rec_delta_refine(rc)
                hat_latents.append(hat_m)
        else:
            hat_latents = raw_latents

        # Scale-safe heteroscedastic variance: var_m = 0.05 + softplus(raw_var_m) in [0.05, 10.0]
        u_list = [self.uni_pools[i](hat_latents[i]) for i in range(3)]
        uni_mu, uni_var = [], []
        for i in range(3):
            head_in = torch.cat([u_list[i], c_emb[:, i, :]], dim=-1)
            out_i = self.uni_heads[i](head_in)
            uni_mu.append(out_i[:, 0])
            uni_var.append((0.05 + F.softplus(out_i[:, 1])).clamp(0.05, 10.0))
        uni_mu = torch.stack(uni_mu, dim=1)    # (B, 3)
        uni_var = torch.stack(uni_var, dim=1)  # (B, 3)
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
            z_syn = seq[:, 0, :]
            z_fused = self.fuse_norm(z_syn + z_rel)
        else:
            z_fused = self.fuse_norm(z_rel)

        y_syn = self.syn_pred_head(z_fused)
        if self.use_cons_gate and self.use_evidential:
            gate_in = torch.cat([z_fused, pi, comp], dim=-1)
            g = torch.sigmoid(self.cons_gate(gate_in))
            y_final = (1.0 - g) * y_syn + g * y_cons
        else:
            y_final = y_syn

        return {
            "sentiment_preds": y_final,
            "y_syn": y_syn,
            "y_cons": y_cons,
            "uni_mu": uni_mu,
            "uni_var": uni_var,
            "uni_logvar": uni_logvar,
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
            comp_out = self._forward_single_branch(l_c, a_c, v_c, a_valid_mask, v_valid_mask)
            inc_out["comp_out"] = comp_out
        return inc_out


def pearson_corr_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    p = pred.view(-1).float()
    t = target.view(-1).float()
    if p.numel() < 4:
        return p.new_tensor(0.0)
    pm = p - p.mean()
    tm = t - t.mean()
    denom = torch.sqrt(pm.pow(2).sum().clamp(min=1e-6) * tm.pow(2).sum().clamp(min=1e-6))
    corr = (pm * tm).sum() / denom
    return 1.0 - corr


def beta_nll_loss(mu: torch.Tensor, var: torch.Tensor, target: torch.Tensor, beta: float = 0.5) -> torch.Tensor:
    """Seitzer et al. (ICLR 2022) beta-NLL: prevents low-residual variance collapse and gradient explosion."""
    nll = 0.5 * ((target - mu).pow(2) / var + torch.log(var))
    weight = var.detach().pow(beta)
    return (weight * nll).mean()


class CARELoss(nn.Module):
    def __init__(self, cfg: dict, label_std: float = 1.0):
        super().__init__()
        self.label_std = max(float(label_std), 0.1)
        self.beta_l1 = 0.15 * self.label_std  # Scale-invariant SmoothL1 threshold!
        self.use_corr = cfg.get("use_corr_loss", True)
        self.w_corr = cfg.get("w_corr", 0.10)
        self.w_comp_task = cfg.get("w_comp_task", 0.50)
        self.w_rec = cfg.get("w_rec", 0.30)
        self.w_distill = cfg.get("w_distill", 0.25)
        self.w_rel = cfg.get("w_rel", 0.20)
        self.w_uni = cfg.get("w_uni", 0.25)
        self.w_rank = cfg.get("w_rank", 0.10)
        self.use_priv_distill = cfg.get("use_priv_distill", True)
        self.use_evidential = cfg.get("use_evidential", True)

    def _task_loss(self, pred, y):
        # Normalize by label_std so task loss is O(1) across MOSI, MOSEI, and CH-SIMS!
        l = F.smooth_l1_loss(pred.view(-1), y.view(-1), beta=self.beta_l1) / self.label_std
        if self.use_corr:
            l = l + self.w_corr * pearson_corr_loss(pred, y)
        return l

    def forward(self, out: dict, y: torch.Tensor):
        y = y.view(-1).float()
        pred = out["sentiment_preds"].view(-1).float()
        l_task = self._task_loss(pred, y)
        total = l_task
        logs = {"l_task": float(l_task.item())}

        if self.use_evidential:
            mu = out["uni_mu"].float()
            var = out["uni_var"].float()
            y3 = y.unsqueeze(1).expand_as(mu)
            # Compute beta-NLL in label-normalized units so variance floor 0.05 is identically calibrated across datasets!
            l_uni = beta_nll_loss(mu / self.label_std, var, y3 / self.label_std, beta=0.5) + \
                    0.5 * F.smooth_l1_loss(mu, y3, beta=self.beta_l1) / self.label_std
            total = total + self.w_uni * l_uni
            logs["l_uni"] = float(l_uni.item())

            err = (mu.detach() - y3).abs() / self.label_std
            pi = out["pi"].float()
            l_rank = pred.new_tensor(0.0)
            count = 0
            for i in range(3):
                for j in range(3):
                    if i == j:
                        continue
                    valid_pair = (err[:, i] + 0.05 < err[:, j]).float()
                    if valid_pair.sum() > 0:
                        pair_loss = F.relu(0.05 - (pi[:, i] - pi[:, j])) * valid_pair
                        l_rank = l_rank + pair_loss.sum() / (valid_pair.sum() + 1e-6)
                        count += 1
            if count > 0:
                l_rank = l_rank / count
            total = total + self.w_rank * l_rank
            logs["l_rank"] = float(l_rank.item())

        if self.use_priv_distill and ("comp_out" in out):
            co = out["comp_out"]
            l_comp_task = self._task_loss(co["sentiment_preds"].view(-1).float(), y)
            if self.use_evidential:
                mu_c = co["uni_mu"].float()
                var_c = co["uni_var"].float()
                y3 = y.unsqueeze(1).expand_as(mu_c)
                l_comp_task = l_comp_task + 0.30 * (
                    beta_nll_loss(mu_c / self.label_std, var_c, y3 / self.label_std, beta=0.5) +
                    0.5 * F.smooth_l1_loss(mu_c, y3, beta=self.beta_l1) / self.label_std
                )
            total = total + self.w_comp_task * l_comp_task
            logs["l_comp"] = float(l_comp_task.item())

            comp_ratio = out["comp"].float()
            l_rec = pred.new_tensor(0.0)
            for m_idx in range(3):
                h_stu = out["hat_latents"][m_idx].float()
                h_tea = co["hat_latents"][m_idx].detach().float()
                w_m = (0.5 + (1.0 - comp_ratio[:, m_idx])).view(-1, 1)
                cos_d = (1.0 - F.cosine_similarity(h_stu, h_tea, dim=-1)) * w_m
                h_stu_n = F.layer_norm(h_stu, (h_stu.size(-1),))
                h_tea_n = F.layer_norm(h_tea, (h_tea.size(-1),))
                sl1 = F.smooth_l1_loss(h_stu_n, h_tea_n, reduction="none", beta=0.5).mean(dim=-1) * w_m
                l_rec = l_rec + (cos_d.mean() + sl1.mean()) / 3.0
            total = total + self.w_rec * l_rec
            logs["l_rec"] = float(l_rec.item())

            z_stu = out["z_fused"].float()
            z_tea = co["z_fused"].detach().float()
            l_distill = (1.0 - F.cosine_similarity(z_stu, z_tea, dim=-1)).mean() + \
                        F.smooth_l1_loss(pred, co["sentiment_preds"].detach().view(-1).float(), beta=self.beta_l1) / self.label_std
            total = total + self.w_distill * l_distill
            logs["l_distill"] = float(l_distill.item())

            z_stu_u = F.normalize(z_stu, dim=-1)
            z_tea_u = F.normalize(z_tea, dim=-1)
            s_stu = torch.matmul(z_stu_u, z_stu_u.t())
            s_tea = torch.matmul(z_tea_u, z_tea_u.t())
            l_rel = F.mse_loss(s_stu, s_tea)
            total = total + self.w_rel * l_rel
            logs["l_rel"] = float(l_rel.item())

        logs["loss"] = float(total.item())
        return total, logs
