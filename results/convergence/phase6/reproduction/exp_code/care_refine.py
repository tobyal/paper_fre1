"""
Phase 4B Controlled Architecture Refinement wrapper around `CAREMSA_Converge` (`exp_code/care_converge.py`).

Adds ONLY the surgical `uncertainty_source` toggle ("post_recovery" | "pre_recovery"):
  - "post_recovery" (F01, F02): delegates bit-exactly to `CAREMSA_Converge._forward_single_branch`.
  - "pre_recovery"  (F03): computes modality-isolated reliability (uni_mu, uni_var, pi, y_cons) from
    pre-recovery `raw_latents` via `u_rel = [uni_pools[i](raw_latents[i])]`, while keeping cross-modal
    recovery on `raw_latents -> hat_latents` and post-recovery fusion via
    `u_fuse = [uni_pools[i](hat_latents[i])]`, `z_rel = weighted_sum(u_fuse, pi)`, SynergyFusion,
    and local reconstruction on `hat_latents`.

Adds ZERO new learnable parameters, preserving bit-exact shared-layer initialization parity with C111/F01/F02.
"""
import sys
sys.path.insert(0, "/mnt/sda/ubuntu/lkx/papers/paper_fre1/exp_code")

import torch
import torch.nn as nn
import torch.nn.functional as F
from care_converge import CAREMSA_Converge, CARELoss_Converge


class CAREMSA_Refine(CAREMSA_Converge):
    def __init__(self, cfg: dict):
        super().__init__(cfg)
        self.uncertainty_source = str(cfg.get("uncertainty_source", "post_recovery"))
        if self.uncertainty_source not in ("post_recovery", "pre_recovery"):
            raise ValueError(f"Unsupported uncertainty_source: {self.uncertainty_source}")

    def _forward_single_branch(self, text_in, audio_in, vision_in, a_valid_mask=None, v_valid_mask=None):
        if self.uncertainty_source == "post_recovery":
            return super()._forward_single_branch(text_in, audio_in, vision_in, a_valid_mask, v_valid_mask)

        # uncertainty_source == "pre_recovery" (F03: Recovery-Reliability Decoupling)
        B = text_in.size(0)
        h_l, h_a, h_v, comp = self._encode_modalities(text_in, audio_in, vision_in, a_valid_mask, v_valid_mask)
        raw_latents = [h_l, h_a, h_v]

        comp_feats = torch.stack([comp, 1.0 - comp, torch.log(comp + 0.05)], dim=-1)  # (B, 3, 3)
        c_emb = self.comp_mlp(comp_feats)  # (B, 3, D), elementwise per modality

        # 1. Pre-Recovery Modality-Isolated Reliability Estimation (strictly from raw_latents)
        u_rel = [self.uni_pools[i](raw_latents[i]) for i in range(3)]
        uni_mu, uni_var = [], []
        for i in range(3):
            head_in = torch.cat([u_rel[i], c_emb[:, i, :]], dim=-1)
            out_i = self.uni_heads[i](head_in)
            uni_mu.append(out_i[:, 0])
            uni_var.append((0.05 + F.softplus(out_i[:, 1])).clamp(0.05, 10.0))
        uni_mu = torch.stack(uni_mu, dim=1)    # (B, 3)
        uni_var = torch.stack(uni_var, dim=1)  # (B, 3)
        uni_logvar = torch.log(uni_var)

        if self.use_evidential:
            inv_temp = F.softplus(self.rel_temp).clamp(0.1, 5.0)
            rel_logits = (
                inv_temp * (-uni_logvar)
                + self.rel_comp_bias.unsqueeze(0) * torch.log(comp + 0.05)
                + self.rel_prior.unsqueeze(0)
            )
            pi = F.softmax(rel_logits, dim=-1)
        else:
            pi = F.softmax(torch.log(comp + 0.05), dim=-1)

        y_cons = (pi * uni_mu).sum(dim=1, keepdim=True)

        # 2. Cross-Modal Latent Recovery (identical path to CAREMSA_Converge)
        if self.use_cm_mlr:
            tokens, key_biases = [], []
            bias_scale = F.softplus(self.rec_key_bias_scale)
            for m_idx, hm in enumerate(raw_latents):
                tok = hm + self.mod_type_emb[m_idx] + (c_emb[:, m_idx:m_idx+1, :] if self.use_rec_comp_bias else 0.0)
                tokens.append(tok)
                if self.use_rec_comp_bias:
                    kb = bias_scale * torch.log(comp[:, m_idx:m_idx+1] + 0.05).expand(B, self.K)
                else:
                    kb = torch.zeros(B, self.K, device=hm.device, dtype=hm.dtype)
                key_biases.append(kb)
            x_rec = torch.cat(tokens, dim=1)
            kb_rec = torch.cat(key_biases, dim=1) if self.use_rec_comp_bias else None
            for blk in self.rec_blocks:
                x_rec = blk(x_rec, key_bias=kb_rec)
            x_rec = self.rec_norm(x_rec)
            rec_chunks = x_rec.chunk(3, dim=1)
            alpha_keep = torch.sigmoid(self.rec_alpha_keep)
            hat_latents = []
            for m_idx, (hm, rc) in enumerate(zip(raw_latents, rec_chunks)):
                if self.use_rec_comp_gate:
                    cm = comp[:, m_idx].view(B, 1, 1)
                    hat_m = hm + (1.0 - alpha_keep * cm) * self.rec_delta_cross(rc) + 0.1 * self.rec_delta_refine(rc)
                else:
                    hat_m = hm + self.rec_delta_cross(rc)
                hat_latents.append(hat_m)
        else:
            hat_latents = raw_latents

        # 3. Post-Recovery Fusion using recovered representations (reusing same uni_pools, 0 extra params)
        u_fuse = [self.uni_pools[i](hat_latents[i]) for i in range(3)]
        u_fuse_stack = torch.stack(u_fuse, dim=1)
        z_rel = (pi.unsqueeze(-1) * u_fuse_stack).sum(dim=1)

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
