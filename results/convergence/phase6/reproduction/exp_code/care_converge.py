"""
Controlled Convergence wrapper around the untouched flagship `CAREMSA` and `CARELoss`
(`exp_code/care_msa.py`), extended cleanly for Phase 2 internal sub-component studies.

Backward-compatibility guarantee:
  - When all Phase 2 optional flags keep their defaults (use_rec_comp_bias=True,
    use_rec_comp_gate=True, use_learned_routing=False), forward & loss are bit-exact
    with Phase 1 and untouched flagship `CAREMSA`.
"""
import sys
sys.path.insert(0, "/mnt/sda/ubuntu/lkx/papers/paper_fre1/exp_code")

import torch
import torch.nn as nn
import torch.nn.functional as F
from care_msa import CAREMSA, CARELoss, beta_nll_loss


class CAREMSA_Converge(CAREMSA):
    """Convergence model with surgical Phase 2 toggles and exact active-parameter accounting."""

    def __init__(self, cfg: dict):
        super().__init__(cfg)
        self.use_rec_comp_bias = bool(cfg.get("use_rec_comp_bias", True))
        self.use_rec_comp_gate = bool(cfg.get("use_rec_comp_gate", True))
        self.use_learned_routing = bool(cfg.get("use_learned_routing", False))

        if self.use_learned_routing:
            D = self.D
            dropout = cfg.get("dropout", 0.2)
            self.learned_route_heads = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(D * 2, D // 2),
                    nn.LayerNorm(D // 2),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(D // 2, 1),
                ) for _ in range(3)
            ])
        else:
            self.learned_route_heads = None

    def _forward_single_branch(self, text_in, audio_in, vision_in, a_valid_mask=None, v_valid_mask=None):
        # Fast-path bit-exact delegation to untouched parent when all Phase 2 flags are default
        if self.use_rec_comp_bias and self.use_rec_comp_gate and (not self.use_learned_routing):
            return super()._forward_single_branch(text_in, audio_in, vision_in, a_valid_mask, v_valid_mask)

        B = text_in.size(0)
        h_l, h_a, h_v, comp = self._encode_modalities(text_in, audio_in, vision_in, a_valid_mask, v_valid_mask)
        raw_latents = [h_l, h_a, h_v]

        comp_feats = torch.stack([comp, 1.0 - comp, torch.log(comp + 0.05)], dim=-1)
        c_emb = self.comp_mlp(comp_feats)

        # Cross-Modal Masked Latent Recovery (with Phase 2A surgical toggles)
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
                    # Plain fixed residual (no completeness gating)
                    hat_m = hm + self.rec_delta_cross(rc)
                hat_latents.append(hat_m)
        else:
            hat_latents = raw_latents

        u_list = [self.uni_pools[i](hat_latents[i]) for i in range(3)]
        uni_mu, uni_var = [], []
        for i in range(3):
            head_in = torch.cat([u_list[i], c_emb[:, i, :]], dim=-1)
            out_i = self.uni_heads[i](head_in)
            uni_mu.append(out_i[:, 0])
            uni_var.append((0.05 + F.softplus(out_i[:, 1])).clamp(0.05, 10.0))
        uni_mu = torch.stack(uni_mu, dim=1)
        uni_var = torch.stack(uni_var, dim=1)
        uni_logvar = torch.log(uni_var)

        if self.use_evidential:
            inv_temp = F.softplus(self.rel_temp).clamp(0.1, 5.0)
            rel_logits = inv_temp * (-uni_logvar) + self.rel_comp_bias.unsqueeze(0) * torch.log(comp + 0.05) + self.rel_prior.unsqueeze(0)
            pi = F.softmax(rel_logits, dim=-1)
        elif self.use_learned_routing:
            route_scores = torch.cat([
                self.learned_route_heads[i](torch.cat([u_list[i], c_emb[:, i, :]], dim=-1))
                for i in range(3)
            ], dim=1)  # (B, 3)
            rel_logits = route_scores + self.rel_comp_bias.unsqueeze(0) * torch.log(comp + 0.05) + self.rel_prior.unsqueeze(0)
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

    def is_param_active(self, param_name: str) -> bool:
        if (not self.use_evidential) and (not self.use_learned_routing):
            for pref in ("uni_heads.", "rel_temp", "rel_comp_bias", "rel_prior", "cons_gate."):
                if param_name == pref or param_name.startswith(pref):
                    return False
        if self.use_learned_routing and (not self.use_evidential):
            for pref in ("uni_heads.", "rel_temp", "cons_gate."):
                if param_name == pref or param_name.startswith(pref):
                    return False
        if (not self.use_cons_gate) and param_name.startswith("cons_gate."):
            return False
        if self.use_cm_mlr and (not self.use_rec_comp_bias):
            if param_name == "rec_key_bias_scale":
                return False
            # comp_mlp still feeds uni_heads/learned_route_heads if active, else inactive
            if param_name.startswith("comp_mlp.") and (not self.use_evidential) and (not self.use_learned_routing):
                return False
        if self.use_cm_mlr and (not self.use_rec_comp_gate):
            if param_name == "rec_alpha_keep" or param_name.startswith("rec_delta_refine."):
                return False
        return True

    def count_parameters_detailed(self) -> dict:
        total = 0
        non_bert = 0
        active = 0
        active_non_bert = 0
        inactive_names = []
        for name, p in self.named_parameters():
            n = p.numel()
            total += n
            is_bert = name.startswith("bert.")
            if not is_bert:
                non_bert += n
            if self.is_param_active(name):
                active += n
                if not is_bert:
                    active_non_bert += n
            else:
                inactive_names.append(name)
        return {
            "total_parameters": int(total),
            "non_bert_parameters": int(non_bert),
            "active_parameters": int(active),
            "active_non_bert_parameters": int(active_non_bert),
            "inactive_parameter_count": int(total - active),
            "inactive_parameter_names": inactive_names,
        }


class CARELoss_Converge(CARELoss):
    """Wraps CARELoss with weight-aware skipping and explicit 'inactive' markers."""

    def forward(self, out: dict, y: torch.Tensor):
        y = y.view(-1).float()
        pred = out["sentiment_preds"].view(-1).float()
        l_task = self._task_loss(pred, y)
        total = l_task
        diag = {
            "task_loss": float(l_task.item()),
            "complete_task_loss": "inactive",
            "reconstruction_loss": "inactive",
            "distillation_loss": "inactive",
            "relational_loss": "inactive",
            "uncertainty_loss": "inactive",
            "ranking_loss": "inactive",
        }

        if self.use_evidential:
            mu = out["uni_mu"].float()
            var = out["uni_var"].float()
            y3 = y.unsqueeze(1).expand_as(mu)
            if self.w_uni > 0.0:
                l_uni = beta_nll_loss(mu / self.label_std, var, y3 / self.label_std, beta=0.5) + \
                        0.5 * F.smooth_l1_loss(mu, y3, beta=self.beta_l1) / self.label_std
                total = total + self.w_uni * l_uni
                diag["uncertainty_loss"] = float(l_uni.item())

            if self.w_rank > 0.0:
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
                diag["ranking_loss"] = float(l_rank.item())

        if self.use_priv_distill and ("comp_out" in out):
            co = out["comp_out"]
            if self.w_comp_task > 0.0:
                l_comp_task = self._task_loss(co["sentiment_preds"].view(-1).float(), y)
                if self.use_evidential and self.w_uni > 0.0:
                    mu_c = co["uni_mu"].float()
                    var_c = co["uni_var"].float()
                    y3 = y.unsqueeze(1).expand_as(mu_c)
                    l_comp_task = l_comp_task + 0.30 * (
                        beta_nll_loss(mu_c / self.label_std, var_c, y3 / self.label_std, beta=0.5) +
                        0.5 * F.smooth_l1_loss(mu_c, y3, beta=self.beta_l1) / self.label_std
                    )
                total = total + self.w_comp_task * l_comp_task
                diag["complete_task_loss"] = float(l_comp_task.item())

            if self.w_rec > 0.0:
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
                diag["reconstruction_loss"] = float(l_rec.item())

            if self.w_distill > 0.0:
                z_stu = out["z_fused"].float()
                z_tea = co["z_fused"].detach().float()
                l_distill = (1.0 - F.cosine_similarity(z_stu, z_tea, dim=-1)).mean() + \
                            F.smooth_l1_loss(pred, co["sentiment_preds"].detach().view(-1).float(), beta=self.beta_l1) / self.label_std
                total = total + self.w_distill * l_distill
                diag["distillation_loss"] = float(l_distill.item())

            if self.w_rel > 0.0:
                z_stu = out["z_fused"].float()
                z_tea = co["z_fused"].detach().float()
                z_stu_u = F.normalize(z_stu, dim=-1)
                z_tea_u = F.normalize(z_tea, dim=-1)
                s_stu = torch.matmul(z_stu_u, z_stu_u.t())
                s_tea = torch.matmul(z_tea_u, z_tea_u.t())
                l_rel = F.mse_loss(s_stu, s_tea)
                total = total + self.w_rel * l_rel
                diag["relational_loss"] = float(l_rel.item())

        diag["total_loss"] = float(total.item())
        return total, diag
