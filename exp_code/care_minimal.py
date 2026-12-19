"""
Phase 5B Decoupled Minimal-Architecture Wrapper around `CAREMSA_Refine` (`exp_code/care_refine.py`).

Provides 10 completely independent, side-effect-free mechanism toggles:
  - use_branch_prediction
  - use_branch_supervision
  - use_variance_head
  - use_beta_nll
  - use_variance_routing
  - use_ranking_loss
  - use_syn_fusion
  - use_cons_gate
  - use_complete_branch
  - use_local_reconstruction

Guarantees:
  1. Bit-exact shared-layer initialization parity with F02/C111 under the same seed (by preserving
     parent module construction order and strictly skipping disabled modules in forward/loss).
  2. Zero gradient leakage into any disabled module or variance output row.
  3. Exact accounting of total, non-BERT, training-active non-BERT, and inference-active non-BERT params.
"""
import sys
sys.path.insert(0, "/mnt/sda/ubuntu/lkx/papers/paper_fre1/exp_code")

import torch
import torch.nn as nn
import torch.nn.functional as F
from care_refine import CAREMSA_Refine
from care_msa import CARELoss, beta_nll_loss


class CAREMSA_Minimal(CAREMSA_Refine):
    def __init__(self, cfg: dict):
        # Construct parent with use_syn_fusion=True so RNG draw order for ALL shared modules
        # (bert, enc_*, comp_mlp, rec_*, uni_pools, uni_heads) is 100% bit-exact with F02!
        init_cfg = dict(cfg)
        init_cfg["use_syn_fusion"] = True
        super().__init__(init_cfg)
        self.cfg = cfg

        # Restore 10 independent Phase 5B mechanism flags
        self.use_branch_prediction = bool(cfg.get("use_branch_prediction", True))
        self.use_branch_supervision = bool(cfg.get("use_branch_supervision", True))
        self.use_variance_head = bool(cfg.get("use_variance_head", True))
        self.use_beta_nll = bool(cfg.get("use_beta_nll", True))
        self.use_variance_routing = bool(cfg.get("use_variance_routing", True))
        self.use_ranking_loss = bool(cfg.get("use_ranking_loss", True))
        self.use_syn_fusion = bool(cfg.get("use_syn_fusion", True))
        self.use_cons_gate = bool(cfg.get("use_cons_gate", True))
        self.use_complete_branch = bool(cfg.get("use_complete_branch", True))
        self.use_local_reconstruction = bool(cfg.get("use_local_reconstruction", True))
        self.use_cross_modal_attn = bool(cfg.get("use_cross_modal_attn", True))
        self.fixed_var_value = cfg.get("fixed_var_value", None)

        if (self.use_beta_nll and self.fixed_var_value is None) or self.use_variance_routing:
            assert self.use_variance_head, "use_beta_nll (learned var) / use_variance_routing require use_variance_head=True"
        if self.use_cons_gate:
            assert self.use_syn_fusion, "use_cons_gate requires use_syn_fusion=True"

    def _forward_single_branch(self, text_in, audio_in, vision_in, a_valid_mask=None, v_valid_mask=None):
        B = text_in.size(0)
        h_l, h_a, h_v, comp = self._encode_modalities(text_in, audio_in, vision_in, a_valid_mask, v_valid_mask)
        raw_latents = [h_l, h_a, h_v]

        comp_feats = torch.stack([comp, 1.0 - comp, torch.log(comp + 0.05)], dim=-1)
        c_emb = self.comp_mlp(comp_feats)

        # Cross-Modal Recovery (Plain when use_rec_comp_bias=False & use_rec_comp_gate=False)
        if self.use_cm_mlr:
            tokens, key_biases = [], []
            bias_scale = F.softplus(self.rec_key_bias_scale) if self.use_rec_comp_bias else None
            for m_idx, hm in enumerate(raw_latents):
                tok = hm + self.mod_type_emb[m_idx] + (c_emb[:, m_idx:m_idx+1, :] if self.use_rec_comp_bias else 0.0)
                tokens.append(tok)
                if self.use_rec_comp_bias:
                    key_biases.append(bias_scale * torch.log(comp[:, m_idx:m_idx+1] + 0.05).expand(B, self.K))
            if self.use_cross_modal_attn:
                x_rec = torch.cat(tokens, dim=1)
                kb_rec = torch.cat(key_biases, dim=1) if self.use_rec_comp_bias else None
                for blk in self.rec_blocks:
                    x_rec = blk(x_rec, key_bias=kb_rec)
                x_rec = self.rec_norm(x_rec)
                rec_chunks = x_rec.chunk(3, dim=1)
            else:
                # G06: Strict intra-modality block-diagonal self-attention (ZERO cross-modal leakage)
                x_rec = torch.stack(tokens, dim=1).reshape(B * 3, self.K, self.D)
                kb_rec = torch.stack(key_biases, dim=1).reshape(B * 3, self.K) if self.use_rec_comp_bias else None
                for blk in self.rec_blocks:
                    x_rec = blk(x_rec, key_bias=kb_rec)
                x_rec = self.rec_norm(x_rec)
                rec_chunks = x_rec.view(B, 3, self.K, self.D).unbind(dim=1)
            alpha_keep = torch.sigmoid(self.rec_alpha_keep) if self.use_rec_comp_gate else None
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

        # Post-Recovery Branch Prediction (strictly decoupled mu vs variance row!)
        u_list = [self.uni_pools[i](hat_latents[i]) for i in range(3)]
        uni_mu = []
        uni_var = [] if self.use_variance_head else None
        for i in range(3):
            head_in = torch.cat([u_list[i], c_emb[:, i, :]], dim=-1)
            if self.use_variance_head:
                out_i = self.uni_heads[i](head_in)
                uni_mu.append(out_i[:, 0])
                uni_var.append((0.05 + F.softplus(out_i[:, 1])).clamp(0.05, 10.0))
            else:
                # Compute hidden features through layers 0..3 and ONLY row 0 of final Linear (layer 4)
                # so variance row receives exact ZERO gradient and is completely excluded from computation!
                h_i = head_in
                for layer in self.uni_heads[i][:4]:
                    h_i = layer(h_i)
                lin = self.uni_heads[i][4]
                mu_i = F.linear(h_i, lin.weight[0:1, :], lin.bias[0:1]).squeeze(-1)
                uni_mu.append(mu_i)

        uni_mu = torch.stack(uni_mu, dim=1)  # (B, 3)
        if self.use_variance_head:
            uni_var = torch.stack(uni_var, dim=1)
            uni_logvar = torch.log(uni_var)
        else:
            uni_logvar = None

        # Routing weights pi & Consensus / Uniform prediction
        if self.use_variance_routing:
            inv_temp = F.softplus(self.rel_temp).clamp(0.1, 5.0)
            rel_logits = inv_temp * (-uni_logvar) + self.rel_comp_bias.unsqueeze(0) * torch.log(comp + 0.05) + self.rel_prior.unsqueeze(0)
            pi = F.softmax(rel_logits, dim=-1)
            y_cons = (pi * uni_mu).sum(dim=1, keepdim=True)
        else:
            pi = torch.full((B, 3), 1.0 / 3.0, device=uni_mu.device, dtype=torch.float32)
            # FP32 exact uniform average of the 3 branch predictions
            y_cons = uni_mu.float().mean(dim=1, keepdim=True)

        # Optional Synergy Fusion & Consensus Gate (COMPLETELY SKIPPED when use_syn_fusion=False)
        if self.use_syn_fusion:
            u_stack = torch.stack(u_list, dim=1)
            z_rel = (pi.to(u_stack.dtype).unsqueeze(-1) * u_stack).sum(dim=1)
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
                f_scale * torch.log(pi[:, 0:1].to(seq.dtype) + 1e-4).expand(B, self.K),
                f_scale * torch.log(pi[:, 1:2].to(seq.dtype) + 1e-4).expand(B, self.K),
                f_scale * torch.log(pi[:, 2:3].to(seq.dtype) + 1e-4).expand(B, self.K),
            ], dim=1)
            for blk in self.fuse_blocks:
                seq = blk(seq, key_bias=kb_f)
            z_fused = self.fuse_norm(seq[:, 0, :] + z_rel)
            y_syn = self.syn_pred_head(z_fused)
            if self.use_cons_gate:
                gate_in = torch.cat([z_fused, pi.to(z_fused.dtype), comp.to(z_fused.dtype)], dim=-1)
                g = torch.sigmoid(self.cons_gate(gate_in))
                y_final = (1.0 - g) * y_syn + g * y_cons.to(y_syn.dtype)
            else:
                y_final = y_syn
        else:
            z_fused = None
            y_syn = None
            y_final = y_cons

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

    def is_param_active_phase5(self, name: str, for_inference: bool = False) -> bool:
        if not self.use_cm_mlr:
            if name.startswith(("rec_", "mod_type_emb")):
                return False
        else:
            if (not self.use_rec_comp_bias) and name == "rec_key_bias_scale":
                return False
            if (not self.use_rec_comp_gate) and (name == "rec_alpha_keep" or name.startswith("rec_delta_refine.")):
                return False
        if not self.use_syn_fusion:
            if name.startswith(("fuse_token", "fuse_blocks.", "fuse_key_bias_scale", "fuse_norm.", "syn_pred_head.", "cons_gate.")):
                return False
        elif not self.use_cons_gate:
            if name.startswith("cons_gate."):
                return False
        if not self.use_variance_routing:
            if name in ("rel_temp", "rel_comp_bias", "rel_prior"):
                return False
        return True

    def count_parameters_phase5(self) -> dict:
        total = 0
        non_bert = 0
        train_act_all = 0
        train_act_nb = 0
        inf_act_nb = 0
        inactive_names = []

        for n, p in self.named_parameters():
            cnt = p.numel()
            is_bert = n.startswith("bert.") or n.startswith("text_enc.bert.")
            total += cnt
            if not is_bert:
                non_bert += cnt

            is_act = self.is_param_active_phase5(n, for_inference=False)
            if not is_act:
                inactive_names.append(n)
                continue

            # Exclude variance output row (387 params) when use_variance_head=False, OR for inference when use_variance_routing=False
            is_var_head_out = n.startswith("uni_heads.") and (n.endswith(".4.weight") or n.endswith(".4.bias"))
            tr_cnt = (cnt // 2) if (is_var_head_out and not self.use_variance_head) else cnt
            inf_cnt = (cnt // 2) if (is_var_head_out and (not self.use_variance_head or not self.use_variance_routing)) else cnt

            train_act_all += tr_cnt
            if not is_bert:
                train_act_nb += tr_cnt
                inf_act_nb += inf_cnt

        return {
            "total_parameters": total,
            "non_bert_parameters": non_bert,
            "active_parameters": train_act_all,
            "active_non_bert_parameters": train_act_nb,
            "inference_active_non_bert_parameters": inf_act_nb,
            "inactive_parameter_names": inactive_names,
        }


class CARELoss_Minimal(CARELoss):
    """Strictly decoupled Phase 5B loss function with exact F02 effective branch-SmoothL1 weight preservation."""

    def __init__(self, cfg: dict, label_std: float = 1.0):
        super().__init__(cfg, label_std=label_std)
        self.use_branch_supervision = bool(cfg.get("use_branch_supervision", True))
        self.use_beta_nll = bool(cfg.get("use_beta_nll", True))
        self.use_ranking_loss = bool(cfg.get("use_ranking_loss", True))
        self.use_complete_branch = bool(cfg.get("use_complete_branch", True))
        self.use_local_reconstruction = bool(cfg.get("use_local_reconstruction", True))
        self.fixed_var_value = cfg.get("fixed_var_value", None)
        self.branch_target_mode = str(cfg.get("branch_target_mode", "shared"))
        assert self.branch_target_mode in ("shared", "modality_specific"), f"Invalid branch_target_mode: {self.branch_target_mode}"

    def _branch_aux_loss(self, out_dict, y, y_modal=None):
        """
        Computes decoupled branch auxiliary losses with EXACT F02 coefficients:
          - beta_nll term: beta_nll_loss(mu/label_std, var, y3/label_std, beta=0.5)
          - branch SmoothL1 term: 0.5 * smooth_l1(mu, y3, beta=beta_l1) / label_std
        """
        mu = out_dict["uni_mu"].float()
        if self.branch_target_mode == "modality_specific":
            assert y_modal is not None and y_modal.shape == mu.shape, (
                f"modality_specific mode requires y_modal of shape {tuple(mu.shape)}, got {None if y_modal is None else tuple(y_modal.shape)}"
            )
            y3 = y_modal.float()
        else:
            y3 = y.unsqueeze(1).expand_as(mu)
        l_nll = None
        l_sl1 = None
        total_aux = mu.new_tensor(0.0)
        if self.use_beta_nll:
            if self.fixed_var_value is not None:
                var = torch.full_like(mu, float(self.fixed_var_value))
            else:
                var = out_dict["uni_var"].float()
            l_nll = beta_nll_loss(mu / self.label_std, var, y3 / self.label_std, beta=0.5)
            total_aux = total_aux + l_nll
        if self.use_branch_supervision:
            l_sl1 = 0.5 * F.smooth_l1_loss(mu, y3, beta=self.beta_l1) / self.label_std
            total_aux = total_aux + l_sl1
        return total_aux, l_nll, l_sl1

    def forward(self, out: dict, y: torch.Tensor, y_modal: torch.Tensor = None):
        y = y.view(-1).float()
        pred = out["sentiment_preds"].view(-1).float()
        l_task = self._task_loss(pred, y)
        total = l_task
        diag = {
            "task_loss": float(l_task.item()),
            "branch_beta_nll_loss": "inactive",
            "branch_sl1_loss": "inactive",
            "ranking_loss": "inactive",
            "complete_task_loss": "inactive",
            "complete_branch_aux_loss": "inactive",
            "reconstruction_loss": "inactive",
        }

        # 1. Incomplete-branch auxiliary supervision (decoupled Beta-NLL vs SmoothL1)
        if (self.use_beta_nll or self.use_branch_supervision) and self.w_uni > 0.0:
            l_aux, l_nll, l_sl1 = self._branch_aux_loss(out, y, y_modal=y_modal)
            total = total + self.w_uni * l_aux
            if l_nll is not None:
                diag["branch_beta_nll_loss"] = float(l_nll.item())
            if l_sl1 is not None:
                diag["branch_sl1_loss"] = float(l_sl1.item())

        # 2. Ranking loss (independent)
        if self.use_ranking_loss and self.w_rank > 0.0:
            mu = out["uni_mu"].float()
            y3 = y.unsqueeze(1).expand_as(mu)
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

        # 3. Complete-input branch supervision & local reconstruction (independent)
        if self.use_complete_branch and ("comp_out" in out):
            co = out["comp_out"]
            if self.w_comp_task > 0.0:
                l_comp_main = self._task_loss(co["sentiment_preds"].view(-1).float(), y)
                l_comp_total = l_comp_main
                if (self.use_beta_nll or self.use_branch_supervision) and self.w_uni > 0.0:
                    l_c_aux, _, _ = self._branch_aux_loss(co, y, y_modal=y_modal)
                    l_comp_total = l_comp_total + 0.30 * l_c_aux
                    diag["complete_branch_aux_loss"] = float(l_c_aux.item())
                total = total + self.w_comp_task * l_comp_total
                diag["complete_task_loss"] = float(l_comp_total.item())

            if self.use_local_reconstruction and self.w_rec > 0.0:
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

        diag["total_loss"] = float(total.item())
        return total, diag
