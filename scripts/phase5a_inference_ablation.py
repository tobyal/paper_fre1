"""
Phase 5A: Zero-Training Inference Ablation on the 4 Frozen F02 Checkpoints
(MOSI s1111/s1112, CH-SIMS s1111/s1112). Strictly Validation-Only!
"""
import os, sys, csv, json, time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = "/mnt/sda/ubuntu/lkx/papers/paper_fre1"
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scripts.eval_harness import RawSplitCache, LockedEvalDataset, compute_metrics
from exp_code.care_refine import CAREMSA_Refine
from exp_code.train_converge import compute_robust_train_stats

OUT_DIR = os.path.join(ROOT, "results/convergence/phase5/phase5a")
CKPT_DIR = os.path.join(ROOT, "results/convergence/phase4/checkpoints")
os.makedirs(OUT_DIR, exist_ok=True)

RATES = [round(0.1 * i, 1) for i in range(10)]
MASK_SEEDS = [2026, 2027]
SEEDS = [1111, 1112]
STRESS_CASES = {
    "only_L": (0.0, 1.0, 1.0), "only_A": (1.0, 0.0, 1.0), "only_V": (1.0, 1.0, 0.0),
    "drop_L": (1.0, 0.0, 0.0), "drop_A": (0.0, 1.0, 0.0), "drop_V": (0.0, 0.0, 1.0),
}
NOISE_SIGMAS = [0.0, 0.1, 0.3, 0.5, 1.0]
NOISE_MODES = ["Audio-only", "Vision-only", "Audio+Vision"]
MODES_I = ["I0", "I1", "I2", "I3", "I4", "I5"]


def count_inference_active_non_bert(model: CAREMSA_Refine, mode: str) -> int:
    def is_used(name: str) -> bool:
        if name.startswith("bert.") or name.startswith("text_enc.bert."):
            return False
        if not model.is_param_active(name):
            return False
        if mode == "I0":
            return True
        if mode == "I1":
            return not name.startswith("cons_gate.")
        if mode == "I2":
            return not name.startswith(("fuse_token", "fuse_blocks.", "fuse_key_bias_scale", "fuse_norm.", "syn_pred_head.", "cons_gate."))
        if mode in ("I3", "I4"):
            return not name.startswith(("rel_", "fuse_token", "fuse_blocks.", "fuse_key_bias_scale", "fuse_norm.", "syn_pred_head.", "cons_gate."))
        if mode == "I5":
            return name != "rel_temp"
        return True

    total = 0
    for n, p in model.named_parameters():
        if not is_used(n):
            continue
        if mode in ("I3", "I4", "I5") and n.startswith("uni_heads.") and (n.endswith(".4.weight") or n.endswith(".4.bias")):
            total += p.numel() // 2
        else:
            total += p.numel()
    return total


@torch.no_grad()
def forward_all_modes(model: CAREMSA_Refine, text_in, audio_in, vision_in, am, vm):
    B = text_in.size(0)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True):
        o = model((vision_in, audio_in, text_in), complete_input=None, a_valid_mask=am, v_valid_mask=vm)
        y_i0 = o["sentiment_preds"].float().view(-1)
        y_i1 = o["y_syn"].float().view(-1)
        y_i2 = o["y_cons"].float().view(-1)
        mu = o["uni_mu"].float()
        comp = o["comp"].float()
        y_i3 = mu.mean(dim=1)
        w_c = comp + 0.05
        pi_i4 = w_c / w_c.sum(dim=1, keepdim=True)
        y_i4 = (pi_i4 * mu).sum(dim=1)

        rel_logits_i5 = model.rel_comp_bias.unsqueeze(0) * torch.log(comp + 0.05) + model.rel_prior.unsqueeze(0)
        pi_i5 = F.softmax(rel_logits_i5, dim=-1)
        hat_latents = o["hat_latents"]
        u_list = [model.uni_pools[i](hat_latents[i]) for i in range(3)]
        u_stack = torch.stack(u_list, dim=1)
        z_rel_i5 = (pi_i5.to(u_stack.dtype).unsqueeze(-1) * u_stack).sum(dim=1)
        y_cons_i5 = (pi_i5 * mu).sum(dim=1, keepdim=True)

        fuse_tok = model.fuse_token.expand(B, -1, -1)
        seq = torch.cat([
            fuse_tok,
            hat_latents[0] + model.mod_type_emb[0],
            hat_latents[1] + model.mod_type_emb[1],
            hat_latents[2] + model.mod_type_emb[2],
        ], dim=1)
        f_scale = F.softplus(model.fuse_key_bias_scale)
        kb_f_i5 = torch.cat([
            torch.zeros(B, 1, device=seq.device, dtype=seq.dtype),
            f_scale * torch.log(pi_i5[:, 0:1].to(seq.dtype) + 1e-4).expand(B, model.K),
            f_scale * torch.log(pi_i5[:, 1:2].to(seq.dtype) + 1e-4).expand(B, model.K),
            f_scale * torch.log(pi_i5[:, 2:3].to(seq.dtype) + 1e-4).expand(B, model.K),
        ], dim=1)
        for blk in model.fuse_blocks:
            seq = blk(seq, key_bias=kb_f_i5)
        z_fused_i5 = model.fuse_norm(seq[:, 0, :] + z_rel_i5)
        y_syn_i5 = model.syn_pred_head(z_fused_i5)
        gate_in_i5 = torch.cat([z_fused_i5, pi_i5.to(z_fused_i5.dtype), comp.to(z_fused_i5.dtype)], dim=-1)
        g_i5 = torch.sigmoid(model.cons_gate(gate_in_i5))
        y_i5 = ((1.0 - g_i5.float()) * y_syn_i5.float() + g_i5.float() * y_cons_i5.float()).view(-1)

    return {
        "I0": y_i0.cpu().numpy(), "I1": y_i1.cpu().numpy(), "I2": y_i2.cpu().numpy(),
        "I3": y_i3.cpu().numpy(), "I4": y_i4.cpu().numpy(), "I5": y_i5.cpu().numpy(),
        "mu": mu.cpu().numpy(),
    }


@torch.no_grad()
def forward_single_mode_timed(model: CAREMSA_Refine, mode: str, l, a, v, am, vm):
    B = l.size(0)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True):
        if mode == "I0":
            return model((v, a, l), None, am, vm)["sentiment_preds"]
        h_l, h_a, h_v, comp = model._encode_modalities(l, a, v, am, vm)
        raw_latents = [h_l, h_a, h_v]
        comp_feats = torch.stack([comp, 1.0 - comp, torch.log(comp + 0.05)], dim=-1)
        c_emb = model.comp_mlp(comp_feats)
        x_rec = torch.cat([raw_latents[i] + model.mod_type_emb[i] for i in range(3)], dim=1)
        for blk in model.rec_blocks:
            x_rec = blk(x_rec, key_bias=None)
        x_rec = model.rec_norm(x_rec)
        hat_latents = [hm + model.rec_delta_cross(rc) for hm, rc in zip(raw_latents, x_rec.chunk(3, dim=1))]
        u_list = [model.uni_pools[i](hat_latents[i]) for i in range(3)]
        uni_mu, uni_var = [], []
        for i in range(3):
            out_i = model.uni_heads[i](torch.cat([u_list[i], c_emb[:, i, :]], dim=-1))
            uni_mu.append(out_i[:, 0])
            if mode in ("I1", "I2"):
                uni_var.append((0.05 + F.softplus(out_i[:, 1])).clamp(0.05, 10.0))
        mu = torch.stack(uni_mu, dim=1)

        if mode == "I3":
            return mu.float().mean(dim=1, keepdim=True)
        if mode == "I4":
            wc = comp.float() + 0.05
            return ((wc / wc.sum(dim=1, keepdim=True)) * mu.float()).sum(dim=1, keepdim=True)

        if mode in ("I1", "I2"):
            inv_temp = F.softplus(model.rel_temp).clamp(0.1, 5.0)
            rel_logits = inv_temp * (-torch.log(torch.stack(uni_var, dim=1))) + model.rel_comp_bias.unsqueeze(0) * torch.log(comp + 0.05) + model.rel_prior.unsqueeze(0)
        else:
            rel_logits = model.rel_comp_bias.unsqueeze(0) * torch.log(comp + 0.05) + model.rel_prior.unsqueeze(0)
        pi = F.softmax(rel_logits, dim=-1)
        if mode == "I2":
            return (pi * mu).sum(dim=1, keepdim=True)

        z_rel = (pi.unsqueeze(-1) * torch.stack(u_list, dim=1)).sum(dim=1)
        seq = torch.cat([model.fuse_token.expand(B, -1, -1)] + [hat_latents[i] + model.mod_type_emb[i] for i in range(3)], dim=1)
        f_scale = F.softplus(model.fuse_key_bias_scale)
        kb_f = torch.cat([torch.zeros(B, 1, device=seq.device, dtype=seq.dtype)] + [f_scale * torch.log(pi[:, i:i+1] + 1e-4).expand(B, model.K) for i in range(3)], dim=1)
        for blk in model.fuse_blocks:
            seq = blk(seq, key_bias=kb_f)
        z_fused = model.fuse_norm(seq[:, 0, :] + z_rel)
        y_syn = model.syn_pred_head(z_fused)
        if mode == "I1":
            return y_syn
        y_cons = (pi * mu).sum(dim=1, keepdim=True)
        g = torch.sigmoid(model.cons_gate(torch.cat([z_fused, pi, comp], dim=-1)))
        return (1.0 - g) * y_syn + g * y_cons


def benchmark_latency(model, valid_split, device, n_warmup=10, n_iters=50):
    ds = LockedEvalDataset(valid_split, (0.5, 0.5, 0.5), mask_seed=2026)
    b = next(iter(DataLoader(ds, batch_size=64, shuffle=False)))
    l, a, v, am, vm = b["text_m"].to(device), b["audio_m"].to(device), b["vision_m"].to(device), b["audio_valid_mask"].to(device), b["vision_valid_mask"].to(device)
    lat = {}
    for m in MODES_I:
        for _ in range(n_warmup):
            _ = forward_single_mode_timed(model, m, l, a, v, am, vm)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_iters):
            _ = forward_single_mode_timed(model, m, l, a, v, am, vm)
        torch.cuda.synchronize()
        lat[m] = round((time.perf_counter() - t0) / n_iters * 1000.0, 3)
    return lat


def eval_rates_all_modes(model, valid_split, ds_name, rates_list, mask_seeds, device, batch_size=64):
    per_mode = {m: [] for m in MODES_I}
    per_mode_by_r = {m: {f"{r:.1f}": [] for r in rates_list} for m in MODES_I}
    tri_records = []
    for ms in mask_seeds:
        for r in rates_list:
            ds = LockedEvalDataset(valid_split, (r, r, r), mask_seed=ms, noise_std=0.0)
            loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
            preds_m = {m: [] for m in MODES_I}
            mus, ys = [], []
            for b in loader:
                out = forward_all_modes(model, b["text_m"].to(device), b["audio_m"].to(device), b["vision_m"].to(device), b["audio_valid_mask"].to(device), b["vision_valid_mask"].to(device))
                for m in MODES_I:
                    preds_m[m].append(out[m])
                mus.append(out["mu"])
                ys.append(b["labels"]["M"].numpy().reshape(-1))
            y = np.concatenate(ys)
            mu = np.concatenate(mus)
            tri_records.append((float(np.mean(np.abs(mu - y[:, None]))), float(np.mean(np.abs(np.concatenate(preds_m["I3"]) - y)))))
            for m in MODES_I:
                p = np.concatenate(preds_m[m])
                cm = compute_metrics(ds_name, p, y)
                cm["MAE_unclipped"] = round(float(np.mean(np.abs(p - y))), 6)
                per_mode[m].append(cm)
                per_mode_by_r[m][f"{r:.1f}"].append(cm)

    summary = {}
    bands_def = {"clean": ["0.0"], "low": ["0.1", "0.2", "0.3"], "med": ["0.4", "0.5", "0.6"], "high": ["0.7", "0.8", "0.9"], "ext": ["0.8", "0.9"]}
    for m in MODES_I:
        keys = list(per_mode[m][0].keys())
        ov = {k: round(float(np.mean([x[k] for x in per_mode[m]])), 5) for k in keys}
        by_r = {rk: {k: round(float(np.mean([x[k] for x in per_mode_by_r[m][rk]])), 5) for k in keys} for rk in per_mode_by_r[m]}
        bands = {bn: round(float(np.mean([by_r[rk]["MAE"] for rk in rks])), 5) for bn, rks in bands_def.items()}
        bands_unc = {bn: round(float(np.mean([by_r[rk]["MAE_unclipped"] for rk in rks])), 5) for bn, rks in bands_def.items()}
        summary[m] = {"overall": ov, "bands_official": bands, "bands_unclipped": bands_unc, "per_rate": by_r}

    tri = {
        "branch_avg_mae_unclipped": round(float(np.mean([x[0] for x in tri_records])), 6),
        "i3_mae_unclipped": round(float(np.mean([x[1] for x in tri_records])), 6),
        "triangle_holds": bool(np.mean([x[1] for x in tri_records]) <= np.mean([x[0] for x in tri_records]) + 1e-7),
        "slack": round(float(np.mean([x[0] for x in tri_records]) - np.mean([x[1] for x in tri_records])), 6),
    }
    return summary, tri


def eval_stress_all_modes(model, valid_split, ds_name, mask_seeds, device, batch_size=64):
    res = {m: {} for m in MODES_I}
    for cname, rlav in STRESS_CASES.items():
        per_m = {m: [] for m in MODES_I}
        for ms in mask_seeds:
            ds = LockedEvalDataset(valid_split, rlav, mask_seed=ms, noise_std=0.0)
            loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
            pm = {m: [] for m in MODES_I}
            ys = []
            for b in loader:
                out = forward_all_modes(model, b["text_m"].to(device), b["audio_m"].to(device), b["vision_m"].to(device), b["audio_valid_mask"].to(device), b["vision_valid_mask"].to(device))
                for m in MODES_I:
                    pm[m].append(out[m])
                ys.append(b["labels"]["M"].numpy().reshape(-1))
            y = np.concatenate(ys)
            for m in MODES_I:
                p = np.concatenate(pm[m])
                cm = compute_metrics(ds_name, p, y)
                cm["MAE_unclipped"] = round(float(np.mean(np.abs(p - y))), 5)
                per_m[m].append(cm)
        for m in MODES_I:
            res[m][cname] = {
                "MAE": round(float(np.mean([x["MAE"] for x in per_m[m]])), 5),
                "MAE_unclipped": round(float(np.mean([x["MAE_unclipped"] for x in per_m[m]])), 5),
                "Corr": round(float(np.mean([x["Corr"] for x in per_m[m]])), 5),
            }
    return res


def eval_noise_all_modes(model, valid_split, ds_name, a_std_t, v_std_t, mask_seeds, device, batch_size=64):
    out_map = {}
    for nmode in NOISE_MODES:
        out_map[nmode] = {}
        for sg in NOISE_SIGMAS:
            per_m = {m: [] for m in MODES_I}
            for ms in mask_seeds:
                ds = LockedEvalDataset(valid_split, (0.5, 0.5, 0.5), mask_seed=ms, noise_std=0.0)
                loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
                g_cpu = torch.Generator().manual_seed(ms * 10007 + int(round(sg * 100)) * 31 + NOISE_MODES.index(nmode))
                pm = {m: [] for m in MODES_I}
                ys = []
                for b in loader:
                    l, a, v = b["text_m"].to(device), b["audio_m"].to(device), b["vision_m"].to(device)
                    am, vm = b["audio_valid_mask"].to(device), b["vision_valid_mask"].to(device)
                    obs_a = (a.abs().sum(dim=-1) > 1e-7) & (am > 0.5)
                    obs_v = (v.abs().sum(dim=-1) > 1e-7) & (vm > 0.5)
                    if sg > 0.0:
                        if nmode in ("Audio-only", "Audio+Vision"):
                            eps_a = torch.randn(a.shape, generator=g_cpu, dtype=torch.float32).to(device)
                            a = (a + obs_a.unsqueeze(-1).float() * eps_a * a_std_t.view(1, 1, -1) * sg) * obs_a.unsqueeze(-1).to(a.dtype)
                        if nmode in ("Vision-only", "Audio+Vision"):
                            eps_v = torch.randn(v.shape, generator=g_cpu, dtype=torch.float32).to(device)
                            v = (v + obs_v.unsqueeze(-1).float() * eps_v * v_std_t.view(1, 1, -1) * sg) * obs_v.unsqueeze(-1).to(v.dtype)
                    assert torch.equal(obs_a, (a.abs().sum(dim=-1) > 1e-7) & (am > 0.5))
                    assert torch.equal(obs_v, (v.abs().sum(dim=-1) > 1e-7) & (vm > 0.5))
                    out = forward_all_modes(model, l, a, v, am, vm)
                    for m in MODES_I:
                        pm[m].append(out[m])
                    ys.append(b["labels"]["M"].numpy().reshape(-1))
                y = np.concatenate(ys)
                for m in MODES_I:
                    p = np.concatenate(pm[m])
                    cm = compute_metrics(ds_name, p, y)
                    cm["MAE_unclipped"] = round(float(np.mean(np.abs(p - y))), 5)
                    per_m[m].append(cm)
            out_map[nmode][str(sg)] = {
                m: {
                    "MAE": round(float(np.mean([x["MAE"] for x in per_m[m]])), 5),
                    "MAE_unclipped": round(float(np.mean([x["MAE_unclipped"] for x in per_m[m]])), 5),
                    "Corr": round(float(np.mean([x["Corr"] for x in per_m[m]])), 5),
                } for m in MODES_I
            }
    return out_map


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_json = {"by_dataset": {}, "triangle_verification": {}, "reload_parity": {}}
    main_rows, stress_rows, noise_rows = [], [], []

    for ds_name in ["mosi", "sims"]:
        cache = RawSplitCache(ds_name)
        cache.splits.pop("test", None)
        assert "test" not in cache.splits
        valid_split = cache.splits["valid"]
        _, a_std = compute_robust_train_stats(cache.splits["train"]["audio"], cache.splits["train"]["audio_lengths"])
        _, v_std = compute_robust_train_stats(cache.splits["train"]["vision"], cache.splits["train"]["vision_lengths"])
        a_std_t = torch.from_numpy(a_std).float().to(device)
        v_std_t = torch.from_numpy(v_std).float().to(device)

        seed_rate_res, seed_stress_res, seed_noise_res = [], [], []
        lat_map, param_map = None, None
        print(f"\n================ PHASE 5A INFERENCE ABLATION: {ds_name.upper()} ================", flush=True)
        for seed in SEEDS:
            ck = torch.load(os.path.join(CKPT_DIR, f"F02_{ds_name}_s{seed}.pt"), map_location="cpu")
            model = CAREMSA_Refine(ck["full_config"]).to(device)
            model.load_state_dict(ck["model_state_dict"], strict=True)
            model.eval()
            if param_map is None:
                param_map = {m: count_inference_active_non_bert(model, m) for m in MODES_I}
            if lat_map is None:
                lat_map = benchmark_latency(model, valid_split, device)

            ref_j = json.load(open(os.path.join(ROOT, f"results/convergence/phase4/screening/F02_{ds_name}_s{seed}.json")))
            ref_mae = ref_j["architecture_selection_metrics"]["MAE"]
            r_sum, tri = eval_rates_all_modes(model, valid_split, ds_name, RATES, MASK_SEEDS, device)
            i0_mae = r_sum["I0"]["overall"]["MAE"]
            reload_diff = abs(i0_mae - ref_mae)
            all_json["reload_parity"][f"{ds_name}_s{seed}"] = {"ref_mae": ref_mae, "i0_mae": i0_mae, "abs_diff": round(reload_diff, 6)}
            all_json["triangle_verification"][f"{ds_name}_s{seed}"] = tri
            print(
                f"  [Parity {ds_name} s{seed}] ref={ref_mae:.4f} I0={i0_mae:.4f} diff={reload_diff:.6f} | "
                f"Triangle: BrAvg_unc={tri['branch_avg_mae_unclipped']:.5f} >= I3_unc={tri['i3_mae_unclipped']:.5f} "
                f"(holds={tri['triangle_holds']}, slack={tri['slack']:+.5f})",
                flush=True,
            )
            assert reload_diff <= 2e-4, f"F02 reload parity failed: {reload_diff}"
            assert tri["triangle_holds"], "Triangle inequality violated!"
            seed_rate_res.append(r_sum)
            seed_stress_res.append(eval_stress_all_modes(model, valid_split, ds_name, MASK_SEEDS, device))
            seed_noise_res.append(eval_noise_all_modes(model, valid_split, ds_name, a_std_t, v_std_t, MASK_SEEDS, device))
            del model
            torch.cuda.empty_cache()

        a2_k = "Has0_acc_2" if ds_name == "mosi" else "Mult_acc_2"
        f1_k = "Has0_F1" if ds_name == "mosi" else "F1_true"
        ex_k = "Mult_acc_7" if ds_name == "mosi" else "Mult_acc_3"
        i0_mean = np.mean([sr["I0"]["overall"]["MAE"] for sr in seed_rate_res])

        print(f"\n--- {ds_name.upper()} I0..I5 Summary (2-seed mean, official clipped + unclipped) ---")
        for m in MODES_I:
            s1, s2 = seed_rate_res[0][m], seed_rate_res[1][m]
            m_off = 0.5 * (s1["overall"]["MAE"] + s2["overall"]["MAE"])
            m_unc = 0.5 * (s1["overall"]["MAE_unclipped"] + s2["overall"]["MAE_unclipped"])
            rel = (m_off - i0_mean) / i0_mean * 100.0
            row = {
                "dataset": ds_name, "mode": m,
                "mae_s1111": round(s1["overall"]["MAE"], 5), "mae_s1112": round(s2["overall"]["MAE"], 5),
                "mae_official": round(m_off, 5), "mae_unclipped": round(m_unc, 5), "rel_vs_I0_pct": round(rel, 3),
                "clean": round(0.5 * (s1["bands_official"]["clean"] + s2["bands_official"]["clean"]), 5),
                "low": round(0.5 * (s1["bands_official"]["low"] + s2["bands_official"]["low"]), 5),
                "med": round(0.5 * (s1["bands_official"]["med"] + s2["bands_official"]["med"]), 5),
                "high": round(0.5 * (s1["bands_official"]["high"] + s2["bands_official"]["high"]), 5),
                "ext": round(0.5 * (s1["bands_official"]["ext"] + s2["bands_official"]["ext"]), 5),
                "corr": round(0.5 * (s1["overall"]["Corr"] + s2["overall"]["Corr"]), 5),
                "acc2": round(0.5 * (s1["overall"][a2_k] + s2["overall"][a2_k]), 2),
                "wf1": round(0.5 * (s1["overall"][f1_k] + s2["overall"][f1_k]), 2),
                "acc5": round(0.5 * (s1["overall"]["Mult_acc_5"] + s2["overall"]["Mult_acc_5"]), 2),
                "acc7_or_3": round(0.5 * (s1["overall"][ex_k] + s2["overall"][ex_k]), 2),
                "inf_active_nb_params": param_map[m], "latency_ms_b64": lat_map[m],
            }
            main_rows.append(row)
            print(
                f"  {m:3s} | Off={row['mae_official']:.4f} ({row['rel_vs_I0_pct']:+.2f}%) Unc={row['mae_unclipped']:.4f} | "
                f"Clean={row['clean']:.4f} High={row['high']:.4f} Ext={row['ext']:.4f} | Corr={row['corr']:.4f} Acc2={row['acc2']:5.2f} A5={row['acc5']:5.2f} A7/3={row['acc7_or_3']:5.2f} | "
                f"InfNB={param_map[m]/1e6:.3f}M Lat={lat_map[m]:.2f}ms", flush=True
            )
            srow = {"dataset": ds_name, "mode": m}
            vals = []
            for cname in STRESS_CASES:
                v = 0.5 * (seed_stress_res[0][m][cname]["MAE"] + seed_stress_res[1][m][cname]["MAE"])
                srow[cname] = round(v, 5); vals.append(v)
            srow["avg_stress"] = round(float(np.mean(vals)), 5)
            stress_rows.append(srow)
            for nmode in NOISE_MODES:
                base0 = 0.5 * (seed_noise_res[0][nmode]["0.0"][m]["MAE"] + seed_noise_res[1][nmode]["0.0"][m]["MAE"])
                for sg in NOISE_SIGMAS:
                    v = 0.5 * (seed_noise_res[0][nmode][str(sg)][m]["MAE"] + seed_noise_res[1][nmode][str(sg)][m]["MAE"])
                    noise_rows.append({"dataset": ds_name, "mode": m, "noise_mode": nmode, "sigma": sg, "mae": round(v, 5), "deg": round(v - base0, 5), "deg_pct": round((v - base0) / base0 * 100.0, 3)})

        all_json["by_dataset"][ds_name] = {
            "seeds": {str(s): seed_rate_res[i] for i, s in enumerate(SEEDS)},
            "stress": {str(s): seed_stress_res[i] for i, s in enumerate(SEEDS)},
            "noise": {str(s): seed_noise_res[i] for i, s in enumerate(SEEDS)},
            "inf_active_nb_params": param_map, "latency_ms_b64": lat_map,
        }

    for fn, rows in [("phase5a_inference_ablation.csv", main_rows), ("phase5a_stress.csv", stress_rows), ("phase5a_noise.csv", noise_rows)]:
        with open(os.path.join(OUT_DIR, fn), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    with open(os.path.join(OUT_DIR, "phase5a_inference_ablation.json"), "w") as f:
        json.dump(all_json, f, indent=2)
    print(f"\n[PHASE 5A INFERENCE ABLATION] DONE in {time.time()-t0:.1f}s -> {OUT_DIR}")


if __name__ == "__main__":
    main()
