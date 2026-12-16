"""
Phase 4A Audit #3: Local Reconstruction Feasibility Audit (Strictly Validation-Only).
Checks whether complete-to-incomplete local latent reconstruction on C111, C011, and CARE-Lite
imposes unachievable targets on c=0 (completely absent) modalities across 5 completeness buckets:
  c=0 | (0, 0.2] | (0.2, 0.5] | (0.5, 0.8] | (0.8, 1.0]
Teacher latents are extracted strictly under eval() + no_grad().
Also runs a safe, no-step gradient norm audit on c=0 samples to measure absent_tokens gradient concentration.
"""
import os
import sys
import csv
import json
import time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = "/mnt/sda/ubuntu/lkx/papers/paper_fre1"
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scripts.eval_harness import RawSplitCache, LockedEvalDataset
from exp_code.care_converge import CAREMSA_Converge

OUT_DIR = os.path.join(ROOT, "results/convergence/phase4/reconstruction")
CKPT_DIR = os.path.join(ROOT, "results/convergence/checkpoints")
os.makedirs(OUT_DIR, exist_ok=True)

MODELS = ["C111", "C011", "P2B_C011_comp_rec"]
SEEDS = [1111, 1112, 1113, 1114, 1115]
RATES = [round(0.1 * i, 1) for i in range(10)]
STRESS_ZERO = [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 1.0, 1.0)]
MASK_SEEDS = [2026, 2027]
MODS = ["L", "A", "V"]
BUCKETS = [
    ("c=0",       lambda c: c <= 1e-4),
    ("(0,0.2]",   lambda c: (c > 1e-4) & (c <= 0.2)),
    ("(0.2,0.5]", lambda c: (c > 0.2) & (c <= 0.5)),
    ("(0.5,0.8]", lambda c: (c > 0.5) & (c <= 0.8)),
    ("(0.8,1.0]", lambda c: (c > 0.8) & (c <= 1.0 + 1e-6)),
]


@torch.no_grad()
def collect_teacher_complete(model, valid_split, device, batch_size=64):
    # r=(0,0,0) complete inputs strictly under eval() + no_grad()
    ds = LockedEvalDataset(valid_split, (0.0, 0.0, 0.0), mask_seed=2026, noise_std=0.0)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    hat_list = [[], [], []]
    mu_list = []
    for batch in loader:
        v = batch["vision_m"].to(device)
        a = batch["audio_m"].to(device)
        l = batch["text_m"].to(device)
        am = batch["audio_valid_mask"].to(device)
        vm = batch["vision_valid_mask"].to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True):
            o = model((v, a, l), complete_input=None, a_valid_mask=am, v_valid_mask=vm)
        for mi in range(3):
            hat_list[mi].append(o["hat_latents"][mi].float().cpu())
        mu_list.append(o["uni_mu"].float().cpu())
    return [torch.cat(x, dim=0) for x in hat_list], torch.cat(mu_list, dim=0)


@torch.no_grad()
def collect_student(model, valid_split, rates_lav, mask_seed, device, batch_size=64):
    ds = LockedEvalDataset(valid_split, rates_lav, mask_seed=mask_seed, noise_std=0.0)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    hat_list = [[], [], []]
    mu_list, comp_list = [], []
    for batch in loader:
        v = batch["vision_m"].to(device)
        a = batch["audio_m"].to(device)
        l = batch["text_m"].to(device)
        am = batch["audio_valid_mask"].to(device)
        vm = batch["vision_valid_mask"].to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True):
            o = model((v, a, l), complete_input=None, a_valid_mask=am, v_valid_mask=vm)
        for mi in range(3):
            hat_list[mi].append(o["hat_latents"][mi].float().cpu())
        mu_list.append(o["uni_mu"].float().cpu())
        comp_list.append(o["comp"].float().cpu())
    return [torch.cat(x, dim=0) for x in hat_list], torch.cat(mu_list, dim=0), torch.cat(comp_list, dim=0)


def audit_absent_token_gradient(model, valid_split, device):
    """
    Safe, no-optimizer-step gradient diagnostic on a single validation batch where each modality
    is completely absent (drop_L, drop_A, drop_V), checking how much of the reconstruction gradient
    concentrates on `enc_*.absent_tokens` vs encoder/recovery parameters.
    """
    model.eval()
    model.zero_grad(set_to_none=True)
    ds_comp = LockedEvalDataset(valid_split, (0.0, 0.0, 0.0), mask_seed=2026, noise_std=0.0)
    ds_drop = LockedEvalDataset(valid_split, (1.0, 1.0, 1.0), mask_seed=2026, noise_std=0.0)
    b_comp = next(iter(DataLoader(ds_comp, batch_size=64, shuffle=False)))
    b_drop = next(iter(DataLoader(ds_drop, batch_size=64, shuffle=False)))

    vc, ac, lc = b_comp["vision_m"].to(device), b_comp["audio_m"].to(device), b_comp["text_m"].to(device)
    vd, ad, ld = b_drop["vision_m"].to(device), b_drop["audio_m"].to(device), b_drop["text_m"].to(device)
    am, vm = b_comp["audio_valid_mask"].to(device), b_comp["vision_valid_mask"].to(device)

    with torch.no_grad():
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True):
            co = model((vc, ac, lc), complete_input=None, a_valid_mask=am, v_valid_mask=vm)
            h_tea = [x.detach().float() for x in co["hat_latents"]]

    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True):
        o = model((vd, ad, ld), complete_input=None, a_valid_mask=am, v_valid_mask=vm)

    comp_ratio = o["comp"].float()
    l_rec = comp_ratio.new_tensor(0.0)
    for m_idx in range(3):
        h_stu = o["hat_latents"][m_idx].float()
        w_m = (0.5 + (1.0 - comp_ratio[:, m_idx])).view(-1, 1)
        cos_d = (1.0 - F.cosine_similarity(h_stu, h_tea[m_idx], dim=-1)) * w_m
        sl1 = F.smooth_l1_loss(
            F.layer_norm(h_stu, (h_stu.size(-1),)),
            F.layer_norm(h_tea[m_idx], (h_tea[m_idx].size(-1),)),
            reduction="none", beta=0.5
        ).mean(dim=-1) * w_m
        l_rec = l_rec + (cos_d.mean() + sl1.mean()) / 3.0

    l_rec.backward()

    abs_sq, enc_other_sq, rec_sq, total_sq = 0.0, 0.0, 0.0, 0.0
    for n, p in model.named_parameters():
        if p.grad is None:
            continue
        g2 = float(p.grad.detach().float().pow(2).sum().item())
        total_sq += g2
        if "absent_tokens" in n:
            abs_sq += g2
        elif n.startswith(("enc_l.", "enc_a.", "enc_v.")):
            enc_other_sq += g2
        elif n.startswith("rec_") or n.startswith("mod_type_emb") or n.startswith("comp_mlp"):
            rec_sq += g2

    model.zero_grad(set_to_none=True)
    return {
        "absent_grad_norm": round(float(abs_sq ** 0.5), 5),
        "enc_other_grad_norm": round(float(enc_other_sq ** 0.5), 5),
        "rec_module_grad_norm": round(float(rec_sq ** 0.5), 5),
        "total_grad_norm": round(float(total_sq ** 0.5), 5),
        "absent_grad_energy_share": round(float(abs_sq / max(total_sq, 1e-12)), 5),
    }


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    grad_summary = {}

    for ds_name in ["mosi", "sims"]:
        cache = RawSplitCache(ds_name)
        cache.splits.pop("test", None)
        assert "test" not in cache.splits
        valid_split = cache.splits["valid"]
        grad_summary[ds_name] = {}
        print(f"\n[RECON] Dataset={ds_name} | valid N={len(valid_split['labels'])}", flush=True)

        for mname in MODELS:
            # Per (mod, bucket) accumulate across seeds
            seed_bucket_stats = {(mi, bname): [] for mi in range(3) for bname, _ in BUCKETS}
            seed_all_bucket = {bname: [] for bname, _ in BUCKETS}
            seed_grads = []

            for seed in SEEDS:
                ck = torch.load(os.path.join(CKPT_DIR, f"{mname}_{ds_name}_s{seed}.pt"), map_location="cpu")
                model = CAREMSA_Converge(ck["full_config"]).to(device)
                model.load_state_dict(ck["model_state_dict"], strict=True)
                model.eval()

                h_tea_list, mu_tea = collect_teacher_complete(model, valid_split, device)
                seed_grads.append(audit_absent_token_gradient(model, valid_split, device))

                # Collect across 10 rates + 4 zero-drop stress configs across mask seeds
                eval_specs = [((r, r, r), ms) for ms in MASK_SEEDS for r in RATES] + [(rlav, 2026) for rlav in STRESS_ZERO]
                stu_h = [[], [], []]
                tea_h = [[], [], []]
                stu_mu_all, tea_mu_all, comp_all = [], [], []
                for rlav, ms in eval_specs:
                    hs, mus, comps = collect_student(model, valid_split, rlav, ms, device)
                    for mi in range(3):
                        stu_h[mi].append(hs[mi])
                        tea_h[mi].append(h_tea_list[mi])
                    stu_mu_all.append(mus)
                    tea_mu_all.append(mu_tea)
                    comp_all.append(comps)

                stu_h = [torch.cat(x, dim=0) for x in stu_h]
                tea_h = [torch.cat(x, dim=0) for x in tea_h]
                stu_mu = torch.cat(stu_mu_all, dim=0)
                tea_mu = torch.cat(tea_mu_all, dim=0)
                comp = torch.cat(comp_all, dim=0)

                # Per-sample distances for each modality
                for bname, bfn in BUCKETS:
                    b_unw, b_w, b_cos, b_sl1, b_tvar, b_svar, b_pdisc, b_cnt = [], [], [], [], [], [], [], 0
                    for mi in range(3):
                        c_m = comp[:, mi]
                        mask = bfn(c_m)
                        cnt = int(mask.sum().item())
                        if cnt < 2:
                            continue
                        hs_b = stu_h[mi][mask]  # (Nb, K, D)
                        ht_b = tea_h[mi][mask]
                        cm_b = c_m[mask]
                        wm_b = 0.5 + (1.0 - cm_b)

                        cos_d = (1.0 - F.cosine_similarity(hs_b, ht_b, dim=-1)).mean(dim=-1)  # (Nb,)
                        sl1 = F.smooth_l1_loss(
                            F.layer_norm(hs_b, (hs_b.size(-1),)),
                            F.layer_norm(ht_b, (ht_b.size(-1),)),
                            reduction="none", beta=0.5
                        ).mean(dim=(1, 2))  # (Nb,)
                        unw = cos_d + sl1
                        wloss = wm_b * unw

                        tvar = float(ht_b.var(dim=0, unbiased=True).mean().item())
                        svar = float(hs_b.var(dim=0, unbiased=True).mean().item())
                        pdisc = float((stu_mu[mask, mi] - tea_mu[mask, mi]).abs().mean().item())

                        rec_m = {
                            "count": cnt,
                            "unweighted_rec_err": float(unw.mean().item()),
                            "weighted_rec_loss": float(wloss.mean().item()),
                            "cosine_distance": float(cos_d.mean().item()),
                            "norm_smooth_l1": float(sl1.mean().item()),
                            "teacher_inter_var": tvar,
                            "student_inter_var": svar,
                            "pred_discrepancy": pdisc,
                        }
                        seed_bucket_stats[(mi, bname)].append(rec_m)
                        b_unw.append(rec_m["unweighted_rec_err"]); b_w.append(rec_m["weighted_rec_loss"])
                        b_cos.append(rec_m["cosine_distance"]); b_sl1.append(rec_m["norm_smooth_l1"])
                        b_tvar.append(tvar); b_svar.append(svar); b_pdisc.append(pdisc); b_cnt += cnt

                    if b_unw:
                        seed_all_bucket[bname].append({
                            "count": b_cnt,
                            "unweighted_rec_err": float(np.mean(b_unw)),
                            "weighted_rec_loss": float(np.mean(b_w)),
                            "cosine_distance": float(np.mean(b_cos)),
                            "norm_smooth_l1": float(np.mean(b_sl1)),
                            "teacher_inter_var": float(np.mean(b_tvar)),
                            "student_inter_var": float(np.mean(b_svar)),
                            "pred_discrepancy": float(np.mean(b_pdisc)),
                        })

                del model
                torch.cuda.empty_cache()

            grad_agg = {k: round(float(np.mean([g[k] for g in seed_grads])), 5) for k in seed_grads[0].keys()}
            grad_summary[ds_name][mname] = grad_agg
            print(f"  {ds_name} {mname:18s} | c=0 GradAudit: absentShare={grad_agg['absent_grad_energy_share']*100:.1f}% (absNorm={grad_agg['absent_grad_norm']:.4f}, recNorm={grad_agg['rec_module_grad_norm']:.4f}, total={grad_agg['total_grad_norm']:.4f})", flush=True)

            # Write ALL-modality aggregated rows + per-modality rows
            for bname, _ in BUCKETS:
                recs = seed_all_bucket[bname]
                if recs:
                    row = {
                        "dataset": ds_name, "model": mname, "modality": "ALL", "bucket": bname,
                        "mean_sample_count": round(float(np.mean([r["count"] for r in recs])), 1),
                    }
                    for k in ["unweighted_rec_err", "weighted_rec_loss", "cosine_distance", "norm_smooth_l1", "teacher_inter_var", "student_inter_var", "pred_discrepancy"]:
                        row[k] = round(float(np.mean([r[k] for r in recs])), 5)
                    rows.append(row)
                    print(
                        f"    ALL {bname:10s} (n={row['mean_sample_count']:6.0f}) | unw={row['unweighted_rec_err']:.4f} wLoss={row['weighted_rec_loss']:.4f} "
                        f"cos={row['cosine_distance']:.4f} sl1={row['norm_smooth_l1']:.4f} | tVar={row['teacher_inter_var']:.4f} sVar={row['student_inter_var']:.5f} | pDisc={row['pred_discrepancy']:.4f}",
                        flush=True,
                    )
                for mi, mn in enumerate(MODS):
                    mrecs = seed_bucket_stats[(mi, bname)]
                    if mrecs:
                        mrow = {
                            "dataset": ds_name, "model": mname, "modality": mn, "bucket": bname,
                            "mean_sample_count": round(float(np.mean([r["count"] for r in mrecs])), 1),
                        }
                        for k in ["unweighted_rec_err", "weighted_rec_loss", "cosine_distance", "norm_smooth_l1", "teacher_inter_var", "student_inter_var", "pred_discrepancy"]:
                            mrow[k] = round(float(np.mean([r[k] for r in mrecs])), 5)
                        rows.append(mrow)

    csv_path = os.path.join(OUT_DIR, "reconstruction_feasibility_summary.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(OUT_DIR, "reconstruction_feasibility_summary.json"), "w") as f:
        json.dump({"rows": rows, "c0_gradient_audit": grad_summary}, f, indent=2)
    print(f"\n[RECON] DONE in {time.time()-t0:.1f}s -> {csv_path}")


if __name__ == "__main__":
    main()
