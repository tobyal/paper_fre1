"""
Phase 5A Section 3.4 (Post-Recovery Branch Affective Capability on F02 vs C111 vs CARE-Lite)
AND Section 8.1 (Single-Modality c=0 Local Reconstruction Gradient Audit on drop_L, drop_A, drop_V).
Strictly Validation-Only!
"""
import os, sys, csv, json, time
import numpy as np
from scipy import stats
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = "/mnt/sda/ubuntu/lkx/papers/paper_fre1"
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scripts.eval_harness import RawSplitCache, LockedEvalDataset
from exp_code.care_refine import CAREMSA_Refine
from scripts.audit_phase4_dependency import extract_arrays, build_intervened, cosine_dist_tokens

OUT_DIR = os.path.join(ROOT, "results/convergence/phase5/diagnostics")
os.makedirs(OUT_DIR, exist_ok=True)

SEEDS = [1111, 1112]
RATES = [round(0.1 * i, 1) for i in range(10)]
STRESS_CASES = {
    "only_L": (0.0, 1.0, 1.0), "only_A": (1.0, 0.0, 1.0), "only_V": (1.0, 1.0, 0.0),
    "drop_L": (1.0, 0.0, 0.0), "drop_A": (0.0, 1.0, 0.0), "drop_V": (0.0, 0.0, 1.0),
}
MASK_SEEDS = [2026, 2027]
MODELS = ["F02", "C111", "P2B_C011_comp_rec"]


def ckpt_path_for(model_name, ds_name, seed):
    if model_name.startswith("F"):
        return os.path.join(ROOT, f"results/convergence/phase4/checkpoints/{model_name}_{ds_name}_s{seed}.pt")
    return os.path.join(ROOT, f"results/convergence/checkpoints/{model_name}_{ds_name}_s{seed}.pt")


def safe_pcorr(a, b):
    if np.std(a) < 1e-10 or np.std(b) < 1e-10:
        return float("nan")
    return float(stats.pearsonr(a, b).statistic)


@torch.no_grad()
def collect_branch_preds(model, valid_split, rlav, mask_seed, device, batch_size=64):
    ds = LockedEvalDataset(valid_split, rlav, mask_seed=mask_seed, noise_std=0.0)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    mus, ys = [], []
    for b in loader:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True):
            o = model((b["vision_m"].to(device), b["audio_m"].to(device), b["text_m"].to(device)),
                      None, b["audio_valid_mask"].to(device), b["vision_valid_mask"].to(device))
        mus.append(o["uni_mu"].float().cpu().numpy())
        ys.append(b["labels"]["M"].numpy().reshape(-1))
    return np.concatenate(mus), np.concatenate(ys)


def branch_stats(mu, y, ds_name):
    mu_eval = np.clip(mu, -1.0, 1.0) if ds_name == "sims" else mu
    y_eval = np.clip(y, -1.0, 1.0) if ds_name == "sims" else y
    err = mu - y[:, None]
    return {
        "mae_L_unc": float(np.mean(np.abs(mu[:, 0] - y))),
        "mae_A_unc": float(np.mean(np.abs(mu[:, 1] - y))),
        "mae_V_unc": float(np.mean(np.abs(mu[:, 2] - y))),
        "mae_L_off": float(np.mean(np.abs(mu_eval[:, 0] - y_eval))),
        "mae_A_off": float(np.mean(np.abs(mu_eval[:, 1] - y_eval))),
        "mae_V_off": float(np.mean(np.abs(mu_eval[:, 2] - y_eval))),
        "pred_corr_LA": safe_pcorr(mu[:, 0], mu[:, 1]),
        "pred_corr_LV": safe_pcorr(mu[:, 0], mu[:, 2]),
        "pred_corr_AV": safe_pcorr(mu[:, 1], mu[:, 2]),
        "pred_mad_LA": float(np.mean(np.abs(mu[:, 0] - mu[:, 1]))),
        "pred_mad_LV": float(np.mean(np.abs(mu[:, 0] - mu[:, 2]))),
        "pred_mad_AV": float(np.mean(np.abs(mu[:, 1] - mu[:, 2]))),
        "err_corr_LA": safe_pcorr(err[:, 0], err[:, 1]),
        "err_corr_LV": safe_pcorr(err[:, 0], err[:, 2]),
        "err_corr_AV": safe_pcorr(err[:, 1], err[:, 2]),
    }


def audit_single_mod_c0_grad(model, valid_split, target_idx, device, batch_size=64):
    model.eval()
    rlav = [0.0, 0.0, 0.0]
    rlav[target_idx] = 1.0
    ds_comp = LockedEvalDataset(valid_split, (0.0, 0.0, 0.0), mask_seed=2026)
    ds_drop = LockedEvalDataset(valid_split, tuple(rlav), mask_seed=2026)
    l_comp = DataLoader(ds_comp, batch_size=batch_size, shuffle=False)
    l_drop = DataLoader(ds_drop, batch_size=batch_size, shuffle=False)

    mod_enc_prefix = ["enc_l.", "enc_a.", "enc_v."]
    tgt_abs_name = f"{mod_enc_prefix[target_idx]}absent_tokens"
    obs_enc_prefixes = tuple(mod_enc_prefix[i] for i in range(3) if i != target_idx)
    bert_is_obs = (target_idx != 0)

    abs_g2 = obs_g2 = rec_g2 = oth_g2 = tot_g2 = 0.0
    unw_errs, mu_maes, stu_hs, tea_hs = [], [], [], []
    n_b = 0

    for bc, bd in zip(l_comp, l_drop):
        model.zero_grad(set_to_none=True)
        vc, ac, lc = bc["vision_m"].to(device), bc["audio_m"].to(device), bc["text_m"].to(device)
        vd, ad, ld = bd["vision_m"].to(device), bd["audio_m"].to(device), bd["text_m"].to(device)
        am, vm = bc["audio_valid_mask"].to(device), bc["vision_valid_mask"].to(device)
        y = bd["labels"]["M"].numpy().reshape(-1)

        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True):
                h_tea = model((vc, ac, lc), None, am, vm)["hat_latents"][target_idx].detach().float()

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True):
            o = model((vd, ad, ld), None, am, vm)

        h_stu = o["hat_latents"][target_idx].float()
        c_m = o["comp"][:, target_idx].float()
        w_m = (0.5 + (1.0 - c_m)).view(-1, 1)
        cos_d = (1.0 - F.cosine_similarity(h_stu, h_tea, dim=-1)) * w_m
        sl1 = F.smooth_l1_loss(
            F.layer_norm(h_stu, (h_stu.size(-1),)),
            F.layer_norm(h_tea, (h_tea.size(-1),)),
            reduction="none", beta=0.5
        ).mean(dim=-1) * w_m
        loss_m = cos_d.mean() + sl1.mean()
        loss_m.backward()

        unw = (1.0 - F.cosine_similarity(h_stu.detach(), h_tea, dim=-1)).mean() + \
              F.smooth_l1_loss(F.layer_norm(h_stu.detach(), (h_stu.size(-1),)), F.layer_norm(h_tea, (h_tea.size(-1),)), beta=0.5)
        unw_errs.append(float(unw.item()))
        mu_maes.append(float(np.mean(np.abs(o["uni_mu"][:, target_idx].detach().float().cpu().numpy() - y))))
        stu_hs.append(h_stu.detach().cpu())
        tea_hs.append(h_tea.detach().cpu())

        for n, p in model.named_parameters():
            if p.grad is None:
                continue
            g2 = float(p.grad.detach().float().pow(2).sum().item())
            tot_g2 += g2
            if n == tgt_abs_name:
                abs_g2 += g2
            elif n.startswith(obs_enc_prefixes) or (bert_is_obs and (n.startswith("bert.") or n.startswith("bert_layer_weights"))):
                obs_g2 += g2
            elif n.startswith(("rec_", "mod_type_emb", "comp_mlp")):
                rec_g2 += g2
            else:
                oth_g2 += g2
        n_b += 1

    model.zero_grad(set_to_none=True)
    sh, th = torch.cat(stu_hs, dim=0), torch.cat(tea_hs, dim=0)
    tot = max(tot_g2, 1e-12)
    return {
        "absent_grad_norm": round(float((abs_g2 / n_b) ** 0.5), 5),
        "obs_enc_grad_norm": round(float((obs_g2 / n_b) ** 0.5), 5),
        "rec_grad_norm": round(float((rec_g2 / n_b) ** 0.5), 5),
        "other_grad_norm": round(float((oth_g2 / n_b) ** 0.5), 5),
        "total_grad_norm": round(float((tot_g2 / n_b) ** 0.5), 5),
        "absent_share": round(float(abs_g2 / tot), 5),
        "obs_enc_share": round(float(obs_g2 / tot), 5),
        "rec_share": round(float(rec_g2 / tot), 5),
        "other_share": round(float(oth_g2 / tot), 5),
        "unweighted_rec_err": round(float(np.mean(unw_errs)), 5),
        "student_inter_var": round(float(sh.var(dim=0, unbiased=True).mean().item()), 5),
        "teacher_inter_var": round(float(th.var(dim=0, unbiased=True).mean().item()), 5),
        "target_branch_mae_unc": round(float(np.mean(mu_maes)), 5),
    }


@torch.no_grad()
def f02_dependency_intervention(model, valid_split, device, batch_size=64):
    intvs = ["Other-Drop", "Other-Shuffle", "Same-Comp-Shuffle"]
    out_rows = {intv: {mi: [] for mi in range(3)} for intv in intvs}
    for ms in MASK_SEEDS:
        base = extract_arrays(valid_split, (0.5, 0.5, 0.5), ms)
        drop_all = extract_arrays(valid_split, (1.0, 1.0, 1.0), ms)
        corr_all = extract_arrays(valid_split, (0.8, 0.8, 0.8), ms + 77)
        y = base["y"]
        assert y.ndim == 1

        def run_arr(arr):
            N = len(arr["y"])
            mus, preds, hats = [], [], [[], [], []]
            for st in range(0, N, batch_size):
                ed = min(N, st + batch_size)
                l, a, v = torch.from_numpy(arr["text_m"][st:ed]).to(device), torch.from_numpy(arr["audio_m"][st:ed]).to(device), torch.from_numpy(arr["vision_m"][st:ed]).to(device)
                am, vm = torch.from_numpy(arr["am"][st:ed]).to(device), torch.from_numpy(arr["vm"][st:ed]).to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True):
                    o = model((v, a, l), None, am, vm)
                mus.append(o["uni_mu"].float().cpu().numpy())
                preds.append(o["sentiment_preds"].float().cpu().numpy().reshape(-1))
                for mi in range(3):
                    hats[mi].append(o["hat_latents"][mi].float().cpu().numpy())
            return np.concatenate(mus), np.concatenate(preds), [np.concatenate(x) for x in hats]

        mu0, p0, h0 = run_arr(base)
        for mi in range(3):
            for intv in intvs:
                rng = np.random.RandomState(ms * 1000 + 50 + mi * 10)
                arr_i = build_intervened(base, drop_all, corr_all, mi, intv, rng)
                mui, pi_, hi = run_arr(arr_i)
                out_rows[intv][mi].append({
                    "hat_cos_dist": cosine_dist_tokens(h0[mi], hi[mi]),
                    "mu_sens": float(np.mean(np.abs(mu0[:, mi] - mui[:, mi]))),
                    "branch_mae_delta": float(np.mean(np.abs(mui[:, mi] - y)) - np.mean(np.abs(mu0[:, mi] - y))),
                    "fused_mae_delta": float(np.mean(np.abs(pi_ - y)) - np.mean(np.abs(p0 - y))),
                })
    return {intv: {mn: {k: round(float(np.mean([r[k] for r in out_rows[intv][mi]])), 5) for k in out_rows[intv][mi][0].keys()} for mi, mn in enumerate(["L", "A", "V"])} for intv in intvs}


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    branch_rows, grad_rows, f02_dep_all = [], [], {}

    for ds_name in ["mosi", "sims"]:
        cache = RawSplitCache(ds_name)
        cache.splits.pop("test", None)
        assert "test" not in cache.splits
        valid_split = cache.splits["valid"]
        print(f"\n================ PHASE 5A BRANCH CAPABILITY & SINGLE-MOD c=0 GRAD: {ds_name.upper()} ================", flush=True)

        for mname in MODELS:
            rate_acc = {f"{r:.1f}": [] for r in RATES}
            stress_acc = {c: [] for c in STRESS_CASES}
            grad_acc = {mi: [] for mi in range(3)}
            dep_acc = []

            for seed in SEEDS:
                ck = torch.load(ckpt_path_for(mname, ds_name, seed), map_location="cpu")
                model = CAREMSA_Refine(ck["full_config"]).to(device)
                model.load_state_dict(ck["model_state_dict"], strict=True)
                model.eval()
                for r in RATES:
                    for ms in MASK_SEEDS:
                        mu, y = collect_branch_preds(model, valid_split, (r, r, r), ms, device)
                        rate_acc[f"{r:.1f}"].append(branch_stats(mu, y, ds_name))
                for cname, rlav in STRESS_CASES.items():
                    for ms in MASK_SEEDS:
                        mu, y = collect_branch_preds(model, valid_split, rlav, ms, device)
                        stress_acc[cname].append(branch_stats(mu, y, ds_name))
                for mi in range(3):
                    grad_acc[mi].append(audit_single_mod_c0_grad(model, valid_split, mi, device))
                if mname == "F02":
                    dep_acc.append(f02_dependency_intervention(model, valid_split, device))
                del model
                torch.cuda.empty_cache()

            all_r_recs = [rec for rlist in rate_acc.values() for rec in rlist]
            keys = list(all_r_recs[0].keys())
            row_all = {"dataset": ds_name, "model": mname, "condition": "ALL_10_RATES"}
            for k in keys:
                row_all[k] = round(float(np.nanmean([x[k] for x in all_r_recs])), 5)
            branch_rows.append(row_all)
            print(
                f"  {ds_name} {mname:18s} ALL_10R | MAE(L/A/V)={row_all['mae_L_off']:.4f}/{row_all['mae_A_off']:.4f}/{row_all['mae_V_off']:.4f} | "
                f"PredCorr={np.nanmean([row_all['pred_corr_LA'],row_all['pred_corr_LV'],row_all['pred_corr_AV']]):.3f} | "
                f"MAD={np.mean([row_all['pred_mad_LA'],row_all['pred_mad_LV'],row_all['pred_mad_AV']]):.4f} | "
                f"ErrCorr={np.nanmean([row_all['err_corr_LA'],row_all['err_corr_LV'],row_all['err_corr_AV']]):.3f}", flush=True
            )
            for cname in STRESS_CASES:
                crow = {"dataset": ds_name, "model": mname, "condition": cname}
                for k in keys:
                    crow[k] = round(float(np.nanmean([x[k] for x in stress_acc[cname]])), 5)
                branch_rows.append(crow)
                if cname in ("drop_L", "drop_A", "drop_V", "only_L"):
                    print(f"    {cname:6s} | MAE(L/A/V)={crow['mae_L_off']:.4f}/{crow['mae_A_off']:.4f}/{crow['mae_V_off']:.4f} | PredCorr={np.nanmean([crow['pred_corr_LA'],crow['pred_corr_LV'],crow['pred_corr_AV']]):.3f} | MAD={np.mean([crow['pred_mad_LA'],crow['pred_mad_LV'],crow['pred_mad_AV']]):.4f}", flush=True)

            for mi, mn in enumerate(["drop_L", "drop_A", "drop_V"]):
                grecs = grad_acc[mi]
                grow = {"dataset": ds_name, "model": mname, "dropped_modality": mn}
                for k in grecs[0].keys():
                    grow[k] = round(float(np.mean([x[k] for x in grecs])), 5)
                grad_rows.append(grow)
                print(
                    f"  [Grad8.1] {ds_name} {mname:18s} {mn} | shares(abs/obsEnc/rec/oth)="
                    f"{grow['absent_share']*100:5.1f}%/{grow['obs_enc_share']*100:5.1f}%/{grow['rec_share']*100:5.1f}%/{grow['other_share']*100:4.1f}% | "
                    f"unwErr={grow['unweighted_rec_err']:.4f} sVar={grow['student_inter_var']:.4f}(tVar={grow['teacher_inter_var']:.4f}) tgtBrMAE={grow['target_branch_mae_unc']:.4f}", flush=True
                )

            if mname == "F02":
                f02_dep_all[ds_name] = {
                    intv: {mn: {k: round(float(np.mean([d[intv][mn][k] for d in dep_acc])), 5) for k in dep_acc[0][intv][mn].keys()} for mn in ["L", "A", "V"]}
                    for intv in dep_acc[0].keys()
                }
                print(f"  [F02 Dep] {ds_name}:", json.dumps(f02_dep_all[ds_name]), flush=True)

    for fn, rows in [("phase5a_branch_capability.csv", branch_rows), ("phase5a_single_mod_recon_grad.csv", grad_rows)]:
        with open(os.path.join(OUT_DIR, fn), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    with open(os.path.join(OUT_DIR, "phase5a_branch_and_grad.json"), "w") as f:
        json.dump({"branch_capability": branch_rows, "single_mod_recon_grad": grad_rows, "f02_dependency": f02_dep_all}, f, indent=2)
    print(f"\n[PHASE 5A BRANCH & GRAD] DONE in {time.time()-t0:.1f}s -> {OUT_DIR}")


if __name__ == "__main__":
    main()
