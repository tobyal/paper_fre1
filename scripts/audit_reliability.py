"""
Mechanistic Calibration Audit of CARE-MSA:
Measures label-free learned reliability weights (pi_L, pi_A, pi_V) and
predicted heteroscedastic uncertainties (sigma_L^2, sigma_A^2, sigma_V^2)
under clean, partial missing, whole-modality drop, and Gaussian sensor noise.
"""
import os, sys, json, math, time
import numpy as np
import torch
from torch.utils.data import DataLoader

torch.set_num_threads(4)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

sys.path.insert(0, "/mnt/sda/ubuntu/lkx/papers/paper_fre1/scripts")
sys.path.insert(0, "/mnt/sda/ubuntu/lkx/papers/paper_fre1/exp_code")
from eval_harness import DATASET_META, RawSplitCache, LockedEvalDataset, build_val_loaders, evaluate_val_avg, setup_seed
from care_msa import CAREMSA, CARELoss
from train_care import PRESETS, FastTrainDataset, ModelEMA, compute_robust_train_stats, build_optimizer

def run_audit(dataset_name="sims", seed=1111):
    device = torch.device("cuda")
    setup_seed(seed)
    meta = DATASET_META[dataset_name]
    cfg = {
        "bert_pretrained": meta["bert_pretrained"],
        "input_length": meta["input_length"],
        "input_dims": meta["input_dims"],
        "hidden_dim": 128, "num_tokens": 8, "heads": 4, "dropout": 0.2,
        "rec_depth": 2, "fuse_depth": 2,
        "w_corr": 0.10, "w_comp_task": 0.50, "w_rec": 0.30,
        "w_distill": 0.25, "w_rel": 0.20, "w_uni": 0.25, "w_rank": 0.10,
    }
    cfg.update(PRESETS["v3_mlm_lnlnsched"])
    cache = RawSplitCache(dataset_name)
    a_m, a_s = compute_robust_train_stats(cache.splits["train"]["audio"], cache.splits["train"]["audio_lengths"])
    v_m, v_s = compute_robust_train_stats(cache.splits["train"]["vision"], cache.splits["train"]["vision_lengths"])
    label_std = float(np.std(cache.splits["train"]["labels"]))

    train_ds = FastTrainDataset(cache.splits["train"], base_seed=seed, train_mode="lnln", whole_drop_prob=0.10)
    val_loaders = build_val_loaders(cache, batch_size=64, mask_seed=seed)

    model = CAREMSA(cfg).to(device)
    model.set_input_stats(a_m, a_s, v_m, v_s)
    loss_fn = CARELoss(cfg, label_std=label_std)
    opt = build_optimizer(model, 2e-5, 3e-4, 1e-2)
    ema = ModelEMA(model, decay=0.985)
    total_epochs = 45
    wu = 4
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda ep: (ep+1)/wu if ep < wu else 0.05 + 0.95*0.5*(1+math.cos(math.pi*(ep-wu)/(total_epochs-wu))))

    def mk_pred(m):
        def fn(b):
            inc = (b["vision_m"].to(device), b["audio_m"].to(device), b["text_m"].to(device))
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = m(inc, None, b["audio_valid_mask"].to(device), b["vision_valid_mask"].to(device))
            return out["sentiment_preds"].float()
        return fn

    best_mae, best_st = 1e9, None
    for ep in range(1, total_epochs + 1):
        train_ds.resample(ep)
        model.train()
        for data in DataLoader(train_ds, batch_size=64, shuffle=True, num_workers=0):
            inc = (data["vision_m"].to(device), data["audio_m"].to(device), data["text_m"].to(device))
            comp = (data["vision"].to(device), data["audio"].to(device), data["text"].to(device))
            am, vm, y = data["audio_valid_mask"].to(device), data["vision_valid_mask"].to(device), data["labels"]["M"].to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(inc, comp, am, vm)
                loss, _ = loss_fn(out, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ema.update(model)
        sched.step()
        model.eval()
        va, _ = evaluate_val_avg(mk_pred(model), val_loaders, dataset_name)
        if va["MAE"] < best_mae:
            best_mae, best_st = va["MAE"], {k: v.cpu() for k, v in model.state_dict().items()}
        if ep >= 5:
            bk = {k: v.detach().clone() for k, v in model.state_dict().items()}
            ema.copy_to(model)
            model.eval()
            ve, _ = evaluate_val_avg(mk_pred(model), val_loaders, dataset_name)
            if ve["MAE"] < best_mae:
                best_mae, best_st = ve["MAE"], {k: v.cpu() for k, v in model.state_dict().items()}
            model.load_state_dict(bk)

    model.load_state_dict({k: v.to(device) for k, v in best_st.items()})
    model.eval()

    probes = [
        ("clean_r0.0", (0.0, 0.0, 0.0), 0.0),
        ("partial_r0.5", (0.5, 0.5, 0.5), 0.0),
        ("severe_r0.9", (0.9, 0.9, 0.9), 0.0),
        ("drop_L", (1.0, 0.0, 0.0), 0.0),
        ("drop_A", (0.0, 1.0, 0.0), 0.0),
        ("drop_V", (0.0, 0.0, 1.0), 0.0),
        ("only_L", (0.0, 1.0, 1.0), 0.0),
        ("only_A", (1.0, 0.0, 1.0), 0.0),
        ("only_V", (1.0, 1.0, 0.0), 0.0),
        ("noisy_r0.5_s0.5", (0.5, 0.5, 0.5), 0.5),
    ]
    report = {}
    for pname, rates, nstd in probes:
        ds = LockedEvalDataset(cache.splits["test"], rates, mask_seed=seed, noise_std=nstd)
        pis, vars_, errs, y_errs = [], [], [], []
        with torch.no_grad():
            for b in DataLoader(ds, batch_size=64, shuffle=False):
                inc = (b["vision_m"].to(device), b["audio_m"].to(device), b["text_m"].to(device))
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(inc, None, b["audio_valid_mask"].to(device), b["vision_valid_mask"].to(device))
                pis.append(out["pi"].float().cpu().numpy())
                vars_.append(out["uni_var"].float().cpu().numpy())
                y = b["labels"]["M"].numpy().reshape(-1, 1)
                errs.append(np.abs(out["uni_mu"].float().cpu().numpy() - y))
                y_errs.append(np.abs(out["sentiment_preds"].float().cpu().numpy() - y))
        pi_m = np.concatenate(pis, axis=0).mean(axis=0)
        var_m = np.concatenate(vars_, axis=0).mean(axis=0)
        uni_mae = np.concatenate(errs, axis=0).mean(axis=0)
        fused_mae = float(np.concatenate(y_errs, axis=0).mean())
        report[pname] = {
            "pi_LAV": [round(float(x), 4) for x in pi_m],
            "var_LAV": [round(float(x), 4) for x in var_m],
            "uni_MAE_LAV": [round(float(x), 4) for x in uni_mae],
            "fused_MAE": round(fused_mae, 4),
        }
        print(f"{pname:16s} | pi(L,A,V)={report[pname]['pi_LAV']} | var(L,A,V)={report[pname]['var_LAV']} | uniMAE={report[pname]['uni_MAE_LAV']} | fusedMAE={fused_mae:.4f}", flush=True)

    out_p = f"/mnt/sda/ubuntu/lkx/papers/paper_fre1/results/reliability_audit_{dataset_name}_s{seed}.json"
    with open(out_p, "w") as f:
        json.dump(report, f, indent=2)
    print("Saved:", out_p)

if __name__ == "__main__":
    run_audit("sims", 1111)
