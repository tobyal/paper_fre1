"""
One-Shot Final Locked Test-Set Evaluator (Protocol A / B / C).
- ONLY run AFTER all training, architecture selection, and validation confirmation are 100% FROZEN.
- Uses the EXACT `evaluate_all_protocols(..., mask_seed=seed)` function from `scripts/eval_harness.py`
  for 100% apples-to-apples comparison with historical baselines (MMT, LNLN, RECAP, historical CARE-MSA).
- Loads each frozen checkpoint with `strict=True` and caches RawSplitCache per dataset for fast inference.
"""
import os
import sys
import json
import time
import argparse
import numpy as np
import torch

ROOT = "/mnt/sda/ubuntu/lkx/papers/paper_fre1"
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scripts.eval_harness import RawSplitCache, evaluate_all_protocols
from exp_code.care_converge import CAREMSA_Converge
from exp_code.train_converge import make_predict_fn as make_converge_predict_fn


def compute_bands_from_per_r(per_r: dict) -> dict:
    bands = {
        "clean_0.0": ["0.0"],
        "low_0.1_0.3": ["0.1", "0.2", "0.3"],
        "medium_0.4_0.6": ["0.4", "0.5", "0.6"],
        "high_0.7_0.9": ["0.7", "0.8", "0.9"],
        "extreme_0.8_0.9": ["0.8", "0.9"],
    }
    metric_keys = list(per_r["0.0"].keys())
    out = {}
    for bname, rkeys in bands.items():
        out[bname] = {
            k: round(float(np.mean([per_r[rk][k] for rk in rkeys])), 4)
            for k in metric_keys
        }
    return out


def make_predict_fn(model, device, use_bf16: bool = True):
    return make_converge_predict_fn(model, device, use_bf16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--confirm_frozen", action="store_true", required=True,
                    help="Explicit guard confirming all model selection is frozen prior to one-shot test eval.")
    ap.add_argument("--dataset", type=str, required=True, choices=["mosi", "sims", "mosei"])
    ap.add_argument("--configs", type=str, required=True)
    ap.add_argument("--seeds", type=str, required=True)
    ap.add_argument("--ckpt_dir", type=str, default="results/convergence/checkpoints")
    ap.add_argument("--out_dir", type=str, default="results/convergence/final_locked_test")
    ap.add_argument("--batch_size", type=int, default=64)
    args = ap.parse_args()

    if not args.confirm_frozen:
        raise RuntimeError("Refusing to run test evaluation without --confirm_frozen.")

    configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    ckpt_dir = os.path.join(ROOT, args.ckpt_dir) if not os.path.isabs(args.ckpt_dir) else args.ckpt_dir
    out_dir = os.path.join(ROOT, args.out_dir) if not os.path.isabs(args.out_dir) else args.out_dir
    os.makedirs(out_dir, exist_ok=True)

    # First verify ALL requested checkpoints exist before evaluating anything
    jobs = []
    for cfg in configs:
        for seed in seeds:
            ckpt_path = os.path.join(ckpt_dir, f"{cfg}_{args.dataset}_s{seed}.pt")
            if not os.path.exists(ckpt_path):
                raise FileNotFoundError(f"Missing frozen checkpoint: {ckpt_path}")
            out_json = os.path.join(out_dir, f"{cfg}_{args.dataset}_s{seed}_test.json")
            jobs.append((cfg, seed, ckpt_path, out_json))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_load = time.time()
    cache = RawSplitCache(args.dataset)
    print(f"[LOCKED-EVAL] Loaded {args.dataset} cache in {time.time()-t_load:.1f}s | {len(jobs)} checkpoints to evaluate", flush=True)

    for idx, (cfg_name, seed, ckpt_path, out_json) in enumerate(jobs, 1):
        if os.path.exists(out_json):
            try:
                prev = json.load(open(out_json))
                if prev.get("status") == "completed" and "test" in prev:
                    print(f"[SKIP {idx}/{len(jobs)}] {cfg_name}_{args.dataset}_s{seed} already evaluated", flush=True)
                    continue
            except Exception:
                pass

        t0 = time.time()
        ckpt = torch.load(ckpt_path, map_location="cpu")
        full_cfg = ckpt["full_config"]
        assert full_cfg["config_name"] == cfg_name, f"Config mismatch: {full_cfg['config_name']} vs {cfg_name}"
        assert ckpt["dataset"] == args.dataset, f"Dataset mismatch: {ckpt['dataset']} vs {args.dataset}"
        assert int(ckpt["training_seed"]) == seed, f"Seed mismatch: {ckpt['training_seed']} vs {seed}"

        model = CAREMSA_Converge(full_cfg).to(device)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        model.eval()
        pred_fn = make_predict_fn(model, device, use_bf16=bool(full_cfg.get("bf16", True)))

        # Primary apples-to-apples benchmark protocol: mask_seed=seed (exact match to train_care.py & run_baselines.py)
        test_res = evaluate_all_protocols(pred_fn, cache, args.dataset, mask_seed=seed, batch_size=args.batch_size)
        proto_a_bands = compute_bands_from_per_r(test_res["proto_A_per_r"])

        # Parameter counts
        p_total = sum(p.numel() for p in model.parameters())
        p_non_bert = sum(p.numel() for n, p in model.named_parameters() if not n.startswith("text_enc.bert."))
        p_active_nb = sum(p.numel() for n, p in model.named_parameters() if (not n.startswith("text_enc.bert.")) and model.is_param_active(n))

        record = {
            "config_name": cfg_name,
            "dataset": args.dataset,
            "training_seed": seed,
            "test_mask_seed": seed,
            "checkpoint_path": ckpt_path,
            "best_val_epoch": ckpt.get("best_val_epoch"),
            "checkpoint_type": ckpt.get("checkpoint_type"),
            "full_config": full_cfg,
            "total_parameters": p_total,
            "non_bert_parameters": p_non_bert,
            "active_non_bert_parameters": p_active_nb,
            "test": test_res,
            "proto_A_bands": proto_a_bands,
            "eval_seconds": round(time.time() - t0, 2),
            "status": "completed",
        }
        with open(out_json, "w") as f:
            json.dump(record, f, indent=2)

        pa = test_res["proto_A_avg"]
        pb = test_res["proto_B_avg"]
        pc = test_res["proto_C_noisy"]
        print(
            f"[OK {idx}/{len(jobs)} {time.time()-t0:.1f}s] {cfg_name}_{args.dataset}_s{seed} | "
            f"ProtoA MAE={pa['MAE']:.4f} Corr={pa['Corr']:.4f} High={proto_a_bands['high_0.7_0.9']['MAE']:.4f} | "
            f"ProtoB MAE={pb['MAE']:.4f} | ProtoC MAE={pc['MAE']:.4f}",
            flush=True,
        )
        del model
        torch.cuda.empty_cache()

    print(f"[LOCKED-EVAL] ALL {len(jobs)} {args.dataset.upper()} FROZEN CHECKPOINTS EVALUATED SUCCESSFULLY!", flush=True)


if __name__ == "__main__":
    main()
