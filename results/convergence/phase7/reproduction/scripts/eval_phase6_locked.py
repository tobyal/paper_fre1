#!/usr/bin/env python3
"""
Phase 6 Frozen One-Shot Test Evaluator using `CAREMSA_Minimal` (strictly matching `eval_final_locked.py`).
Only invoke AFTER validation-stage selection and model freezing (`--confirm_frozen` required).
Evaluates Protocol A (0.0..0.9), Protocol B (6 complete-drop subsets), and Protocol C (noisy)
with `mask_seed = training_seed` for exact apples-to-apples comparison with historical baselines & C000/C111.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

ROOT = Path("/mnt/sda/ubuntu/lkx/papers/paper_fre1")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "exp_code"))
sys.path.insert(0, str(ROOT / "scripts"))

from scripts.eval_harness import RawSplitCache, evaluate_all_protocols
from exp_code.care_minimal import CAREMSA_Minimal
from exp_code.train_converge import make_predict_fn

P5_CKPT = ROOT / "results/convergence/phase5/checkpoints"
P6_CKPT = ROOT / "results/convergence/phase6/checkpoints"
OUT_DIR = ROOT / "results/convergence/phase6/test_runs"


def find_ckpt(cfg_name: str, ds: str, seed: int) -> Path:
    for d in (P6_CKPT, P5_CKPT):
        p = d / f"{cfg_name}_{ds}_s{seed}.pt"
        if p.exists():
            return p
    raise FileNotFoundError(f"Missing frozen checkpoint for {cfg_name}_{ds}_s{seed}")


def compute_bands(per_r: dict) -> dict:
    def avg_k(rs):
        ks = [f"{r:.1f}" for r in rs if f"{r:.1f}" in per_r]
        if not ks:
            return {}
        keys = list(per_r[ks[0]].keys())
        return {k: round(sum(float(per_r[r][k]) for r in ks) / len(ks), 5) for k in keys}
    return {
        "clean_0.0": avg_k([0.0]),
        "low_0.1_0.3": avg_k([0.1, 0.2, 0.3]),
        "medium_0.4_0.6": avg_k([0.4, 0.5, 0.6]),
        "high_0.7_0.9": avg_k([0.7, 0.8, 0.9]),
        "extreme_0.8_0.9": avg_k([0.8, 0.9]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--confirm_frozen", action="store_true", default=False)
    ap.add_argument("--dataset", type=str, required=True, choices=["mosi", "sims", "mosei"])
    ap.add_argument("--configs", type=str, required=True)
    ap.add_argument("--seeds", type=str, required=True)
    ap.add_argument("--batch_size", type=int, default=64)
    args = ap.parse_args()

    if not args.confirm_frozen:
        raise RuntimeError("Refusing to run test evaluation without --confirm_frozen.")

    configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    jobs = []
    for cfg in configs:
        for seed in seeds:
            ck_p = find_ckpt(cfg, args.dataset, seed)
            out_p = OUT_DIR / f"{cfg}_{args.dataset}_s{seed}_test.json"
            jobs.append((cfg, seed, ck_p, out_p))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = RawSplitCache(args.dataset)
    print(f"[P6-LOCKED-EVAL] {args.dataset.upper()} | {len(jobs)} frozen CAREMSA_Minimal checkpoints", flush=True)

    for idx, (cfg_name, seed, ck_p, out_p) in enumerate(jobs, 1):
        if out_p.exists():
            try:
                prev = json.loads(out_p.read_text())
                if prev.get("status") == "completed" and "test" in prev:
                    print(f"[SKIP {idx}/{len(jobs)}] {cfg_name}_{args.dataset}_s{seed}", flush=True)
                    continue
            except Exception:
                pass
        t0 = time.time()
        ck = torch.load(ck_p, map_location="cpu")
        full_cfg = ck["full_config"]
        actual_name = ck.get("config_name", full_cfg["config_name"])
        assert actual_name == cfg_name, f"Config mismatch: {actual_name} vs {cfg_name}"
        full_cfg["config_name"] = cfg_name
        assert ck["dataset"] == args.dataset
        assert int(ck["training_seed"]) == seed

        model = CAREMSA_Minimal(full_cfg).to(device)
        model.load_state_dict(ck["model_state_dict"], strict=True)
        model.eval()
        pred_fn = make_predict_fn(model, device, use_bf16=bool(full_cfg.get("bf16", True)))

        test_res = evaluate_all_protocols(pred_fn, cache, args.dataset, mask_seed=seed, batch_size=args.batch_size)
        bands = compute_bands(test_res["proto_A_per_r"])
        pc = model.count_parameters_phase5()

        rec = {
            "config_name": cfg_name,
            "model_class": "CAREMSA_Minimal",
            "dataset": args.dataset,
            "training_seed": seed,
            "test_mask_seed": seed,
            "checkpoint_path": str(ck_p),
            "best_val_epoch": ck.get("best_val_epoch"),
            "checkpoint_type": ck.get("checkpoint_type"),
            "full_config": full_cfg,
            "parameter_counts": pc,
            "test": test_res,
            "proto_A_bands": bands,
            "eval_seconds": round(time.time() - t0, 2),
            "status": "completed",
        }
        out_p.write_text(json.dumps(rec, indent=2), encoding="utf-8")
        pa = test_res["proto_A_avg"]
        pb = test_res["proto_B_avg"]
        print(
            f"[OK {idx}/{len(jobs)} {time.time()-t0:.1f}s] {cfg_name}_{args.dataset}_s{seed} | "
            f"ProtoA MAE={pa['MAE']:.4f} Corr={pa['Corr']:.4f} High={bands['high_0.7_0.9']['MAE']:.4f} | "
            f"ProtoB MAE={pb['MAE']:.4f} | ProtoC MAE={test_res['proto_C_noisy']['MAE']:.4f}",
            flush=True,
        )
        del model
        torch.cuda.empty_cache()

    print(f"[P6-LOCKED-EVAL] ALL {len(jobs)} {args.dataset.upper()} DONE!", flush=True)


if __name__ == "__main__":
    main()
