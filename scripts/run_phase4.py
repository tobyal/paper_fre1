"""
Multi-GPU resumable scheduler for Phase 4B Controlled Architecture Refinement
(strictly 12 validation-only runs: F01, F02, F03 x [mosi, sims] x [1111, 1112]).
"""
import os
import sys
import json
import time
import argparse
import subprocess

ROOT = "/mnt/sda/ubuntu/lkx/papers/paper_fre1"
PY = "/mnt/sda/ubuntu/anaconda3/envs/lkx_torch2.1/bin/python"


def is_completed(out_json, cfg, ds, seed):
    if not os.path.exists(out_json):
        return False
    try:
        d = json.load(open(out_json))
        return (
            d.get("status") == "completed"
            and d.get("full_config", {}).get("config_name") == cfg
            and d.get("dataset") == ds
            and int(d.get("training_seed", -1)) == int(seed)
            and "architecture_selection_metrics" in d
            and "test" not in d
        )
    except Exception:
        return False


def get_gpu_free_mb(gpus):
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"], text=True
    )
    res = {}
    for line in out.strip().splitlines():
        a, b = [x.strip() for x in line.split(",")]
        if a in gpus:
            res[a] = int(b)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", type=str, default="F01,F02,F03")
    ap.add_argument("--datasets", type=str, default="mosi,sims")
    ap.add_argument("--seeds", type=str, default="1111,1112")
    ap.add_argument("--gpus", type=str, default="0,1,2,3")
    ap.add_argument("--max_per_gpu", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=45)
    args = ap.parse_args()

    configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]

    # Hard budget guard: Phase 4B authorizes ONLY F01/F02/F03 x mosi/sims x 1111/1112 (12 runs max)
    assert set(configs) <= {"F01", "F02", "F03"}, f"Unauthorized config in Phase 4B: {configs}"
    assert set(datasets) <= {"mosi", "sims"}, f"Unauthorized dataset in Phase 4B: {datasets}"
    assert set(seeds) <= {1111, 1112}, f"Unauthorized seed in Phase 4B: {seeds}"

    out_dir = os.path.join(ROOT, "results/convergence/phase4/screening")
    log_dir = os.path.join(ROOT, "results/convergence/phase4/logs")
    ckpt_dir = os.path.join(ROOT, "results/convergence/phase4/checkpoints")
    os.makedirs(out_dir, exist_ok=True); os.makedirs(log_dir, exist_ok=True); os.makedirs(ckpt_dir, exist_ok=True)

    pending = []
    skipped = 0
    for seed in seeds:
        for ds in datasets:
            for cfg in configs:
                out_json = os.path.join(out_dir, f"{cfg}_{ds}_s{seed}.json")
                if is_completed(out_json, cfg, ds, seed):
                    skipped += 1
                    continue
                pending.append({
                    "cfg": cfg,
                    "cfg_path": os.path.join(ROOT, f"configs/convergence/phase4/{cfg}.json"),
                    "ds": ds,
                    "seed": seed,
                    "out_json": out_json,
                    "ckpt_path": os.path.join(ckpt_dir, f"{cfg}_{ds}_s{seed}.pt"),
                    "req_mb": 6800 if ds == "mosi" else 5500,
                })

    total = len(pending)
    print(f"[P4B-SCHED] Queued={total} (max 12), Skipped={skipped}, GPUs={gpus}, max_per_gpu={args.max_per_gpu}", flush=True)
    if total == 0:
        return

    running = {}
    gpu_cnt = {g: 0 for g in gpus}
    gpu_last = {g: 0.0 for g in gpus}
    done = 0
    failures = []

    while pending or running:
        for pid in list(running.keys()):
            rc = running[pid]["proc"].poll()
            if rc is not None:
                info = running.pop(pid)
                info["fh"].close()
                gpu_cnt[info["gpu"]] -= 1
                t = info["task"]
                tail = open(info["log"], errors="ignore").read().strip().splitlines()[-1] if os.path.exists(info["log"]) else ""
                if rc == 0 and is_completed(t["out_json"], t["cfg"], t["ds"], t["seed"]):
                    done += 1
                    print(f"[OK {done}/{total} GPU {info['gpu']} {time.time()-info['t0']:.0f}s] {tail}", flush=True)
                else:
                    print(f"[FAIL GPU {info['gpu']} rc={rc}] {t['cfg']}_{t['ds']}_s{t['seed']} | {tail}", flush=True)
                    failures.append((t["cfg"], t["ds"], t["seed"], rc))

        if pending:
            fm = get_gpu_free_mb(gpus)
            now = time.time()
            for g in sorted(gpus, key=lambda x: -fm.get(x, 0)):
                if not pending:
                    break
                if gpu_cnt[g] >= args.max_per_gpu or (now - gpu_last[g]) < 20:
                    continue
                for idx, t in enumerate(pending):
                    if fm.get(g, 0) >= t["req_mb"]:
                        pending.pop(idx)
                        log_p = os.path.join(log_dir, f"{t['cfg']}_{t['ds']}_s{t['seed']}.log")
                        cmd = [
                            PY, os.path.join(ROOT, "exp_code/train_refine.py"),
                            "--config", t["cfg_path"],
                            "--dataset", t["ds"],
                            "--seed", str(t["seed"]),
                            "--epochs", str(args.epochs),
                            "--val_only",
                            "--save_checkpoint",
                            "--checkpoint_path", t["ckpt_path"],
                            "--eval_mask_seeds", "2026,2027",
                            "--out", t["out_json"],
                        ]
                        env = os.environ.copy()
                        env["CUDA_VISIBLE_DEVICES"] = g
                        env["OMP_NUM_THREADS"] = "4"
                        env["MKL_NUM_THREADS"] = "4"
                        env["OPENBLAS_NUM_THREADS"] = "4"
                        env["HF_HOME"] = os.path.join(ROOT, "data/hf_cache")
                        env["HF_HUB_OFFLINE"] = "1"
                        env["TRANSFORMERS_OFFLINE"] = "1"
                        env["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"
                        fh = open(log_p, "w")
                        proc = subprocess.Popen(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT)
                        running[proc.pid] = {"proc": proc, "task": t, "gpu": g, "log": log_p, "fh": fh, "t0": time.time()}
                        gpu_cnt[g] += 1
                        gpu_last[g] = time.time()
                        fm[g] -= t["req_mb"]
                        print(f"[START GPU {g} active={gpu_cnt[g]}] {t['cfg']}_{t['ds']}_s{t['seed']} | running={len(running)} pending={len(pending)}", flush=True)
                        break
        if pending or running:
            time.sleep(5)

    if failures:
        print(f"[P4B-SCHED] FAILURES: {failures}", flush=True)
        sys.exit(1)
    print(f"[P4B-SCHED] ALL {total} PHASE 4B RUNS COMPLETED SUCCESSFULLY!", flush=True)


if __name__ == "__main__":
    main()
