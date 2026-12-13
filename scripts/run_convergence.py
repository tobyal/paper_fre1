"""
Multi-GPU resumable scheduler for Phase 1 Controlled Model Convergence (32 runs max).
Supports --configs, --datasets, --seeds, --gpus, --slots_per_gpu, and skips completed valid JSONs.
"""
import os
import sys
import json
import time
import queue
import argparse
import threading
import subprocess

ROOT = "/mnt/sda/ubuntu/lkx/papers/paper_fre1"
PY = "/mnt/sda/ubuntu/anaconda3/envs/lkx_torch2.1/bin/python"


def is_completed(out_json: str, expected_cfg: str, expected_ds: str, expected_seed: int) -> bool:
    if not os.path.exists(out_json):
        return False
    try:
        d = json.load(open(out_json))
        return (
            d.get("status") == "completed"
            and d.get("full_config", {}).get("config_name") == expected_cfg
            and d.get("dataset") == expected_ds
            and int(d.get("training_seed", -1)) == int(expected_seed)
            and "architecture_selection_metrics" in d
            and "test" not in d
        )
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", type=str, default="C111,C000,C100,C010,C001,C110,C101,C011")
    ap.add_argument("--datasets", type=str, default="mosi,sims")
    ap.add_argument("--seeds", type=str, default="1111,1112")
    ap.add_argument("--gpus", type=str, default="1,2,3")
    ap.add_argument("--slots_per_gpu", type=str, default="2,2,1")
    ap.add_argument("--epochs", type=int, default=45)
    ap.add_argument("--eval_mask_seeds", type=str, default="2026,2027")
    args = ap.parse_args()

    configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    slots = [int(x.strip()) for x in args.slots_per_gpu.split(",") if x.strip()]
    assert len(gpus) == len(slots)

    out_dir = os.path.join(ROOT, "results/convergence/phase1_factorial")
    log_dir = os.path.join(ROOT, "results/convergence/logs")
    ckpt_dir = os.path.join(ROOT, "results/convergence/checkpoints")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    task_q = queue.Queue()
    skipped = 0
    for ds in datasets:
        for seed in seeds:
            for cfg in configs:
                out_json = os.path.join(out_dir, f"{cfg}_{ds}_s{seed}.json")
                if is_completed(out_json, cfg, ds, seed):
                    skipped += 1
                    continue
                task_q.put((cfg, ds, seed, out_json))

    total_to_run = task_q.qsize()
    print(f"[SCHED] Queued={total_to_run}, Skipped(already complete)={skipped}, Workers={sum(slots)} on GPUs={gpus}", flush=True)
    if total_to_run == 0:
        return

    failures = []
    lock = threading.Lock()

    def worker(gpu_id: str, slot_idx: int):
        while True:
            try:
                cfg, ds, seed, out_json = task_q.get_nowait()
            except queue.Empty:
                return
            log_path = os.path.join(log_dir, f"{cfg}_{ds}_s{seed}.log")
            ckpt_path = os.path.join(ckpt_dir, f"{cfg}_{ds}_s{seed}.pt")
            cfg_path = os.path.join(ROOT, "configs/convergence", f"{cfg}.json")
            cmd = [
                PY, os.path.join(ROOT, "exp_code/train_converge.py"),
                "--config", cfg_path,
                "--dataset", ds,
                "--seed", str(seed),
                "--epochs", str(args.epochs),
                "--val_only",
                "--save_checkpoint",
                "--checkpoint_path", ckpt_path,
                "--eval_mask_seeds", args.eval_mask_seeds,
                "--out", out_json,
            ]
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = gpu_id
            env["OMP_NUM_THREADS"] = "4"
            env["MKL_NUM_THREADS"] = "4"
            env["OPENBLAS_NUM_THREADS"] = "4"
            env["HF_HOME"] = os.path.join(ROOT, "data/hf_cache")
            env["HF_HUB_OFFLINE"] = "1"
            env["TRANSFORMERS_OFFLINE"] = "1"

            t0 = time.time()
            with lock:
                print(f"[START GPU {gpu_id}.{slot_idx}] {cfg}_{ds}_s{seed}", flush=True)
            with open(log_path, "w") as lf:
                proc = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
            dt = time.time() - t0
            tail = ""
            if os.path.exists(log_path):
                lines = open(log_path).read().strip().splitlines()
                tail = lines[-1] if lines else ""
            with lock:
                if proc.returncode == 0:
                    print(f"[OK GPU {gpu_id}.{slot_idx} {dt:.0f}s] {tail}", flush=True)
                else:
                    print(f"[FAIL GPU {gpu_id}.{slot_idx} rc={proc.returncode}] {cfg}_{ds}_s{seed} | {tail}", flush=True)
                    failures.append((cfg, ds, seed, proc.returncode))
            task_q.task_done()

    threads = []
    for gpu_id, n_slots in zip(gpus, slots):
        for sidx in range(n_slots):
            t = threading.Thread(target=worker, args=(gpu_id, sidx))
            t.start()
            threads.append(t)
    for t in threads:
        t.join()

    if failures:
        print(f"[SCHED] FINISHED WITH {len(failures)} FAILURES: {failures}", flush=True)
        sys.exit(1)
    print(f"[SCHED] ALL {total_to_run} QUEUED RUNS COMPLETED SUCCESSFULLY!", flush=True)


if __name__ == "__main__":
    main()
