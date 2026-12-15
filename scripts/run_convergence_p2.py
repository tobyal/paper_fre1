"""
Dynamic VRAM-aware, resumable multi-GPU scheduler for Phase 2 Controlled Model Convergence.
- Strictly enforces --val_only (NEVER touches test split).
- Uses measured per-(dataset, branch-mode) VRAM thresholds + real-time nvidia-smi free memory.
- Dispatches heaviest fitting task to highest-free GPU, and lighter tasks via best-fit packing.
- Automatically scales up if other users' GPUs free up, and retries cleanly on transient OOM.
"""
import os
import sys
import json
import time
import argparse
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


def resolve_config_path(cfg_name: str, search_dirs):
    for d in search_dirs:
        p = os.path.join(d, f"{cfg_name}.json")
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"Config {cfg_name}.json not found in {search_dirs}")


def get_gpu_free_mb(allowed_gpus):
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
            text=True,
        )
        free = {}
        for line in out.strip().splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) == 2 and parts[0] in allowed_gpus:
                free[parts[0]] = int(parts[1])
        return free
    except Exception as e:
        print(f"[WARN] nvidia-smi failed: {e}", flush=True)
        return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", type=str, required=True)
    ap.add_argument("--datasets", type=str, default="mosi,sims")
    ap.add_argument("--seeds", type=str, default="1111,1112")
    ap.add_argument("--gpus", type=str, default="0,1,2,3")
    ap.add_argument("--max_per_gpu", type=int, default=3)
    ap.add_argument("--launch_cooldown_sec", type=int, default=30)
    ap.add_argument("--epochs", type=int, default=45)
    ap.add_argument("--eval_mask_seeds", type=str, default="2026,2027")
    ap.add_argument("--out_dir", type=str, default="results/convergence/phase2_internal")
    ap.add_argument("--log_dir", type=str, default="results/convergence/logs/phase2")
    ap.add_argument("--ckpt_dir", type=str, default="results/convergence/checkpoints")
    ap.add_argument("--save_checkpoint", action="store_true")
    ap.add_argument("--poll_sec", type=int, default=5)
    args = ap.parse_args()

    # Measured nvidia-smi peaks + safety margin:
    # mosi single: 4632MB -> 4900MB | sims single: ~3500MB -> 3800MB
    # mosi dual:   6310MB -> 6650MB | sims dual:   5030MB -> 5350MB
    VRAM_REQ = {
        (False, "sims"): 3800,
        (False, "mosi"): 4900,
        (False, "mosei"): 5500,
        (True,  "sims"): 5350,
        (True,  "mosi"): 6650,
        (True,  "mosei"): 7500,
    }

    search_dirs = [
        os.path.join(ROOT, "configs/convergence/phase2"),
        os.path.join(ROOT, "configs/convergence"),
    ]
    configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    allowed_gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]

    out_dir = os.path.join(ROOT, args.out_dir) if not os.path.isabs(args.out_dir) else args.out_dir
    log_dir = os.path.join(ROOT, args.log_dir) if not os.path.isabs(args.log_dir) else args.log_dir
    ckpt_dir = os.path.join(ROOT, args.ckpt_dir) if not os.path.isabs(args.ckpt_dir) else args.ckpt_dir
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    if args.save_checkpoint:
        os.makedirs(ckpt_dir, exist_ok=True)

    pending = []
    skipped = 0
    for seed in seeds:
        for ds in datasets:
            for cfg in configs:
                cfg_path = resolve_config_path(cfg, search_dirs)
                out_json = os.path.join(out_dir, f"{cfg}_{ds}_s{seed}.json")
                if is_completed(out_json, cfg, ds, seed):
                    skipped += 1
                    continue
                cfg_obj = json.load(open(cfg_path))
                is_dual = bool(cfg_obj.get("use_priv_distill", False))
                req_mb = VRAM_REQ.get((is_dual, ds), 6650 if is_dual else 4900)
                pending.append({
                    "cfg": cfg,
                    "cfg_path": cfg_path,
                    "ds": ds,
                    "seed": seed,
                    "out_json": out_json,
                    "is_dual": is_dual,
                    "req_mb": req_mb,
                    "retries": 0,
                    "ready_at": 0.0,
                })

    # Sort pending by descending req_mb so heaviest tasks get first crack at big GPUs
    pending.sort(key=lambda t: (-t["req_mb"], t["seed"], t["ds"], t["cfg"]))

    total = len(pending)
    print(
        f"[P2-SCHED] Queued={total}, Skipped={skipped}, GPUs={allowed_gpus}, "
        f"max_per_gpu={args.max_per_gpu}, VRAM_REQ={VRAM_REQ}",
        flush=True,
    )
    if total == 0:
        return

    running = {}
    gpu_running_count = {g: 0 for g in allowed_gpus}
    gpu_last_launch = {g: 0.0 for g in allowed_gpus}
    completed = 0
    failures = []
    last_heartbeat = 0.0

    while pending or running:
        # 1. Reap finished processes
        done_pids = []
        for pid, info in running.items():
            rc = info["proc"].poll()
            if rc is not None:
                done_pids.append((pid, rc))

        for pid, rc in done_pids:
            info = running.pop(pid)
            info["log_fh"].close()
            gpu = info["gpu"]
            gpu_running_count[gpu] = max(0, gpu_running_count[gpu] - 1)
            dt = time.time() - info["t0"]
            t = info["task"]
            full_log = ""
            tail = ""
            if os.path.exists(info["log_path"]):
                full_log = open(info["log_path"], errors="ignore").read()
                lines = full_log.strip().splitlines()
                tail = lines[-1] if lines else ""

            if rc == 0 and is_completed(t["out_json"], t["cfg"], t["ds"], t["seed"]):
                completed += 1
                print(
                    f"[OK {completed}/{total} GPU {gpu} {dt:.0f}s] {t['cfg']}_{t['ds']}_s{t['seed']} | {tail}",
                    flush=True,
                )
            else:
                is_oom = ("out of memory" in full_log.lower())
                if is_oom and t["retries"] < 6:
                    t["retries"] += 1
                    t["req_mb"] = min(t["req_mb"] + 300, 8000)
                    t["ready_at"] = time.time() + 45.0
                    pending.append(t)
                    pending.sort(key=lambda x: (-x["req_mb"], x["seed"], x["ds"], x["cfg"]))
                    print(
                        f"[OOM-RETRY {t['retries']}/6 GPU {gpu} {dt:.0f}s] {t['cfg']}_{t['ds']}_s{t['seed']} -> req={t['req_mb']}MB",
                        flush=True,
                    )
                else:
                    print(
                        f"[FAIL GPU {gpu} rc={rc} {dt:.0f}s] {t['cfg']}_{t['ds']}_s{t['seed']} | {tail}",
                        flush=True,
                    )
                    failures.append((t["cfg"], t["ds"], t["seed"], rc))

        # 2. Launch pending tasks using best-fit packing (heaviest task first, tightest fitting GPU)
        if pending:
            free_map = get_gpu_free_mb(allowed_gpus)
            now = time.time()
            while pending:
                elig_gpus = [
                    g for g in allowed_gpus
                    if g in free_map
                    and gpu_running_count[g] < args.max_per_gpu
                    and (now - gpu_last_launch[g]) >= args.launch_cooldown_sec
                ]
                if not elig_gpus:
                    break

                chosen = None
                for idx, t in enumerate(pending):
                    if t["ready_at"] > now:
                        continue
                    fit_gpus = [g for g in elig_gpus if free_map[g] >= t["req_mb"]]
                    if fit_gpus:
                        # Best-fit: pick GPU with smallest sufficient free VRAM so larger GPUs remain for heavier tasks
                        best_gpu = min(fit_gpus, key=lambda g: (free_map[g], gpu_running_count[g]))
                        chosen = (idx, best_gpu)
                        break

                if chosen is None:
                    break

                idx, best_gpu = chosen
                t = pending.pop(idx)
                log_path = os.path.join(log_dir, f"{t['cfg']}_{t['ds']}_s{t['seed']}.log")
                cmd = [
                    PY, os.path.join(ROOT, "exp_code/train_converge.py"),
                    "--config", t["cfg_path"],
                    "--dataset", t["ds"],
                    "--seed", str(t["seed"]),
                    "--epochs", str(args.epochs),
                    "--val_only",
                    "--eval_mask_seeds", args.eval_mask_seeds,
                    "--out", t["out_json"],
                ]
                if args.save_checkpoint:
                    ckpt_path = os.path.join(ckpt_dir, f"{t['cfg']}_{t['ds']}_s{t['seed']}.pt")
                    cmd.extend(["--save_checkpoint", "--checkpoint_path", ckpt_path])

                env = os.environ.copy()
                env["CUDA_VISIBLE_DEVICES"] = best_gpu
                env["OMP_NUM_THREADS"] = "4"
                env["MKL_NUM_THREADS"] = "4"
                env["OPENBLAS_NUM_THREADS"] = "4"
                env["HF_HOME"] = os.path.join(ROOT, "data/hf_cache")
                env["HF_HUB_OFFLINE"] = "1"
                env["TRANSFORMERS_OFFLINE"] = "1"
                env["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"

                lf = open(log_path, "w")
                proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
                running[proc.pid] = {
                    "proc": proc,
                    "task": t,
                    "gpu": best_gpu,
                    "log_path": log_path,
                    "log_fh": lf,
                    "t0": time.time(),
                }
                gpu_running_count[best_gpu] += 1
                gpu_last_launch[best_gpu] = time.time()
                free_map[best_gpu] = max(0, free_map[best_gpu] - t["req_mb"])
                print(
                    f"[START GPU {best_gpu} (est_free_after={free_map[best_gpu]}MB, active={gpu_running_count[best_gpu]})] "
                    f"{t['cfg']}_{t['ds']}_s{t['seed']} (req={t['req_mb']}MB) | "
                    f"running={len(running)} pending={len(pending)}",
                    flush=True,
                )

        if time.time() - last_heartbeat >= 300:
            fm = get_gpu_free_mb(allowed_gpus)
            print(
                f"[HEARTBEAT] done={completed}/{total} running={len(running)} pending={len(pending)} free_mb={fm}",
                flush=True,
            )
            last_heartbeat = time.time()

        if pending or running:
            time.sleep(args.poll_sec)

    if failures:
        print(f"[P2-SCHED] FINISHED WITH {len(failures)} FAILURES: {failures}", flush=True)
        sys.exit(1)
    print(f"[P2-SCHED] ALL {total} QUEUED RUNS COMPLETED SUCCESSFULLY!", flush=True)


if __name__ == "__main__":
    main()
