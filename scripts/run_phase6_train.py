#!/usr/bin/env python3
"""
Phase 6 Multi-GPU Validation-Only Training Scheduler (Resumable, Safe VRAM Isolation).
Reuses Phase 5 checkpoints/JSONs whenever already completed, and saves all new Phase 6 runs under
results/convergence/phase6/{val_runs,checkpoints,logs,ledger.csv}.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/mnt/sda/ubuntu/lkx/papers/paper_fre1")
PY = "/mnt/sda/ubuntu/anaconda3/envs/lkx_torch2.1/bin/python"
P5_SCR = ROOT / "results/convergence/phase5/screening"
P5_CKPT = ROOT / "results/convergence/phase5/checkpoints"
P6_DIR = ROOT / "results/convergence/phase6"
P6_VAL = P6_DIR / "val_runs"
P6_CKPT = P6_DIR / "checkpoints"
P6_LOG = P6_DIR / "logs"
P6_LEDGER = P6_DIR / "ledger.csv"


def cfg_path_for(cfg_name: str, ds: str) -> Path:
    if cfg_name == "G02" and ds == "mosei":
        return ROOT / "configs/convergence/phase6/G02_mosei.json"
    p6 = ROOT / f"configs/convergence/phase6/{cfg_name}.json"
    if p6.exists():
        return p6
    return ROOT / f"configs/convergence/phase5/{cfg_name}.json"


def is_already_done(cfg_name: str, ds: str, seed: int) -> bool:
    # Check Phase 5 first (for G01..G05 s1111/s1112 on mosi/sims)
    for jdir, cdir in [(P5_SCR, P5_CKPT), (P6_VAL, P6_CKPT)]:
        jp = jdir / f"{cfg_name}_{ds}_s{seed}.json"
        cp = cdir / f"{cfg_name}_{ds}_s{seed}.pt"
        if jp.exists() and cp.exists():
            try:
                d = json.loads(jp.read_text(encoding="utf-8"))
                if d.get("status") == "completed" and "architecture_selection_metrics" in d:
                    return True
            except Exception:
                pass
    return False


def build_jobs(wave: str):
    jobs = []
    if wave in ("group1", "all"):
        # P0.1 G02 5-seed MOSI & SIMS + 3-seed MOSEI; P1 G06 3-seed MOSI & SIMS
        # Launch MOSEI jobs first so long jobs start immediately on dedicated GPUs!
        for s in [1111, 1112, 1113]:
            jobs.append(("G02", "mosei", s, 10))
        for s in [1113, 1114, 1115]:
            jobs.append(("G02", "mosi", s, 45))
            jobs.append(("G02", "sims", s, 45))
        for s in [1111, 1112, 1113]:
            jobs.append(("G06", "mosi", s, 45))
            jobs.append(("G06", "sims", s, 45))
    if wave in ("group2", "all"):
        # P2: G01, G03, G04, G05 seed 1113 + G02_fixedvar seeds 1111..1113
        for cfg in ["G01", "G03", "G04", "G05"]:
            for ds in ["mosi", "sims"]:
                jobs.append((cfg, ds, 1113, 45))
        for s in [1111, 1112, 1113]:
            for ds in ["mosi", "sims"]:
                jobs.append(("G02_fixedvar", ds, s, 45))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wave", type=str, required=True, choices=["group1", "group2", "all"])
    ap.add_argument("--gpus", type=str, default="0,1,2,3")
    ap.add_argument("--max_per_gpu", type=int, default=1)
    args = ap.parse_args()

    P6_VAL.mkdir(parents=True, exist_ok=True)
    P6_CKPT.mkdir(parents=True, exist_ok=True)
    P6_LOG.mkdir(parents=True, exist_ok=True)

    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    all_jobs = build_jobs(args.wave)
    queue = []
    skipped = 0
    for j in all_jobs:
        if is_already_done(j[0], j[1], j[2]):
            skipped += 1
        else:
            queue.append(j)

    print(f"[P6-SCHED:{args.wave}] Queued={len(queue)}, Skipped={skipped}, GPUs={gpus}, max_per_gpu={args.max_per_gpu}", flush=True)
    if not queue:
        print("[P6-SCHED] Nothing to run!", flush=True)
        return

    active = []  # list of (proc, gpu, job, t0, log_f, log_path, out_json)
    gpu_load = {g: 0 for g in gpus}
    done_cnt = 0
    failures = []

    while queue or active:
        # Launch on free GPUs (prefer GPUs with lowest current load)
        while queue:
            avail = [g for g in gpus if gpu_load[g] < args.max_per_gpu]
            if not avail:
                break
            g = sorted(avail, key=lambda x: gpu_load[x])[0]
            cfg_name, ds, seed, ep = queue.pop(0)
            exp_id = f"{cfg_name}_{ds}_s{seed}"
            out_json = P6_VAL / f"{exp_id}.json"
            ckpt_path = P6_CKPT / f"{exp_id}.pt"
            log_path = P6_LOG / f"{exp_id}.log"
            cmd = [
                PY, "-u", str(ROOT / "exp_code/train_minimal.py"),
                "--config", str(cfg_path_for(cfg_name, ds)),
                "--dataset", ds,
                "--seed", str(seed),
                "--epochs", str(ep),
                "--val_only",
                "--save_checkpoint",
                "--checkpoint_path", str(ckpt_path),
                "--out", str(out_json),
                "--ledger_path", str(P6_LEDGER),
            ]
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = g
            env["OMP_NUM_THREADS"] = "4"
            env["MKL_NUM_THREADS"] = "4"
            env["OPENBLAS_NUM_THREADS"] = "4"
            env["HF_HOME"] = str(ROOT / "data/hf_cache")
            env["HF_HUB_OFFLINE"] = "1"
            env["TRANSFORMERS_OFFLINE"] = "1"
            env["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"
            lf = open(log_path, "w")
            proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=str(ROOT))
            gpu_load[g] += 1
            active.append((proc, g, (cfg_name, ds, seed, ep), time.time(), lf, log_path, out_json))
            print(f"[START GPU {g} active={gpu_load[g]}] {exp_id} (ep={ep}) | running={len(active)} pending={len(queue)}", flush=True)
            time.sleep(2.0)

        time.sleep(5.0)
        still = []
        for item in active:
            proc, g, job, t0, lf, log_path, out_json = item
            rc = proc.poll()
            if rc is None:
                still.append(item)
                continue
            lf.close()
            gpu_load[g] -= 1
            cfg_name, ds, seed, _ = job
            exp_id = f"{cfg_name}_{ds}_s{seed}"
            dt = time.time() - t0
            tail = ""
            try:
                lines = [ln.strip() for ln in log_path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
                tail = lines[-1] if lines else ""
            except Exception:
                pass
            ok = False
            if rc == 0 and out_json.exists():
                try:
                    d = json.loads(out_json.read_text(encoding="utf-8"))
                    if d.get("status") == "completed" and d.get("full_config", {}).get("config_name") == cfg_name:
                        ok = True
                except Exception:
                    pass
            if ok:
                done_cnt += 1
                print(f"[OK {done_cnt}/{done_cnt+len(still)+len(queue)+len(failures)} GPU {g} {dt:.0f}s] {tail}", flush=True)
            else:
                failures.append((cfg_name, ds, seed, rc))
                print(f"[FAIL GPU {g} rc={rc} {dt:.0f}s] {exp_id} | {tail}", flush=True)
        active = still

    if failures:
        print(f"[P6-SCHED:{args.wave}] FAILURES: {failures}", flush=True)
        sys.exit(1)
    print(f"[P6-SCHED:{args.wave}] ALL {done_cnt} RUNS COMPLETED SUCCESSFULLY!", flush=True)


if __name__ == "__main__":
    main()
