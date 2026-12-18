#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
p=results/convergence/phase6
export PATH=/mnt/sda/ubuntu/anaconda3/envs/lkx_torch2.1/bin:$PATH
export HF_HOME="$PWD/data/hf_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMPY_MADVISE_HUGEPAGE=0
exec 8>"$p/logs/resume/p3_extra.lock"
flock -n 8 || exit 3
until [[ -s $p/test_runs/G02_mosei_s1115_test.json && -s $p/p3_seed/G02_mosei_s1113.json ]]; do sleep 60; done
g=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -nrk2 | awk -F, 'NR==1&&$2>5000{print $1}')
test -n "$g"
CUDA_VISIBLE_DEVICES="$g" python -u scripts/phase6_p3_detail.py --confirm_frozen --additional
