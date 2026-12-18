#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH=/mnt/sda/ubuntu/anaconda3/envs/lkx_torch2.1/bin:$PATH
export NUMPY_MADVISE_HUGEPAGE=0
export HF_HOME="$PWD/data/hf_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
p=results/convergence/phase6
mkdir -p "$p/logs/resume"
export CUDA_VISIBLE_DEVICES=$1
task=$2
seed=$3
case "$task" in
  almt) ds=mosei; key=almt_mosei;;
  recap_sims_norm|mmt_sims_raw_matched) ds=sims; key=$task;;
  recap_mosei|lnln_mosei) ds=mosei; key=$task;;
  *) exit 2;;
esac
out="$p/baselines/${key}_s$seed.json"
exec 9>"$p/logs/resume/${key}_s$seed.lock"
flock -n 9 || exit 3
if [[ -e $out ]]; then echo "Existing $out"; exit 0; fi
date
echo "gpu=$CUDA_VISIBLE_DEVICES task=$task seed=$seed"
python -u scripts/run_phase6_baselines.py --task "$task" --dataset "$ds" --seed "$seed" --out "$out"
date
