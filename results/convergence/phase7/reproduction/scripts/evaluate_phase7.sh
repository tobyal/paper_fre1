#!/usr/bin/env bash
# Start from repository root after all six jobs finish. Only missing prediction files are generated.
set -euo pipefail
q=results/convergence/phase7
if [[ ! -f "$q/freeze.json" ]]; then
    python -u scripts/eval_phase7_locked.py --freeze
fi
pids=()
launch() {
    local gpu="$1" ds="$2"
    shift 2
    CUDA_VISIBLE_DEVICES="$gpu" python -u scripts/eval_phase7_locked.py --confirm_frozen --dataset "$ds" --seeds "$@" >> "$q/logs/eval_$ds-$gpu.log" 2>&1 &
    pids+=("$!")
}
launch 0 mosi 1111 1112 1113 1114 1115
launch 1 sims 1111 1112 1113 1114 1115
launch 2 mosei 1111 1112 1113
launch 3 mosei 1114 1115
rc=0
for pid in "${pids[@]}"; do
    wait "$pid" || rc=1
done
if [[ "$rc" != 0 ]]; then exit 1; fi
python -u scripts/diagnose_phase7.py
python -u scripts/summarize_phase7.py
