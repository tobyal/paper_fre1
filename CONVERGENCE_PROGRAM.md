# Controlled Model Convergence Program (Phase 0 & Phase 1)

- **Repository**: `https://github.com/tobyal/paper_fre1`
- **Root**: `/mnt/sda/ubuntu/lkx/papers/paper_fre1`
- **Scope**: Strict validation-only 2^3 full factorial study of CARE-MSA core mechanisms (`R`: Cross-Modal Recovery, `D`: Complete-to-Incomplete Supervision, `U`: Uncertainty-aware Fusion) across `CMU-MOSI` and `CH-SIMS`, seeds `{1111, 1112}` (`8 x 2 x 2 = 32` runs).
- **Hard Guardrails**:
  1. Zero test-set inference (`--val_only` hard-blocks `test` split loading & evaluation).
  2. Zero mutation of historical code/results (`care_msa.py`, `train_care.py`, `baseline/`, `results/final/`, `results/ablations/`).
  3. Separated deterministic RNG streams (model init, DataLoader batch shuffle, training missing masks, validation checkpoint masks, validation architecture masks) so all 8 configs receive identical training permutations and missingness masks at the same seed.
  4. Checkpoint selection: `VAL_RATES = [0.0, 0.2, 0.5, 0.8]` (`mask_seed = seed`).
  5. Architecture selection: `ARCH_VAL_RATES = [0.0..0.9]` x `EVAL_MASK_SEEDS = [2026, 2027]` on `valid` split.
  6. Stop immediately after Phase 0 + Phase 1 (32 training runs).
