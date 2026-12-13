# Phase 0 Evaluation & Missingness Protocol Audit

Audit of `scripts/eval_harness.py` and `exp_code/care_msa.py` masking semantics:

1. **Correlated Cross-Modality Evaluation Masks (`scripts/eval_harness.py:L204-218`)**:
   - `LockedEvalDataset` initializes a fresh `np.random.RandomState(mask_seed)` identically for each of Text, Audio, and Vision (matching upstream LNLN/RECAP `generate_m`).
   - Thus, the uniform draws for the first `min(T_L, T_A, T_V)` frames of sample 0 are identical across modalities; we therefore **do not** claim cross-modality mask independence.
   - **Decision**: Retain exact upstream-compatible masking in Phase 1 so results remain protocol-consistent, and explicitly document this property.

2. **Protocol C Noise Scaling Discrepancy (`scripts/eval_harness.py:L134-136`)**:
   - Actual implementation adds unscaled `rng.normal(0.0, 0.5)` directly to raw feature values rather than scaling by training feature standard deviation (meaning on CH-SIMS OpenFace features of magnitude `1e7`, `sigma=0.5` is negligible).
   - **Decision**: Recorded honestly; Protocol C is not used in Phase 1 architecture selection (which uses Protocol A validation across `r = 0.0..0.9`).

3. **Zero-Value & `[UNK]`-Inferred Observation Masks (`exp_code/care_msa.py:L338-362`)**:
   - `_compute_observable_masks` detects observed audio/vision frames via `abs().sum(-1) > 1e-6` and masked text tokens via `input_ids == 100` (`[UNK]`). Genuine all-zero raw audio/vision frames or genuine OOV `[UNK]` tokens are thus treated as missing.
   - **Decision**: Held strictly constant across all 8 factorial configs `C000..C111`.

4. **Strict Validation-Only Separation (`train_converge.py`)**:
   - **Checkpoint Selection**: `VAL_RATES = [0.0, 0.2, 0.5, 0.8]` on `valid` split with `mask_seed = training_seed`.
   - **Architecture Selection**: `ARCH_VAL_RATES = [0.0, 0.1, ..., 0.9]` on `valid` split across `EVAL_MASK_SEEDS = [2026, 2027]` (20 validation passes averaged).
   - **Caveat**: Both selection stages operate on the same `valid` split (`N=229` on MOSI, `N=456` on CH-SIMS) with different mask seeds; they are NOT independent held-out datasets.
   - **Hard Test Block**: In `--val_only` mode, `test` split is deleted/never accessed and no test metrics are computed or stored.
