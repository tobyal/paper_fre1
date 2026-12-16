# Phase 4 Repository, Code, and Checkpoint Inventory Audit

- **Audit Commit**: `3e7554edffe2200adc120eca261a9f8ecbeac021`
- **Audit Scope**: Core implementations (`care_msa.py`, `care_converge.py`, `train_converge.py`, `eval_harness.py`), historical reports, original convergence JSONs/CSVs, and all 50 existing MOSI/CH-SIMS checkpoints.

## 1. Checkpoint Inventory Verification
- Checked **50/50** target checkpoints (`{C000, C111, C011, P2B_C011_comp_rec, P2A_C100_plain} × {mosi, sims} × {1111, 1112, 1113, 1114, 1115}`) under `results/convergence/checkpoints/`.
- Result (`results/convergence/phase4/audit/checkpoint_inventory.json`): **`all_consistent = True`** (50/50 exist, valid `state_dict`, matching `config_name`, `dataset`, `training_seed`, `best_val_epoch`, `checkpoint_type`, and saved `a_mean, a_std, v_mean, v_std` train-split robust normalization buffers).

## 2. Critical Implementation & Numerical-Space Findings
1. **Variance Numerical Space (`care_msa.py` lines 446, 527–531, 560–564)**:
   - `uni_mu` is predicted in **original label units**.
   - `uni_var = (0.05 + F.softplus(raw_var)).clamp(0.05, 10.0)` is supervised in **`train_label_std`-normalized space** via `beta_nll_loss(mu / label_std, var, y / label_std, beta=0.5)`.
   - Exact `train_label_std`: **MOSI = `1.509451`** (`label_std² = 2.278442`), **CH-SIMS = `0.690903`** (`label_std² = 0.477347`).
   - Therefore, probabilistic calibration in original label space MUST transform `var_orig = uni_var * (label_std ** 2)`.
   - Furthermore, Gaussian/Beta-NLL can legitimately be negative whenever `var < 1.0` and normalized residual is small (`0.5 * log(0.05) = -1.498`); negative `uncertainty_loss` alone NEVER proves variance collapse.
2. **Protocol C Raw-Space Noise Scale Asymmetry (`eval_harness.py` line 447 & `care_msa.py` lines 395–397)**:
   - Saved robust train-split feature standard deviations (`a_std`, `v_std`):
     - **MOSI**: `median(a_std) = 0.2255` (`max = 2.3275`), `median(v_std) = 0.1244` (`max = 0.2415`).
     - **CH-SIMS**: `median(a_std) = 8.4156` (`max = 126.8607`), `median(v_std) = 12.4685` (`max = 52.3944`).
   - Historical Protocol C injected fixed raw Gaussian noise `sigma = 0.5` before normalization, which corresponds to **`~2.2σ` (audio) / `~4.0σ` (vision) on MOSI**, versus only **`~0.06σ` (audio) / `~0.04σ` (vision) on CH-SIMS** (a 60–100× perturbation mismatch!). Thus historical Protocol C cannot establish intrinsic dataset noise regimes.
3. **Exact Scope of Plain Recovery Toggle (`care_converge.py` lines 55–74)**:
   - Setting `use_rec_comp_bias = False` removes BOTH the per-modality `c_emb` addition to recovery tokens AND the completeness attention `key_bias`.
   - Setting `use_rec_comp_gate = False` replaces `(1 - alpha_keep * c_m) * rec_delta_cross(rc) + 0.1 * rec_delta_refine(rc)` with plain `rec_delta_cross(rc)`, removing BOTH the completeness residual gate AND the `rec_delta_refine` branch.
   - `F02 vs F01` therefore tests this combined Plain Recovery simplification as a unit, not individual sub-terms.
4. **Observation Mask Preservation (`care_msa.py` lines 347–362)**:
   - `_compute_observable_masks` infers `obs_a = audio_m.abs().sum(dim=-1) > 1e-7` (intersected with `a_valid_mask` when provided).
   - For the Phase 4A Scale-Aware Noise Diagnostic, injecting `sigma * a_std * eps` strictly on positions where `obs_a == True` (keeping all unobserved/padded frames strictly `0.0`) guarantees `obs_a` and `c_a` remain bit-exact before and after noise injection (asserted on every batch).
5. **Mandatory Corrections to Prior Reports**:
   - Retracted: claiming `uncertainty_loss < 0` proves uncertainty collapse; claiming a universal `R × U` performance conflict (Phase 1 `interaction_effects.csv` shows `R × D = -0.01985 / -0.00198`, while `R × U = +0.00160 / -0.00002`); claiming MOSI vs CH-SIMS constitutes a proven intrinsic noise-regime boundary; equating `p > 0.05` with statistical equivalence.
