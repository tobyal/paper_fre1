# Autoresearch Phase 4 Program: Recovery–Reliability Decoupling and Final Architecture Refinement

- **Repository**: `https://github.com/tobyal/paper_fre1`
- **Reference Commit**: `3e7554edffe2200adc120eca261a9f8ecbeac021`
- **Authorized Scope**:
  - **Phase 4A**: Mechanistic Diagnosis on existing frozen checkpoints (`C000, C111, C011, P2B_C011_comp_rec, P2A_C100_plain` × `mosi, sims` × `seeds 1111..1115`, strictly `valid` split only):
    1. Uncertainty Calibration Audit (`scripts/audit_phase4_calibration.py`)
    2. Cross-Modal Information Dependency Intervention (`scripts/audit_phase4_dependency.py`)
    3. Local Reconstruction Feasibility Audit (`scripts/audit_phase4_reconstruction.py`)
    4. Scale-Aware Noise Diagnostic (`scripts/audit_phase4_noise.py`)
  - **Phase 4B**: Controlled Architecture Refinement (`F01, F02, F03` × `mosi, sims` × `seeds 1111, 1112` = **12 new validation-only training runs**):
    - `F01`: `C111` with `w_distill=0.0, w_rel=0.0`
    - `F02`: `F01` with `use_rec_comp_bias=False, use_rec_comp_gate=False` (Plain Recovery)
    - `F03`: `F02` with `uncertainty_source="pre_recovery"` (modality-isolated `u_rel` for `mu, var, pi`; post-recovery `u_fuse` for `z_rel` and SynergyFusion)
- **Strictly Forbidden**: Phase 4C (`F04–F06`), Phase 4D (5-seed), Phase 4E (MOSEI), any new test-set evaluation, any mutation of historical files.
