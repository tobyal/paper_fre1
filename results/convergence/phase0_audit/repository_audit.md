# Phase 0 Repository & Implementation Audit (`paper_fre1`)

Audit conducted directly against source files (`git commit 582d9ec`) and raw JSON archives prior to launching any convergence experiment.

## 1. Verified Source-Level Implementation Findings

1. **Inactive-but-Instantiated Parameters when `U=0` (`exp_code/care_msa.py:L295-335, L440-491`)**:
   - In `CAREMSA.__init__`, `uni_heads`, `rel_temp`, `rel_comp_bias`, `rel_prior`, and `cons_gate` are always instantiated regardless of `use_evidential` and `use_cons_gate`.
   - When `use_evidential=False, use_cons_gate=False`, `uni_heads` still executes in `forward()` (L442-449), but its outputs (`uni_mu`, `uni_var`) do not feed `pi`, `z_rel`, `y_syn`, `y_final`, or `CARELoss` — receiving strictly zero gradient. Historical `abl_no_evidential` therefore misreported identical `params_non_bert` (`1.93M / 2.30M`).
   - Note: `self.uni_pools` (L295, L440, L458-459) remains **active** even when `U=0`, because `z_rel = sum_m pi_m * u_m` (with completeness-based `pi`) adds to `z_syn` in `z_fused = fuse_norm(z_syn + z_rel)`.
   - **Phase 1 Treatment**: Preserve exact forward mathematics of `CAREMSA` for 100% comparability, while explicitly reporting `total_parameters`, `non_bert_parameters`, and exact gradient-verified `active_parameters` (excluding inactive modules).

2. **Multi-Variable Couplings in Historical Ablations (`exp_code/train_care.py:L72-127`)**:
   - `abl_no_multilayer` coupled two distinct flags: `use_multilayer_bert=False` AND `use_cls_anchor=False`.
   - `abl_no_syn` coupled `use_syn_fusion=False` AND `use_cons_gate=False`.
   - `abl_no_evidential` coupled `use_evidential=False` AND `use_cons_gate=False` (explicitly treated as joint Factor `U` in Phase 1 while locking `use_syn_fusion=True`).
   - All historical ablations ran only a single seed (`1111`), insufficient to separate signal from seed variance on MOSI (`std ~ 0.020`).

3. **Non-Equivalence of Historical `Baseline-MMT` vs Controlled Foundation `C000` (`exp_code/care_star.py`)**:
   - Historical `Baseline-MMT` differed from `CARE-MSA` on >10 variables simultaneously (`epochs=50` vs `45`, `dropout=0.15` vs `0.2`, `ema_decay=0.0` vs `0.985`, `use_input_norm=False`, `use_masked_moments=False`, `use_syn_fusion=False`, `whole_drop_prob=0.0`, `text_mask_mode="raw"`, `use_multilayer_bert=False`, `use_cls_anchor=False`).
   - Consequently, historical MOSI vs MMT (`1.0596` vs `1.0676`) and CH-SIMS vs MMT (`0.4196` vs `0.4920`) conflate preprocessing/backbone/training improvements with core mechanisms (`R, D, U`).
   - **Phase 1 Treatment**: `C000` locks all foundation, preprocessing, training, EMA, and synergistic fusion settings identically to `C111`, toggling only `R=0, D=0, U=0`.

4. **DataLoader RNG Coupling Across Architectures (`exp_code/train_care.py:L353`)**:
   - Historical `DataLoader(..., shuffle=True)` drew from PyTorch's global RNG. Because `C111` instantiates `rec_blocks` while `C000` does not, global RNG states diverged right after `CAREMSA(cfg)`, causing different mini-batch permutations across configs even under the same `--seed`.
   - **Phase 1 Treatment**: `train_converge.py` uses a dedicated per-epoch `torch.Generator().manual_seed(seed * 100003 + ep)` for DataLoader shuffling, guaranteeing identical batch order and training missing masks across all 8 configs at a given seed. Because this changes training trajectory slightly relative to historical runs, Phase 1 uses this round's freshly trained `C111` as the unified reference.

5. **Checkpoint Persistence & Raw/EMA Provenance (`exp_code/train_care.py:L378-395`)**:
   - Historical `train_care.py` saved `{k: v.cpu()}` in RAM without `.detach().clone()`, did not log whether the best checkpoint was `raw` or `ema`, and did not persist `.pt` checkpoints for standalone reload verification.
   - **Phase 1 Treatment**: Deep-copy `{k: v.detach().cpu().clone()}`, explicitly log `checkpoint_type` (`raw` vs `ema`), persist `.pt` checkpoints under `results/convergence/checkpoints/`, and verify exact reload parity in preflight.

6. **Historical Ledger & Epoch Discrepancies (`results/ledger.csv`, `results/final/care_msa_mosei_*.json`)**:
   - `results/ledger.csv` (93 rows) logged `train_care.py` / `care_star.py` runs but omitted `run_baselines.py` and `care_deid.py`.
   - Historical MOSEI flagship runs used `--epochs 10` (overriding `train_care.py`'s default `12`). MOSEI is frozen out of Phase 1.

7. **Distillation Target when `R=0, D=1` (`exp_code/care_msa.py:L608-617`)**:
   - When `R=0`, `hat_latents = raw_latents`, so `L_rec` supervises incomplete encoder latents `h_m` against detached complete encoder latents `sg(h_m^*)` directly, cleanly testing whether complete-to-incomplete supervision remains beneficial without explicit cross-modal recovery (`R`).
