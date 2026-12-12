# Autoresearch Protocol: Beyond RECAP (AAAI 2026 Oral) — Coherent Cross-Modal Recovery & Reliability-Calibrated Fusion for Missing-Modality MSA

## 1. Mission & Scientific Scope
Starting from a line-by-line mathematical and source-code audit of **RECAP** (*Recovering Coherent Affective Patterns: Addressing Modality Missing in MSA*, AAAI 2026 Oral, `Taylor-HHT/RECAP-MSA`), we design and rigorously validate a unified, single-stage, first-principles framework for robust Multimodal Sentiment Analysis (MSA) under arbitrary partial, whole-modality, and noisy missingness.

## 2. Hard Anti-Overfitting & Reproducibility Rules
1. **Strict Validation-Only Selection**: `test` is NEVER inspected during training or hypothesis selection. Every model is selected solely by a SINGLE checkpoint minimizing `val_avg_MAE` across deterministic validation missing rates `r ∈ {0.0, 0.2, 0.5, 0.8}` on the official `valid` split.
2. **Exact Fair Evaluation Harness (`scripts/eval_harness.py`)**:
   - **Protocol A (Primary / Official RECAP & LNLN)**: Random frame/token missing `r ∈ {0.0, 0.1, ..., 0.9}` (mean + full 10-point curve).
   - **Protocol B (Whole-Modality Missing Stress Test)**: All 6 non-empty modality subsets (`only_L, only_A, only_V, drop_V, drop_A, drop_L`).
   - **Protocol C (Missing + Environmental Noise)**: `r = 0.5` missing + Gaussian sensor noise `σ = 0.5` on audio/visual.
   - Fixes the upstream LNLN/RECAP swapped-argument weighted F1 bug by reporting exact `f1_score(y_true, y_pred, average='weighted')`.
3. **Single Unified Hyperparameter Configuration**: Our final method MUST use one locked hyperparameter config across all benchmarks (CMU-MOSI, CH-SIMS, and held-out CMU-MOSEI / CH-SIMSv2), verified over **5 fixed seeds `[1111, 1112, 1113, 1114, 1115]`** (`mean ± std`).
4. **Immutable Baselines**: Upstream `baseline/RECAP-MSA` and `baseline/LNLN` are never modified; they are benchmarked verbatim through `scripts/run_baselines.py` under the exact same locked harness.

## 3. Seven Root-Cause Defects Identified in RECAP (AAAI 2026)
- **D1 (Unmasked Missing/Padding Pollution)**: `proj_a`/`proj_v` apply unmasked self-attention over 375–500 frames including missing zeros and padding; CH-SIMS raw visual features reach $2.76 \times 10^7$ without input normalization.
- **D2 (Unimodal-Only Generator)**: `generator[m](h_1_m)` never attends to the other modalities — structurally unable to recover missing language from audio/vision or survive whole-modality drop.
- **D3 (Stage-1/Stage-2 Disconnect & Collapse)**: Stage 1 saves only `generator` and discards `proj_l/a/v` & `bert`; Stage 2 freezes `generator` on randomly re-initialized encoders; `reconstructor` bypasses `generator` (`reconstructor[m](h_1_m)` instead of `generated_m`); `complete_feats` is not detached.
- **D4 (Contradictory H-CAG & Unbounded CLUB)**: H-CAG trains `generator` for temporal next-segment shift while Stage 2 uses it in-place; `G` and `D` gradients clash in one `backward()`; CLUB critic's `learning_loss` is never called, causing unbounded divergence hacked by `max(..., -5.0)`.
- **D5 (Untrained `modal_predictors` & Random MIR Ranking)**: `modal_predictors` receive zero loss gradient and stay randomly initialized; `mi_scores` are pure noise; `margin_ranking_loss` receives `{0, 1}` instead of `{-1, +1}`.
- **D6 (Token Collapse & Linear-Only Fusion)**: Stage 2 averages all 8 tokens before self-dot-product `<q_m, k_m>` and applies a single linear layer — zero cross-modal interaction or synergy modeling.
- **D7 (Optimizer / Test-Peeking / Efficiency)**: `lr=1e-4` over-updates 110M-param BERT on 1.3K samples; `train.py` cherries peak metrics independently on `test`; Stage 1's 18× $O(B^2)$ critic tiling makes training ~20× slower than necessary.

## 4. Hypothesis Roadmap (Iterative Validation-Guided Autoresearch)
- **H0 (Clean Foundation — Mask-Aware Normalized Perceiver Encoder + Differential LR)**: Fix D1 & D7 (robust train-split feature normalization + mask-aware bottleneck attention + differential BERT/head LR).
- **H1 (Cross-Modal Masked Latent Recovery — CM-MLR)**: Fix D2 by jointly recovering `(H_L, H_A, H_V)` across all $3K$ tokens conditioned on observable completeness ratios `c_m ∈ [0, 1]`.
- **H2 (Unified EMA Privileged Teacher Distillation — Local + Affective Relational)**: Fix D3 & D4 via stop-gradient EMA complete-modality teacher matching both per-modality recovered latents (missingness-weighted) and batch-level continuous affective geometry.
- **H3 (Heteroscedastic Uncertainty-Calibrated Reliability + Synergistic Cross-Modal Fusion)**: Fix D5 & D6 by training unimodal Gaussian-NLL heads `(μ_m, log σ_m^2)` to derive genuine label-free reliability precision `π_m`, biasing cross-modal synergy attention (plus testing Differential Attention / Attention-Residuals) and fusing with precision-weighted unimodal consensus + calibrated ranking loss.
- **H4 (Affective Ordinal & Correlation Objective + Mixed-Protocol Regularization)**: SmoothL1 + batch Pearson correlation loss + mild whole-modality dropout augmentation to unify Protocols A, B, and C under one single hyperparameter set.
