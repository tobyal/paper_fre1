# CARE-MSA & CARE-MSA-DeID: First-Principles Missing-Modality MSA

End-to-end first-principles research study starting from a line-by-line code and mathematical audit of **RECAP (AAAI 2026 Oral)** (*Recovering Coherent Affective Patterns: Addressing Modality Missing in MSA*), introducing:
1. **CARE-MSA**: A single-stage, zero-leakage, calibrated missing-modality multimodal sentiment analysis framework (**1.93–2.30M non-BERT parameters**, **1/45×** of RECAP's 86.6M, **7.4–14.2× faster** training, **3.0–3.4× lower VRAM**).
2. **CARE-MSA-DeID**: A missing-aware dynamic visual temporal difference/utterance-centered stem + dual-branch training-only Visual Speaker-Identity GRL that resolves the **99.84% Speaker-Identity Shortcut Trap** of frozen visual SSL backbones (`MARLIN-ViT-base`, `FER-ViT-base`) on speaker-disjoint CMU-MOSI.

📄 **Full Research Report**: [CARE_MSA_RECAP_RESEARCH_REPORT.md](./CARE_MSA_RECAP_RESEARCH_REPORT.md)  
📋 **Autoresearch Protocol & RECAP Defect Audit**: [PROGRAM.md](./PROGRAM.md)

## Headline Results (Strict Zero-Leakage Validation-Only Selection)

| Benchmark / Setting | Method | Seeds | Proto A MAE ↓ | Proto A Corr ↑ | Proto B MAE ↓ | Proto C MAE ↓ | Non-BERT Params |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **CH-SIMS** | RECAP (AAAI'26) | 3 | `0.5221 ± 0.0287` | `0.3614 ± 0.1320` | `0.5564 ± 0.0150` | `0.5192 ± 0.0303` | `86.64M` |
| **CH-SIMS** | LNLN (NeurIPS'24) | 3 | `0.5095 ± 0.0078` | `0.4001 ± 0.0267` | `0.5194 ± 0.0120` | `0.5145 ± 0.0058` | `7.11M` |
| **CH-SIMS** | **CARE-MSA (Ours)** | 5 | **`0.4196 ± 0.0010`** | **`0.5834 ± 0.0051`** | **`0.4686 ± 0.0054`** | **`0.4421 ± 0.0119`** | **`2.30M`** |
| **CMU-MOSEI (Held-Out)** | LNLN (NeurIPS'24) | 1 | `0.6709` | `0.5908` | `0.6989` | `0.6807` | `6.48M` |
| **CMU-MOSEI (Held-Out)** | **CARE-MSA (Ours)** | 3 | **`0.6269 ± 0.0021`** | **`0.6330 ± 0.0022`** | **`0.6663 ± 0.0011`** | **`0.6317 ± 0.0045`** | **`1.93M`** |
| **CMU-MOSI (Legacy)** | RECAP (AAAI'26) | 3 | `1.1005 ± 0.0186` | `0.5171 ± 0.0238` | `1.1240 ± 0.0160` | `1.1390 ± 0.0109` | `86.61M` |
| **CMU-MOSI (Legacy)** | **CARE-MSA (Ours)** | 5 | **`1.0596 ± 0.0203`** | **`0.5282 ± 0.0167`** | **`1.1043 ± 0.0165`** | **`1.1127 ± 0.0229`** | **`1.93M`** |
| **MOSI + HuBERT-base** | RECAP (AAAI'26) | 1 | `1.1016` | `0.5173` | `1.1777` | `1.0923` | `86.6M` |
| **MOSI + HuBERT-base** | **CARE-MSA (Ours)** | 3 | **`1.0084 ± 0.0058`** | **`0.5909 ± 0.0002`** | **`1.0386 ± 0.0039`** | `1.0969 ± 0.0193` | **`2.32M`** |
| **MOSI + HuBERT + MARLIN** | CARE-MSA (No-DeID) | 3 | `1.1012 ± 0.0388` | `0.5474 ± 0.0071` | `1.1090 ± 0.0342` | `1.1111 ± 0.0148` | `2.71M` |
| **MOSI + HuBERT + MARLIN** | **CARE-MSA-DeID (Ours)** | 3 | **`1.0311 ± 0.0187`** | **`0.5797 ± 0.0089`** | **`1.0369 ± 0.0169`** | **`1.1082 ± 0.0410`** | **`2.58M`** |
| **MOSI + HuBERT + FER-768d** | **CARE-MSA-DeID (Ours)** | 3 | **`1.0180 ± 0.0089`** | **`0.5829 ± 0.0069`** | **`1.0252 ± 0.0090`** | **`1.0758 ± 0.0204`** | **`2.58M`** |

## Repository Structure

```text
.
├── CARE_MSA_RECAP_RESEARCH_REPORT.md   # Full 12-section research report
├── PROGRAM.md                          # RECAP defect diagnosis & Autoresearch protocol
├── exp_code/
│   ├── care_msa.py                     # Core CARE-MSA architecture & beta-NLL/distillation losses
│   ├── train_care.py                   # Locked flagship trainer & 8-factor ablation presets
│   ├── care_deid.py                    # CARE-MSA-DeID (Dynamic Delta + Dual-Branch Visual-GRL)
│   ├── care_star.py                    # Baseline-MMT & Wave-5 exploration variants
│   └── care_v4.py                      # Wave-4 exploration archive (falsified LLRD/CA-InfoNCE)
├── scripts/
│   ├── eval_harness.py                 # Immutable zero-leakage 3-protocol evaluation harness
│   ├── run_baselines.py                # Faithful runner for untouched RECAP & LNLN repos
│   ├── extract_mosi_ssl.py             # HuBERT-base & MARLIN-ViT-base feature extraction
│   ├── extract_fer_vit.py              # FER-ViT-base (768d CLS & 7d logits) extraction
│   ├── audit_reliability.py            # Label-free reliability & uncertainty calibration audit
│   ├── bench_efficiency.py             # Parameter, latency, and peak VRAM benchmark
│   └── summarize_{all,ssl,deid}.py     # Reproducible aggregation & Welch t-test scripts
└── results/                            # Complete raw & aggregated JSON experiment archives
```

## Quick Reproduction

```bash
# Flagship CARE-MSA on CH-SIMS
python exp_code/train_care.py --preset v3_mlm_lnlnsched --dataset sims --seed 1111 --out results/repro_sims.json

# CARE-MSA on CMU-MOSI with HuBERT-base audio
python exp_code/train_care.py --preset v3_mlm_lnlnsched --dataset mosi_hubert --seed 1111 --out results/repro_mosi_hubert.json

# CARE-MSA-DeID (Dynamic Delta + Visual-GRL) on HuBERT + MARLIN
python exp_code/care_deid.py --preset deid_delta_grl --dataset mosi_ssl --seed 1111 --out results/repro_deid_mosi_ssl.json
```

---

## Controlled Model Convergence Study (Phase 0–3 & Frozen One-Shot Evaluation)

To rigorously isolate which mechanisms genuinely drive missing-modality robustness (independent of foundation engineering or test-set selection bias), we conducted a strictly validation-only **Controlled Model Convergence** study (**120 validation-only runs**: Phase 1 $2^3$ full factorial, Phase 2 internal mechanism dissection P2A–P2C + 5-seed confirmation P2D, Phase 3 MOSEI 3-seed validation transfer), followed by a single **One-Shot Frozen Test-Set Evaluation** across **62 frozen checkpoints** (`Protocol A / B / C`, exact match to `eval_harness.py`).

### Convergence Reports & Protocols
- 📋 **Convergence Protocol**: [CONVERGENCE_PROGRAM.md](./CONVERGENCE_PROGRAM.md)
- 📊 **Phase 0 & Phase 1 Report** ($2^3$ Full Factorial & Repository Audit): [results/convergence/PHASE1_CONVERGENCE_REPORT.md](./results/convergence/PHASE1_CONVERGENCE_REPORT.md)
- 🔬 **Phase 2 Report** (P2A–P2C Internal Dissection & 5-Seed Validation Confirmation): [results/convergence/PHASE2_CONVERGENCE_REPORT.md](./results/convergence/PHASE2_CONVERGENCE_REPORT.md)
- 🏁 **Phase 3 & Final Frozen Test Report** (MOSEI 3-Seed Validation + Protocol A/B/C Test Tables & Figures): [results/convergence/FINAL_EVALUATION_REPORT.md](./results/convergence/FINAL_EVALUATION_REPORT.md)

### Frozen One-Shot Test-Set Summary (Protocol A / B / C, Apples-to-Apples)

| Dataset (Seeds) | Method | Active Non-BERT | Proto A MAE ↓ | Proto A High ↓ | Proto A Corr ↑ | Proto B MAE ↓ | Proto C Noisy ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **CMU-MOSI (5s)** | `C000` (Foundation) | `1.53M` | `1.0661 ± 0.0375` | `1.3276` | `0.5407` | `1.1161` | `1.1390` |
| **CMU-MOSI (5s)** | `P2A_C100_plain` | `1.80M` | `1.0688 ± 0.0193` | `1.3288` | `0.5380` | `1.1026` | `1.1765` |
| **CMU-MOSI (5s)** | `CARE-Lite` (`P2B_C011_comp_rec`) | `1.63M` | `1.0571 ± 0.0221` | `1.3099` | `0.5393` | `1.1042` | `1.1140` |
| **CMU-MOSI (5s)** | **`C111` (Full CARE-MSA)** | `1.93M` | **`1.0466 ± 0.0122`** | **`1.2927`** | **`0.5424`** | **`1.0885`** | **`1.0929`** |
| **CH-SIMS (5s)** | `C000` (Foundation) | `1.89M` | `0.4328 ± 0.0054` | `0.4993` | `0.5552` | `0.4695` | `0.4562` |
| **CH-SIMS (5s)** | **`P2A_C100_plain`** | `2.16M` | **`0.4170 ± 0.0050`** | **`0.4786`** | **`0.5884`** | **`0.4641`** | `0.4593` |
| **CH-SIMS (5s)** | `CARE-Lite` (`P2B_C011_comp_rec`) | `2.00M` | `0.4258 ± 0.0061` | `0.4861` | `0.5764` | `0.4661` | `0.4515` |
| **CH-SIMS (5s)** | `C111` (Full CARE-MSA) | `2.30M` | `0.4237 ± 0.0101` | `0.4846` | `0.5829` | `0.4657` | **`0.4470`** |
| **CMU-MOSEI (3s)** | `C000` (Foundation) | `1.57M` | `0.6297 ± 0.0008` | `0.7334` | `0.6278` | `0.6710` | `0.6324` |
| **CMU-MOSEI (3s)** | `CARE-Lite` (`P2B_C011_comp_rec`) | `1.68M` | `0.6265 ± 0.0043` | `0.7298` | `0.6346` | `0.6676` | `0.6352` |
| **CMU-MOSEI (3s)** | **`C111` (Full CARE-MSA)** | `1.97M` | **`0.6257 ± 0.0038`** | **`0.7277`** | **`0.6348`** | **`0.6654`** | **`0.6302`** |

### Publication Figures
- ![Protocol A Curves](./results/convergence/figures/fig1_protocolA_curves.png)
- ![Protocol B Modality Subsets](./results/convergence/figures/fig2_protocolB_subsets.png)
- ![R×U Conflict and Cross-Benchmark Gains](./results/convergence/figures/fig3_mechanism_and_gains.png)

### Phase 4: Mechanistic Diagnosis (4A) & Architecture Refinement (4B)
- 📋 **Phase 4 Protocol**: [PHASE4_PROGRAM.md](./PHASE4_PROGRAM.md)
- 🔍 **Repository & Checkpoint Audit** (50/50 consistent): [results/convergence/phase4/audit/phase4_repository_audit.md](./results/convergence/phase4/audit/phase4_repository_audit.md)
- 🧪 **Phase 4A Mechanistic Report** (Calibration, Dependency, Reconstruction, Scale-Aware Noise): [results/convergence/phase4/PHASE4A_MECHANISM_REPORT.md](./results/convergence/phase4/PHASE4A_MECHANISM_REPORT.md)
- 🏁 **Phase 4B Refinement Report** (`F01 / F02 / F03` 12 validation-only runs & H1/H2/H3 verdicts): [results/convergence/phase4/PHASE4_REFINEMENT_REPORT.md](./results/convergence/phase4/PHASE4_REFINEMENT_REPORT.md)

| Config (2-Seed Val) | Recovery | Supervision | Uncertainty Source | MOSI Val MAE ↓ | CH-SIMS Val MAE ↓ | Avg vs `C111` |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| `C111` (Ref) | Original CM-MLR | Full (`comp+rec+distill+rel`) | Post-Recovery | `1.0292 ± 0.0118` | `0.4234 ± 0.0060` | `0.00%` |
| `CARE-Lite` (Ref) | None (`R=0`) | `comp+rec` | Modality-Isolated | `1.0318 ± 0.0028` | `0.4171 ± 0.0039` | `-0.63%` |
| `F01` | Original CM-MLR | `comp+rec` | Post-Recovery | `1.0303 ± 0.0122` | `0.4221 ± 0.0074` | `-0.12%` |
| **`F02`** | **Plain Recovery** | **`comp+rec`** | **Post-Recovery** | **`1.0215 ± 0.0160`** | **`0.4171 ± 0.0034`** | **`-1.13%`** |
| `F03` | Plain Recovery | `comp+rec` | Pre-Recovery (Isolated) | `1.0457 ± 0.0033` | **`0.4151 ± 0.0046`** | `-0.19%` |

### Phase 5: Core Mechanism Convergence & Minimal Effective Architecture (Val-Only)
- **Report**: [`results/convergence/phase5/PHASE5_CONVERGENCE_REPORT.md`](results/convergence/phase5/PHASE5_CONVERGENCE_REPORT.md)
- **Implementation**: `exp_code/care_minimal.py`, `exp_code/train_minimal.py`, `configs/convergence/phase5/G01..G05.json`
- **Diagnostics & Benchmarks**: `scripts/phase5a_inference_ablation.py`, `scripts/phase5a_branch_and_grad.py`, `scripts/preflight_phase5.py`, `scripts/run_phase5.py`, `scripts/summarize_phase5.py`
- **Summary Artifacts**: `results/convergence/phase5/phase5_summary.json`, `results/convergence/phase5/phase5_paired_comparisons.csv`, `results/convergence/phase5/phase5_complexity_summary.csv`, `results/convergence/phase5/ledger.csv`

### Phase 6: Final Performance Validation & Core Mechanism Confirmation (`G02` vs `G06` & External Baselines)
- **Report**: [`results/convergence/phase6/PHASE6_FINAL_REPORT.md`](results/convergence/phase6/PHASE6_FINAL_REPORT.md)
- **Key Artifacts**: `results/convergence/phase6/overall_performance.csv`, `core_ablation.csv`, `branch_predictability.csv`, `cross_modal_intervention.csv`, `missing_branch_contribution.csv`, `preprocessing_control.csv`, `SHA256SUMS`

### Phase 7: Branch Supervision & Fusion Sensitivity Verification (`G07` vs `G03` vs `G02`)
- **Report**: [`results/convergence/phase7/PHASE7_FINAL_REPORT.md`](results/convergence/phase7/PHASE7_FINAL_REPORT.md)
- **Reproducibility**: [`results/convergence/phase7/REPRODUCE.md`](results/convergence/phase7/REPRODUCE.md)
- **Key Artifacts**: `results/convergence/phase7/overall_performance.csv`, `branch_predictability.csv`, `branch_consistency.csv`, `fusion_sensitivity.csv`, `SHA256SUMS`

### Phase 8: Branch Sentiment Supervision Target Verification on CH-SIMS (`G07` vs `G08` vs `G03`)
- **Report**: [`results/convergence/phase8/PHASE8_FINAL_REPORT.md`](results/convergence/phase8/PHASE8_FINAL_REPORT.md)
- **Config & Scripts**: `configs/convergence/phase8/G08.json`, `scripts/preflight_phase8.py`, `scripts/eval_and_analyze_phase8.py`
- **Summary Artifacts**: `results/convergence/phase8/overall_performance.csv`, `branch_target_comparison.csv`, `missing_branch_predictability.csv`, `sentiment_conflict_analysis.csv`, `branch_consistency.csv`, `fusion_sensitivity.csv`, `paired_comparisons_by_seed.csv`, `phase8_summary.json`, `SHA256SUMS`
