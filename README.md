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
