# AIDD Open Lab v4.0 — OpenADMET × Phare Bio Blind Challenge Technical Report

- **Author**: Xulin Chen (陈旭林 / `Leon S Kennedy` · `@Linxiushen`)
- **Public Contact**: `+86 17873585528` (`17873585528`) | `1787979356@qq.com`
- **Open-Source Repository**: https://github.com/Linxiushen/aidd-open-lab
- **Interactive Demo**: https://huggingface.co/spaces/Linxiushen/aidd-open-lab
- **Proprietary Data**: **No (`False`)** — 100% open public datasets (Phare Bio Challenge `train_raw`, ChEMBL35/37 via OpenADMET Data Catalogs, ExpansionRx, ASAP-Polaris) and Apache-2.0 open weights.

---

## 1. Key Architectural Breakthroughs in v4.0

1. **Exact Blind-Split Alignment (`Official Taylor–Butina Tanimoto ≥ 0.35`, `distThresh = 0.65`)**:
   - All 6,514 training compounds from the 2026-12-23 stereochemistry-corrected `pharebio-challenge-TRAIN_raw.csv` are clustered on 2,048-bit ECFP4 at `Tanimoto ≥ 0.35` (`RDKit Butina distThresh = 0.65` -> 2,084 clusters -> 5 `StratifiedGroupKFold` folds), eliminating analog leakage and matching the official blind test split 1:1.

2. **Pretrained Multi-Backbone Message-Passing Graph Neural Networks (`Chemprop v2` / `CheMeleon` / `MiniMol` / `Surrogate-ADME`)**:
   - Zero-shot domain priors and 2,048-dim graph encodings extracted from five Apache-2.0 OpenADMET foundation backbones: `herg-chemeleon-baseline` (7,977 ChEMBL37 compounds), `microsomal-clearance-chemeleon-v1` (5,086 ChEMBL35/ASAP/ExpansionRx compounds), `permeability-logd-ppb-chemeleon-baseline` (28,497 ChEMBL compounds), `minimol__s42.pt`, and `surrogate_adme__s42.pt`, alongside `DeepChem/ChemBERTa-77M-MTR` & `MLM`.
   - End-to-end 2-stage LP-FT (Linear-Probing then Fine-Tuning) of `CheMeleon-Hybrid-Tobit-MPNN` (`v4_stage2_mpnn_foundation.py`) and 5-backbone `PureGraphTobitNet` (`v4_stage2b_multibackbone_10240.py`).

3. **Tobit Asymmetric Hinge-L1 Loss Rescuing 3,463 Censored (`<` / `>`) Measurements**:
   - Incorporates all left- and right-censored observations in `train_raw` (including 1,493 `< 23.1` and 135 `> 1108.8` `HLM_CLint` compounds, 360 `<` `MDCK-MDR1_Papp`, 664 censored `PPB_fu`, and 811 censored `RPTEC_Cytotoxicity` measurements) via one-sided hinge-L1 penalties (`relu(pred - bound)` for `<`, `relu(bound - pred)` for `>`).

4. **Graph-Augmented In-Context Transformer (`TabICLv2`) + Multi-Topology/Pharmacophore GBDTs**:
   - Combines 1,162 clean RDKit + Mordred 2D/antibiotic-macrocycle descriptors and 6,823-dim count + `FCFP4` pharmacophore fingerprints across two orthogonal `TabICLv2` views (`tabicl_graph` & `tabicl_stack`), `Tobit-ResMLP`, `LightGBM-L1`, `XGBoost-L1`, and `CatBoost-MAE`.

5. **Analytic Gaussian-CDF Continuous-to-Ordinal hERG Calibration**:
   - Converts the 7-model continuous `hERG_Inhibition` ensemble ($\hat{\mu}_i, \hat{\sigma} = 18.03\%$) directly into exact physical tier probabilities across the $30\%$ and $70\%$ assay cutoffs via Gaussian CDFs ($\Phi((30-\hat{\mu}_i)/\sigma)$, $\Phi((70-\hat{\mu}_i)/\sigma)-\Phi((30-\hat{\mu}_i)/\sigma)$, $1-\Phi((70-\hat{\mu}_i)/\sigma)$), achieving **`Argmax MCC = 0.5462`** standalone and **`Nested Official-Butina MCC = 0.5564`** when fused with the 8 multi-class probability models (`beta = 0.55`, L2-regularized multipliers `[1.0, 1.08, 1.12]`).

---

## 2. Strict Official `Tanimoto ≥ 0.35` 5-Fold Cross-Validation Performance

### Track 1: ADME & RPTEC Regression (`Macro RAE = 0.6714`, `Macro Spearman ρ = 0.6476`)

| Endpoint | Best Single Model (`tabicl_graph`) RAE | 9-Model Nested-Butina RAE ↓ | Spearman ρ ↑ | R² ↑ |
|---|---:|---:|---:|---:|
| `HLM_CLint` ($\log_{10}$) | `0.7977` | **`0.7723`** | `0.5750` | `0.315` |
| `MDCK-MDR1_Papp` ($\log_{10}$) | `0.6621` | **`0.6443`** | `0.7004` | `0.426` |
| `PPB_fu` ($\log_{10}$) | `0.4866` | **`0.4627`** | `0.8496` | `0.646` |
| `RPTEC_Cytotoxicity` (linear) | `0.8251` | **`0.8061`** | `0.4655` | `0.249` |
| **Macro Average (`MA`)** | **`0.6929`** | **`0.6714`** | **`0.6476`** | **`0.409`** |

### Track 2: hERG Classification (`Nested Official-Butina MCC = 0.5564`)

| Model Component | Official-Butina Pure Argmax MCC ↑ |
|---|---:|
| `mpnn_chemeleon` (End-to-End Fine-Tuned D-MPNN) | `0.4654` |
| `tobit_resmlp` (5-Seed Multi-Task Tobit ResMLP) | `0.4992` |
| `lgb_cls` / `xgb_cls` (Graph + FCFP4/ECFP4 GBDT) | `0.5077` / `0.5079` |
| `mpnn_minimol` (5-Foundation Pure-Graph Tobit Net) | `0.5124` |
| `tabicl_graph` (`TabICLv2` on Foundation Graph + Mordred) | `0.5290` |
| `tabicl_stack` (`TabICLv2` Graph-Tabular Stacker) | `0.5380` |
| `analytic_inh_cdf` (7-Model Continuous Inhibition Gaussian CDF) | `0.5462` |
| **9-Source Grand Ensemble (Pure Argmax / Reg-Calibrated)** | **`0.5538` / `0.5564`** |
