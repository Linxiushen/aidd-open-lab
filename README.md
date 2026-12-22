# 🧬 AIDD Open Lab — OpenADMET × Phare Bio Blind Challenge & Multi-Endpoint ADMET Workbench

[![Live HF Space](https://img.shields.io/badge/🤗_Hugging_Face-Live_Workbench-0f766e)](https://huggingface.co/spaces/Linxiushen/aidd-open-lab)
[![Bohrium Notebook](https://img.shields.io/badge/Bohrium_AI4S-Public_Notebook-0369a1)](https://www.bohrium.com/notebooks/55517146135)
[![Challenge](https://img.shields.io/badge/OpenADMET×PhareBio-Live_Leaderboard-15803d)](https://openadmet-phare-challenge.hf.space/)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

> **Author & Contact / 合作与招聘联系**: **Xulin Chen (陈旭林 / Leon S Kennedy)**  
> **GitHub**: [@Linxiushen](https://github.com/Linxiushen) · **Hugging Face**: [@Linxiushen](https://huggingface.co/Linxiushen)  
> **Phone / 电话**: `+86 17873585528` · **Email / 邮箱**: `1787979356@qq.com`  
> **Background**: Xi'an Jiaotong University (AI) · AI Native & AI4Science Engineer · Independent Builder (`MicroCat`)  
> *Open to AI4Science / AIDD research collaborations, pharmaceutical R&D partnerships, and AI Native engineering roles.*

---

## 🎯 Overview

**AIDD Open Lab** is a fully open-source, reproducible small-molecule drug discovery & ADMET prediction pipeline competing live on the **[OpenADMET × Phare Bio Antibiotic ADMET Blind Challenge](https://openadmet-phare-challenge.hf.space/)** (2,789 blinded antibacterial compounds evaluated across `HLM_CLint`, `MDCK-MDR1_Papp`, `PPB_fu`, `RPTEC_Cytotoxicity`, and `hERG_Tier`).

### 🔗 Public Assets
- **Interactive Online Workbench (HF Space)**: https://huggingface.co/spaces/Linxiushen/aidd-open-lab
- **Full-Screen Live App**: https://linxiushen-aidd-open-lab.static.hf.space/index.html
- **Bohrium Public Research Notebook**: https://www.bohrium.com/notebooks/55517146135
- **OpenADMET × Phare Bio Model Report**: [PHAREBIO_MODEL_REPORT.md](PHAREBIO_MODEL_REPORT.md)

---

## 🚀 v3.0 Multimodal Grandmaster Architecture

To solve **Taylor–Butina scaffold-cluster generalization** in polar/charged Gram-negative antibacterial chemical space, v3.0 combines **3 orthogonal model families**, **2 pretrained chemical foundation language models**, **censored-assay supervision (`TRAIN_raw.csv`)**, and **cross-endpoint stacking**:

### 1. Multimodal Feature Engineering
- **RDKit Full 2D Physicochemical & Electronic Descriptors (`217` raw -> `235` incl. ionization/SMARTS)**: `PEOE_VSA`, `SlogP_VSA`, `SMR_VSA`, `EState`, `BCUT2D`, `BertzCT`, formal charge, zwitterion flag, Gasteiger charge extrema, and 18 antibacterial/hERG pharmacophore SMARTS counts.
- **Multi-Topology Count Fingerprints (`5,799` dims + `128`-dim SVD)**: Count `ECFP4` (2048), Count `ECFP6` (1024), `AtomPair` (1024), `TopologicalTorsion` (512), `RDKitFP` (1024), and `MACCS` (167).
- **Pretrained Chemical Language Models (Apple M5 MPS)**:
  - `DeepChem/ChemBERTa-77M-MTR` (384 dims -> 64-dim SVD)
  - `seyonec/ChemBERTa-zinc-base-v1` (768 dims -> 64-dim SVD)
- **External Transfer-Stacked ADMET Priors (`10` dims)**: Pretrained on **10,231 real experimental compounds** (`openadmet/cyp-challenge-train-test` + `openadmet/openadmet-expansionrx-challenge-train-data`; 750-compound independent blind test **`CYP3A4 Spearman ρ = 0.8054`**).
- **Censored Assay Boundary Supervision (`pharebio-challenge-TRAIN_raw.csv`)**: Auxiliary `<LOQ` / `>ULOQ` binary classifiers trained strictly out-of-fold across all censored measurements (extra +14% to +45% labeled molecules per endpoint).

### 2. Three Orthogonal Model Families (Strict Taylor–Butina 5-Fold CV)
1. **Gradient Boosted & Random Trees**: `LightGBM-L1`, `LightGBM-Huber`, `XGBoost-L1`, `CatBoost-MAE`, `ExtraTrees`.
2. **Deep Multi-Task Neural Network (PyTorch MPS, 3-seed averaged)**: `MultiTaskADMETResMLP` jointly learning all 4 regression targets, continuous `hERG_Inhibition (%)`, discrete `hERG_Tier` (3-class), and 7 censored boundary logits.
3. **Tabular Foundation Model (Apple M5 MPS)**: **`TabICLv2`** (`TabICLRegressor` / `TabICLClassifier`) on two complementary high-signal dense feature views (`View A` & `View B`).

### 3. Metric-Aligned Level-2 Stacking & Calibration
- **Regression (`MA-RAE ↓`)**: Out-of-fold `SLSQP` optimization directly minimizing `RAE` in exact official scoring scales (`log10` for `HLM_CLint`, `MDCK-MDR1_Papp`, `PPB_fu`; linear for `RPTEC_Cytotoxicity`), followed by **Level-2 Cross-Endpoint Residual Stacking** and **Tanimoto Similarity-Gated kNN Residual Correction**.
- **hERG Classification (`MCC ↑`)**: Log-Loss optimal blending of 7 multiclass probability models fused with 6 continuous `hERG_Inhibition (%)` regressors mapped to Gaussian tier likelihoods, with **nested 5-fold CV class-multiplier calibration** maximizing `MCC`.

---

## 📊 Validation & Leaderboard Progress

### v3.0 Strict Taylor–Butina 5-Fold Cross-Validation Results

| Track / Endpoint | Scoring Scale | N (Train) | v3.0 Ensemble Primary Metric | Spearman ρ | Key Model Contributors |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`HLM_CLint`** | $\log_{10}$ | 3,629 | **RAE = 0.8055** ↓ | 0.5348 | `ResMLP-MT (56%)` + `TabICLv2 (35%)` + `CatBoost/XGB` |
| **`MDCK-MDR1_Papp`** | $\log_{10}$ | 1,961 | **RAE = 0.6823** ↓ | 0.6633 | `ResMLP-MT (61%)` + `TabICLv2 (23%)` + `CatBoost (16%)` |
| **`PPB_fu`** | $\log_{10}$ | 4,226 | **RAE = 0.5191** ↓ | **0.8118** | `ResMLP-MT (57%)` + `TabICLv2 (34%)` + `LightGBM (8%)` |
| **`RPTEC_Cytotoxicity`** | Linear | 5,698 | **RAE = 0.8022** ↓ | 0.4658 | `ResMLP-MT (47%)` + `XGBoost (33%)` + `CatBoost/TabICL` |
| **Regression Macro Avg (`MA`)** | — | — | **MA-RAE = 0.7023** ↓ | **0.6189** | 6-Model Orthogonal Blend |
| **`hERG_Tier` (3-class)** | Discrete | 6,479 | **Nested MCC = 0.5157** ↑ (Full `0.5263`) | — | `TabICLv2 (68%)` + `CatBoost (14%)` + `ResMLP-MT (10%)` + Continuous `hERG%` Hybrid |

### Live Leaderboard Progression (`@Linxiushen`)
- **Round 1 (v2.0, 2026-12-18)**: Regression `MA-RAE = 0.76` (#48/55), `hERG MCC = 0.37` (#36/53, beating official `lgbm` & `chemeleon` baselines)
- **Round 2 (v3.0, 2026-12-22)**: Upgraded with `TabICLv2` + `MultiTaskADMETResMLP` + `ChemBERTa-77M-MTR/MLM` + `CatBoost/XGB/LGB` + `TRAIN_raw` censored supervision — submitted to live leaderboard!

---

## 📬 Collaboration & Contact

Interested in collaborating on **AIDD / AI4Science**, **open-source biomedical Agents**, or **AI Native Engineering**? Reach out directly:

- **Name**: 陈旭林（Xulin Chen / Leon S Kennedy）
- **Phone / 电话**: `17873585528` (`+86 17873585528`)
- **Email / 邮箱**: `1787979356@qq.com`
- **GitHub**: https://github.com/Linxiushen
- **Hugging Face**: https://huggingface.co/Linxiushen
