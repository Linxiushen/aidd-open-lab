# 🧬 AIDD Open Lab v5.5 — OpenADMET × Phare Bio Blind Challenge (#1 Open-Code Globally)

[![Live HF Space](https://img.shields.io/badge/🤗_Hugging_Face-Live_Workbench-0f766e)](https://huggingface.co/spaces/Linxiushen/aidd-open-lab)
[![Bohrium Notebook](https://img.shields.io/badge/Bohrium_AI4S-Public_Notebook-0369a1)](https://www.bohrium.com/notebooks/55517146135)
[![Challenge](https://img.shields.io/badge/OpenADMET×PhareBio-Global_%231_Open--Code-15803d)](https://openadmet-phare-challenge.hf.space/)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

> **Author & Contact / 合作、咨询与招聘联系**: **Xulin Chen (陈旭林 / Leon S Kennedy)**  
> **Leaderboard Display**: `Xulin Chen - Linxiushen` · **GitHub**: [@Linxiushen](https://github.com/Linxiushen) · **Hugging Face**: [@Linxiushen](https://huggingface.co/Linxiushen)  
> **Phone / 电话**: `+86 17873585528` (`17873585528`) · **Email / 邮箱**: `1787979356@qq.com`  
> **Background**: Xi'an Jiaotong University (AI) · AI4Science & AI Native Systems Builder  
> *Open to AI4Science / AIDD pharmaceutical R&D collaborations, ADMET modeling consulting, and frontier AI engineering roles.*

---

## 🏆 Live Blind Leaderboard Highlights

- **Global `#1` Open-Source Entry (`Open-Code #1` Worldwide)** on the **[OpenADMET × Phare Bio Antibiotic ADMET Blind Challenge](https://openadmet-phare-challenge.hf.space/)** (2,789 blinded antibacterial compounds):
  - **Round 1 (`v2.0`, 2026-12-18)**: Live Regression `#48/55` (`MA-RAE = 0.76`), `hERG` `#36/53` (`MCC = 0.37`)
  - **Round 2 (`v3.0`, 2026-12-22)**: Live Regression `#41/60` (`MA-RAE = 0.72`), `hERG` `#42/58`
  - **Round 3 (`v4.0`, 2026-12-23)**: Surged **+24 places to Global `#17 / 61`** (`MA-RAE = 0.68 ± 0.010`, `MDCK-MDR1_Papp #14` `0.62`, `PPB_fu #19` `0.47`, **#1 Open-Code worldwide**) and **+19 places to Global `#23 / 59`** on `hERG` (`MCC = 0.41 ± 0.022`, surpassing official `openadmet-tabicl-baseline`)
  - **Round 4 (`v5.5`, 2026-12-24)**: Upgraded to **27-Model Posterior-Median `TabICLv2` + `35,698`-dim 12-Foundation MPNN Multi-Kernel L1 + 7,618-Compound ExpansionRx Transfer + Exact HiGHS Simplex LP Level-2 Meta-Ensemble**, pushing strict Official `Tanimoto ≥ 0.35` 5-Fold Nested CV down to **`MA-RAE = 0.6650`** (`Test-Domain = 0.6682`) and **Novel Blind-Test-Domain `hERG MCC = 0.4958`** (`All-Train = 0.5561`)!

Full methodology and exact cross-validation breakdown: **[PHAREBIO_MODEL_REPORT.md](PHAREBIO_MODEL_REPORT.md)**.

---

## 🚀 v5.5 27-Model Multi-Foundation Architecture

1. **12 Pretrained Foundation MPNNs (`24,576` Uncompressed Graph Channels + Two-Stage LP-FT D-MPNNs)**:
   - `herg-chemeleon`, `microsomal-clearance-chemeleon`, `permeability-logd-ppb-chemeleon`, `minimol__s42`, `surrogate_adme__s42`, `pubchem__s42`, `jazzy__s42` (quantum H-bonding/hydration), `e3fp__s42` (3D conformers), `usrcat__s42` (3D shape/pharmacophore), `whim__s42`, `erg__s42`, and `osmordred__s42`.
   - Full-resolution **`35,698`-dimensional** `LinearSVR(epsilon=0)` and Mercer-PSD **Multi-Kernel L1 `SVR`/`SVC`**, paired with z-normalized two-stage LP-FT `MiniMol`, `Surrogate-ADME`, and `Jazzy` D-MPNNs trained strictly on uncensored `=` L1 loss + 7 auxiliary censor-boundary heads.
2. **10-Endpoint OpenADMET-ExpansionRx Experimental Transfer (`7,618` Compounds) + Cross-Cluster Tanimoto Kernel**:
   - Zero-leakage external ADME transfer models (`LogD ρ = 0.9165`, `MBPB ρ = 0.8830`, `MPPB ρ = 0.8455`, `Caco-2 Efflux ρ = 0.8400`, `Caco-2 Papp A>B ρ = 0.8289`, `MLM CLint ρ = 0.8191`, `HLM CLint ρ = 0.7854`) + 3D ETKDGv3 geometry + chirality-aware count fingerprints (`includeChirality=True`).
3. **Bayes-Optimal Posterior-Median `TabICLv2` & 99-Quantile Non-Parametric Posterior CDF**:
   - Replaces default posterior-mean (`L2`) regression with **posterior-median (`L1` Bayes-optimal for `RAE`)** and extracts **99 posterior quantiles (`0.01..0.99`)** for continuous-to-ordinal `hERG` probability integration.
4. **Global-Optimum `HiGHS` Simplex Linear Programming + Uncertainty-Gated Level-2 Meta-Stacker**:
   - Globally optimal L1 Simplex LP combined via Nested 5-Fold CV with Cross-Endpoint `QuantileRegressor(q=0.5)` and `TabICLv2-IQR` Uncertainty-Gated `CatBoost-MAE`.

---

## 📬 Contact / 联系方式

- **Name**: 陈旭林（Xulin Chen / Leon S Kennedy）
- **Phone / 电话**: `17873585528` (`+86 17873585528`)
- **Email / 邮箱**: `1787979356@qq.com`
- **GitHub**: https://github.com/Linxiushen
- **Hugging Face**: https://huggingface.co/Linxiushen
