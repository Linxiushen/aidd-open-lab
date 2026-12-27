# AIDD Open Lab v6.0 — OpenADMET × Phare Bio Blind Challenge Technical Report

- **Author**: Xulin Chen (陈旭林 / `Leon S Kennedy` · `@Linxiushen`)
- **Leaderboard Display Name**: `Xulin Chen - Linxiushen`
- **Public Contact / 合作、咨询与招聘联系**: `+86 17873585528` (`17873585528`) | `1787979356@qq.com`
- **Open-Source Repository**: https://github.com/Linxiushen/aidd-open-lab
- **Interactive Demo**: https://huggingface.co/spaces/Linxiushen/aidd-open-lab
- **Proprietary Data**: **No (`False`)** — 100% open public datasets (`pharebio-challenge-TRAIN_raw.csv`, OpenADMET Data Catalogs, ChEMBL35/37, OpenADMET-ExpansionRx, OpenADMET-pKa, Biogen Public ADME, AstraZeneca PPB, NCATS/TDC PAMPA/HLM/LD50/DILI/Ames/hERG-Karim/hERG-Central 306k, MoleculeNet Tox21 & ClinTox, ASAP-Polaris) and Apache-2.0 open weights.

---

## 1. Key Architectural Breakthroughs in v6.0

1. **154,774-Compound Zero-Leakage Public Megapool Transfer (`26` New Biological Assay Priors, `v6_stage1_megapool_transfer_priors.py`)**:
   - Every external compound sharing a connectivity InChIKey with ANY Phare Bio `train` or `test` molecule (`3,711` overlaps) is strictly removed prior to external model training to guarantee zero target leakage and zero literature-cluster domain distortion.
   - **Cellular Cytotoxicity & Renal Mitochondrial Stress (`11` Priors targeting `RPTEC_Cytotoxicity`)**: `Tox21_SR_MMP` (Mitochondrial Membrane Potential disruption — 5-fold `AUC = 0.9246`, #1 zero-shot external correlate of renal proximal tubule `RPTEC_Cytotoxicity` at `ρ = +0.336`), `Tox21_SR_p53` (`AUC = 0.8676`), `Tox21_SR_ARE` (`AUC = 0.8508`), `Tox21_SR_ATAD5` (`AUC = 0.9010`), `Tox21_NR_AhR` (`AUC = 0.9108`), `ClinTox_CT_TOX` (`AUC = 0.9271`), `TDC_LD50` (`ρ = 0.7705`), `TDC_DILI` (`AUC = 0.8992`), and `TDC_Ames` (`AUC = 0.9107`).
   - **Industrial Exact-Assay ADME & Acid/Base Ionization (`10` Priors)**: `Biogen_HLM_CLint` (`ρ = 0.7074`), `Biogen_RLM_CLint` (`ρ = 0.7314`), `TDC_HLM_Stab` (`AUC = 0.8817`), `Biogen_MDCK_ER` (`ρ = 0.7572`), `ASAP_MDCK_Papp` (`ρ = 0.8461`), `Biogen_hPPB` (`ρ = 0.7353`, zero-shot `ρ = +0.662` on Phare Bio `PPB_fu`!), `TDC_PPBR_AZ` (zero-shot `ρ = +0.658`), and `OpenADMET_pKa`.
   - **306,893-Compound `hERG-Central` + `Karim` Experimental Ion-Channel Priors (`5` Priors)**: `hERGCentral_10uM` & `1uM` continuous `% inhibition` + `hERGCentral_Cls` (`AUC = 0.9088`) + `TDC_hERG_Karim` (`12,954` compounds, `AUC = 0.9258`, zero-shot `|ρ| = 0.607` on Phare Bio `hERG_Inhibition`!).

2. **18 Pretrained Foundation MPNNs (`36,864` Raw Graph Channels) + `MoLFormer-XL` (`1.1B`-Molecule Rotary Transformer) + `48,794`-Dim Multi-Kernel & Hill-Logit Probes (`v6_stage2_18mpnn_49k_hill_and_cyp7_dmpnn.py`)**:
   - Expands our MPNN backbone fleet to **18 distinct pretrained graph encoders** by adding 6 official OpenADMET supervised MPNNs: **7-Isoform Human `CYP450` Metabolism (`cyp7_v2`)**, **`5-HT2B` off-target cardiotoxicity (`ht2b_v1`)**, **`AhR` (`ahr_v1`)**, **`PXR` (`pxr_v1`)**, **`MiniMol-LogD`**, and **`MiniMol-MPBP`**, plus **`ibm-research/MoLFormer-XL-both-10pct`** (`768-d`), alongside end-to-end two-stage LP-FT fine-tuning of `CYP7SpecialistDMPNN`, `MiniMol-DMPNN`, `Surrogate-DMPNN`, and `Jazzy-DMPNN`.
   - **Physical Hill-Logit Dose-Response Linearization for `RPTEC_Cytotoxicity` & `PPB_fu`**: Transforms bounded percentage cytotoxicity $y \in (0, 100)$ into Hill-Logit space $z = \ln\frac{p}{1-p}$ (where sigmoidal concentration-response curves are linear in $\log \text{IC}_{50}$) and exploits quantile equivariance $\text{median}(100\,\sigma(Z)) = 100\,\sigma(\text{median}(Z))$ under **Posterior-Median `TabICLv2`** and **`48,794`-dim Multi-Kernel L1 SVR** (`RPTEC` single-model `0.8064`, ensemble **sub-`0.80` at `0.7990` / Test-Domain `0.7971`**!).

3. **38-Model Global-Optimum `HiGHS` Simplex LP + Log-Geometric Anti-Shrinkage Expected-MCC `hERG` Decoder (`v6_stage4_gbdt_and_expected_mcc_lp_blend.py`)**:
   - Combines 38 orthogonal regression models via inner-nested **`HiGHS` Linear Programming Simplex L1** + **Uncertainty-Gated (`TabICLv2` Posterior `IQR`) `CatBoost-MAE` Level-2 Meta-Tree**.
   - Combines 30 `hERG` sources (**24 Multi-Class Classifiers via 50/50 Linear + Log-Geometric Pooling** + **19-Model Exact-LP Continuous `hERG_Inhibition` (`RAE = 0.4609`) Heavy-Tailed Student-$t$ CDF (`0.32`)** + **5-View Non-Parametric 99-Quantile `TabICLv2` Posterior CDF (`0.16`)**), counteracting 5-fold ensemble majority-class probability shrinkage on novel non-ChEMBL antibiotic scaffolds.

---

## 2. Strict Official `Tanimoto ≥ 0.35` (`distThresh = 0.65`) 5-Fold Nested CV Results

### Track 1: ADME & RPTEC Regression (`Official Macro RAE = 0.6637`, `Test-Domain Macro RAE = 0.6672`, `Macro ρ = 0.6530`)

| Endpoint | v4.0 CV (LB `0.68`) | v5.5 CV (LB `0.67`, `#1 Open-Code`) | v6.0 Best Single Model | **v6.0 38-Model Nested Official RAE ↓** | **v6.0 Blind-Test-Domain RAE ↓** | Spearman ρ ↑ | R² ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `HLM_CLint` ($\log_{10}$) | `0.7723` | `0.7695` | `0.7838` | **`0.7689`** (`LP 0.7683`) | **`0.7802`** | `0.5824` | `0.324` |
| `MDCK-MDR1_Papp` ($\log_{10}$) | `0.6443` | `0.6352` | `0.6424` | **`0.6335`** | **`0.6324`** | `0.7039` | `0.425` |
| `PPB_fu` ($\log_{10}$) | `0.4627` | `0.4552` | `0.4674` | **`0.4535`** | **`0.4593`** | `0.8528` | `0.657` |
| `RPTEC_Cytotoxicity` (linear) | `0.8061` | `0.8002` | `0.8064` | **`0.7990`** | **`0.7971`** | `0.4729` | `0.254` |
| **Macro Average (`MA`)** | `0.6714` | `0.6650` | `0.6750` | **`0.6637`** | **`0.6672`** | **`0.6530`** | **`0.415`** |

### Track 2: hERG Classification (`Official Nested MCC = 0.5636`, `Novel Blind-Test-Domain Nested MCC = 0.4967`)

- **19-Model Continuous `hERG_Inhibition` Exact-LP Ensemble**: `RAE = 0.4609` -> Standalone Student-$t$ CDF `All-MCC = 0.5607`, `Novel-Domain MCC = 0.4961`.
- **5-View Non-Parametric 99-Quantile `TabICLv2` Posterior CDF**: Standalone `All-MCC = 0.5566`.
- **30-Source Log-Geometric Anti-Shrinkage Grand Ensemble**: **`Official Nested MCC = 0.5636`** (`Pure Argmax = 0.5594`, `+0.0075` over `v5.5`) | **`Novel Non-ChEMBL Blind-Test-Domain Nested MCC = 0.4967`** (`High-P(test) MCC = 0.4715`).

---

## 3. Author & Collaboration Contact

- **Name**: 陈旭林（Xulin Chen / `Leon S Kennedy`）
- **Phone / 电话**: `17873585528` (`+86 17873585528`)
- **Email / 邮箱**: `1787979356@qq.com`
- **GitHub**: https://github.com/Linxiushen/aidd-open-lab
- **Hugging Face**: https://huggingface.co/Linxiushen
