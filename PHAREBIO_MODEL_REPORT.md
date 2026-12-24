# AIDD Open Lab v5.5 — OpenADMET × Phare Bio Blind Challenge Technical Report

- **Author**: Xulin Chen (陈旭林 / `Leon S Kennedy` · `@Linxiushen`)
- **Leaderboard Display Name**: `Xulin Chen - Linxiushen`
- **Public Contact / 合作与招聘联系**: `+86 17873585528` (`17873585528`) | `1787979356@qq.com`
- **Open-Source Repository**: https://github.com/Linxiushen/aidd-open-lab
- **Interactive Demo**: https://huggingface.co/spaces/Linxiushen/aidd-open-lab
- **Proprietary Data**: **No (`False`)** — 100% open public datasets (`pharebio-challenge-TRAIN_raw.csv`, ChEMBL35/37 via OpenADMET Data Catalogs, OpenADMET-ExpansionRx 7,618-compound experimental ADME set, ASAP-Polaris) and Apache-2.0 open weights.

---

## 1. Key Architectural Breakthroughs in v5.5

1. **Bayes-Optimal Posterior-Median & 99-Quantile Non-Parametric CDF `TabICLv2` (`v55_stage3_tabicl32_posterior_median.py`)**:
   - Because official regression scoring uses **Relative Absolute Error (`RAE`, exact L1 norm)**, standard posterior-mean (`L2`) predictions suffer systematic skew on heavy-tailed/bounded assays (`RPTEC_Cytotoxicity`, `HLM_CLint`). Extracting the exact **posterior predictive median (`output_type="median"`)** and **posterior interquartile uncertainty (`IQR`)** across three orthogonal in-context views reduced single-model RAE by **`-0.016` to `-0.035`** across all four endpoints (`MDCK-MDR1_Papp` single-model `0.6428`, `PPB_fu` single-model `0.4694`, `RPTEC_Cytotoxicity` single-model `0.8103`, `HLM_CLint` single-model `0.7885`).
   - For `hERG`, extracting **99 posterior quantiles (`0.01..0.99`)** on continuous `% inhibition` produces an exact non-parametric posterior CDF across the `30%` and `70%` cutoffs (`99-Quantile CDF MCC = 0.5441` standalone).

2. **Zero-Leakage 10-Endpoint OpenADMET-ExpansionRx Experimental Transfer + Cross-Cluster Tanimoto Kernel (`v55_stage1_expansion_transfer.py`)**:
   - Trained 5-fold `LightGBM-L1 + CatBoost-MAE` transfer ensembles across all **7,618 non-overlapping ExpansionRx compounds** (`LogD` CV `ρ = 0.9165`, `MBPB ρ = 0.8830`, `MPPB ρ = 0.8455`, `Caco-2 Efflux ρ = 0.8400`, `Caco-2 Papp A>B ρ = 0.8289`, `MLM CLint ρ = 0.8191`, `HLM CLint ρ = 0.7854`), yielding high-signal zero-shot priors on Phare Bio (`PPB_fu` vs `LogD ρ = -0.557` / `MPPB ρ = +0.551`; `MDCK-MDR1_Papp` vs `Caco-2 Papp ρ = +0.482` / `Efflux ρ = -0.393`), paired with strictly cross-cluster (`folds[nbr] != folds[i]`) multi-bandwidth Tanimoto Nadaraya-Watson kernel features.

3. **Uncompressed `35,698`-Dim Full-Resolution 12-Foundation MPNN Linear-L1 & Mercer Multi-Kernel SVRs (`v55_stage2_fullres_mpnn_and_dmpnn.py`)**:
   - Preserves 100% of the raw `12 × 2,048 = 24,576` graph channels from **12 pretrained Chemprop v2 / CheMeleon / 3D / Quantum foundation backbones** (`herg`, `clint`, `ppb_perm`, `minimol`, `surrogate_adme`, `pubchem`, `jazzy`, `e3fp`, `usrcat`, `whim`, `erg`, `osmordred`) + `6,823` multi-topology count fingerprints + `3,072` chiral fingerprints (`includeChirality=True` resolving 74 test stereoisomer pairs) + `1,162` Mordred/RDKit + `17` 3D ETKDGv3 conformer descriptors.
   - Trains full-dimensional `LinearSVR(epsilon=0.0)` and Mercer-PSD **Multi-Kernel `SVR` / `SVC`** (fusing 12-MPNN Cosine-RBF + Binary/Continuous Count-Tanimoto + Prior RBF), plus z-normalized two-stage LP-FT `MiniMol` and `Surrogate-ADME` D-MPNNs trained strictly on uncensored `=` L1 loss with auxiliary censor-boundary heads (eliminating Tobit truncation downward bias).

4. **Train-vs-Test Covariate Shift Adaptation (`Adversarial AUC = 0.8395`) & Global-Optimum HiGHS Simplex LP Level-2 Meta-Ensemble (`v55_finalize_exact_lp_and_herg.py`)**:
   - Accounts for literature-cluster forcing into `train` by de-leaking ChEMBL priors, estimating cluster-grouped importance weights $w_{\text{domain}}$, and solving **provably globally optimal Exact-L1 Simplex Linear Programs (`HiGHS`)** blended via Nested 5-Fold CV with a **Cross-Endpoint Quantile Meta-Stacker (`q = 0.5`)** and an **Uncertainty-Gated `CatBoost-MAE` Level-2 Meta-Tree** conditioned on `TabICLv2` posterior `IQR`.

---

## 2. Strict Official `Tanimoto ≥ 0.35` (`distThresh = 0.65`) 5-Fold Nested CV Results

### Track 1: ADME & RPTEC Regression (`Official Macro RAE = 0.6650`, `Test-Domain Macro RAE = 0.6682`, `Macro ρ = 0.6521`)

| Endpoint | v4.0 Nested RAE (Live LB `#17`, `0.68`) | v5.5 Best Single Model (`TabICLv2-Median`) | **v5.5 27-Model Nested Official RAE ↓** | **v5.5 Blind-Test-Domain RAE ↓** | Spearman ρ ↑ | R² ↑ |
|---|---:|---:|---:|---:|---:|---:|
| `HLM_CLint` ($\log_{10}$) | `0.7723` | `0.7885` | **`0.7695`** (`LP 0.7686`) | **`0.7810`** | `0.5812` | `0.323` |
| `MDCK-MDR1_Papp` ($\log_{10}$) | `0.6443` | `0.6428` | **`0.6352`** | **`0.6333`** | `0.7035` | `0.428` |
| `PPB_fu` ($\log_{10}$) | `0.4627` | `0.4694` | **`0.4552`** | **`0.4606`** | `0.8521` | `0.656` |
| `RPTEC_Cytotoxicity` (linear) | `0.8061` | `0.8103` | **`0.8002`** | **`0.7981`** | `0.4715` | `0.255` |
| **Macro Average (`MA`)** | `0.6714` | `0.6778` | **`0.6650`** | **`0.6682`** | **`0.6521`** | **`0.416`** |

### Track 2: hERG Classification (`Novel Blind-Test-Domain Nested MCC = 0.4958`, `Official Nested MCC = 0.5561`)

- **21 Calibrated Multi-Class Classifiers + 13-Model Exact-LP Continuous `hERG_Inhibition` (`RAE = 0.4643`) Heavy-Tailed Student-$t$ ($\nu=5$) CDF (`0.38`) + Non-Parametric 99-Quantile `TabICLv2` Posterior CDF (`0.10`)**.
- **Novel Non-ChEMBL Blind-Test-Domain Nested MCC**: **`0.4958`** (up **`+0.049`** over `v4.0` single-view baseline on novel antibiotic scaffolds!) | **All-Train Nested MCC**: **`0.5561`** (`Pure Argmax = 0.5554`).

---

## 3. Author & Collaboration Contact

- **Name**: 陈旭林（Xulin Chen / `Leon S Kennedy`）
- **Phone / 电话**: `17873585528` (`+86 17873585528`)
- **Email / 邮箱**: `1787979356@qq.com`
- **GitHub**: https://github.com/Linxiushen/aidd-open-lab
- **Hugging Face**: https://huggingface.co/Linxiushen
