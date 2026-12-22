# OpenADMET × Phare Bio Blind Challenge — Model Report (`MicroCat` / `Linxiushen`)

- **Team / Alias**: `MicroCat`
- **Author**: Xulin Chen (`Leon S Kennedy`, Hugging Face: `@Linxiushen`)
- **Open-Source Repository & Interactive Workbench**: https://huggingface.co/spaces/Linxiushen/aidd-open-lab
- **Proprietary Data Used**: **No (`False`)** — Trained strictly on open-source datasets (`openadmet/pharebio-challenge-train-test`, `openadmet/cyp-challenge-train-test`, and `openadmet/openadmet-expansionrx-challenge-train-data`).

---

## 1. Molecular Representation & Cross-Dataset Transfer Stacking (3,269 Dimensions)

Each molecule is standardized via `RDKit (2026.09)` and represented by a **3,269-dimensional multi-scale feature vector**:
1. **Count-based Morgan Fingerprints (`ECFP4`, radius=2, 2,048 dims)**: $\log(1 + \text{count})$ transformed to preserve stoichiometry of repeated pharmacophores.
2. **Count-based Morgan Fingerprints (`ECFP6`, radius=3, 1,024 dims)**: $\log(1 + \text{count})$ transformed to capture wider ring-system environments.
3. **MACCS Structural Keys (`167 dims`)**: Substructure pharmacophore indicators.
4. **2D Physicochemical & Electronic Descriptors (`20 dims`)**: `MolWt`, `ExactMolWt`, `Crippen cLogP`, `MolMR` (molar refractivity), `TPSA`, `LabuteASA`, `HBD`, `HBA`, `RotatableBonds`, aromatic/aliphatic/saturated ring counts, `FractionCSP3`, `BertzCT` complexity, `HallKierAlpha`, Delaney `ESOL LogS`, and `Bickerton QED`.
5. **10-Dimensional Transfer-Stacked ADMET Priors**: Out-of-domain predictions from our pre-trained heterogeneous ensembles on **10,231 public experimental compounds** (`CYP1A2`, `CYP2C9`, `CYP2D6`, `CYP3A4` pIC50 from OpenADMET CYP, and `LogD`, `KSOL`, `HLM CLint`, `MLM CLint`, `Caco-2 Papp`, `MPPB` from OpenADMET-ExpansionRx).

---

## 2. Track 1: ADME & RPTEC Regression (Metric-Aligned `RAE` Optimization)

- **Scale Alignment**: Following the challenge specification, `HLM_CLint`, `MDCK-MDR1_Papp`, and `PPB_fu` are modeled directly in exact $\log_{10}(y)$ space and mapped back via $10^{\hat{z}}$ (strictly $>0$), while `RPTEC_Cytotoxicity` is modeled in linear space.
- **Heterogeneous L1/L2 Ensemble**: Combines `LightGBM (objective="regression_l1")`, `LightGBM (objective="regression" L2)`, `ExtraTreesRegressor`, and `RandomForestRegressor` across 5-Fold Cross-Validation.
- **Direct `RAE` Blending**: Out-of-fold predictions are blended using constrained `SLSQP` optimization directly minimizing the official primary metric **Relative Absolute Error (`RAE`)**.

---

## 3. Track 2: hERG Classification (Continuous-Potency Assisted `MCC` Calibration)

- **Dual-Path Hybrid Modeling**: Exploits both the discrete `hERG_Tier` (`0, 1, 2`) labels and the continuous experimental `hERG_Inhibition (%)` measurements provided in the training set:
  1. **Multiclass Probability Path**: `LightGBM (multiclass)` + `ExtraTreesClassifier` + `RandomForestClassifier`.
  2. **Continuous Inhibition Regression Path**: `LightGBM (L1 + L2)` trained on clipped continuous `hERG_Inhibition (%)` and projected onto Gaussian soft class likelihoods centered at the `<30%`, `30–70%`, and `≥70%` assay tiers.
- **Direct `MCC` Decision Calibration**: Class-prior multipliers and path-mixing weights are calibrated on 5-Fold Stratified Out-of-Fold predictions to directly maximize **Matthews Correlation Coefficient (`MCC`)**.

---

## 4. 5-Fold Cross-Validation Performance Summary

### A. Track 1 — ADME & RPTEC Regression (5-Fold CV)
| Endpoint | Scoring Scale | Train N | **5-Fold RAE (Primary ↓)** | 5-Fold MAE | 5-Fold $R^2$ | **5-Fold Spearman $\rho$** | Blend Weights (LGB-L1 / LGB-L2 / ET / RF) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`HLM_CLint`** | $\log_{10}$ | 3,629 | **0.8299** | 0.2586 | 0.259 | **0.5094** | `[0.444, 0.381, 0.174, 0.000]` |
| **`MDCK-MDR1_Papp`** | $\log_{10}$ | 1,961 | **0.7082** | 0.3389 | 0.322 | **0.6397** | `[0.843, 0.011, 0.146, 0.000]` |
| **`PPB_fu`** | $\log_{10}$ | 4,226 | **0.5482** | 0.1610 | 0.571 | **0.7842** | `[0.560, 0.440, 0.000, 0.000]` |
| **`RPTEC_Cytotoxicity`** | Linear | 5,698 | **0.7990** | 12.16 | 0.275 | **0.4761** | `[0.499, 0.151, 0.350, 0.000]` |
| **Macro Average (`MA`)** | — | — | **0.7213** | — | 0.357 | **0.6024** | — |

### B. Track 2 — hERG Classification (5-Fold Stratified CV)
- **Training Compounds**: `6,479`
- **Uncalibrated Multiclass Argmax `MCC`**: `0.5105`
- **Dual-Path Continuous-Assisted Calibrated `MCC` (Primary ↑)**: **`0.5385`** (`+0.0280` gain)
- **5-Fold Macro-F1**: **`0.6546`**
- **Blind Test Predicted Class Distribution (`N = 2,789`)**: Tier `0`: `2,057` · Tier `1`: `467` · Tier `2`: `265`

---

## 5. Reproducibility

Full training, transfer-feature extraction, OOF calibration, and official schema validation code is publicly available in [`train_pharebio_championship.py`](https://huggingface.co/spaces/Linxiushen/aidd-open-lab/blob/main/train_pharebio_championship.py) and [`aidd_engine.py`](https://huggingface.co/spaces/Linxiushen/aidd-open-lab/blob/main/aidd_engine.py).
