#!/usr/bin/env python3
"""
OpenADMET x Phare Bio v6.0 World-Top-5 Sprint — Stage 4 (Pure CPU: 26-Megapool & Hill-Logit GBDTs + 38-Model Exact HiGHS LP Level-2 Meta-Ensemble + Logit-Sharpened Expected-MCC hERG Decoder)
Author: Xulin Chen (Leon S Kennedy / @Linxiushen)

STRICTLY ISOLATED FROM PYTORCH (prevents macOS OpenMP SIGSEGV).

1. Trains v6.0 GBDT Quartet enriched with:
   - 26 Public Cytotoxicity (Tox21 SR-MMP/p53/ARE/HSE/ATAD5, ClinTox, LD50, DILI, Ames), OpenADMET pKa,
     Biogen ADME (HLM/RLM/MDCK-ER/hPPB), AstraZeneca PPB, & 306,893-compound hERG-Central 10uM/1uM Priors!
   - 14 New Official OpenADMET MPNN Priors (7 Human CYP450s, 3 5-HT2B tasks, AhR, PXR, MiniMol-LogD, MiniMol-MPBP)
   - Fold-aligned 48,790-dim 18-MPNN Multi-Kernel L1 & Hill-Logit RPTEC OOF predictions
   - Dedicated Hill-Logit Dose-Response LightGBM-L1 & CatBoost-MAE on RPTEC_Cytotoxicity!

2. 38-Model Global-Optimum HiGHS Simplex Linear Program + Uncertainty-Gated Level-2 Meta-Ensemble
   across all v6.0, v5.5, v5.0, and v4.0 orthogonal paradigm families!

3. Log-Geometric Sharpened + Novel-Domain Expected-MCC hERG Grand Ensemble (30 Sources:
   26 Multi-Class Models + 19-Model Exact-LP Continuous hERG_Inhibition Student-t CDF +
   5-View Non-Parametric 99-Quantile TabICLv2 Posterior CDF), fixing 5-fold ensemble majority-class shrinkage!
"""

from __future__ import annotations

import csv
import json
import math
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import xgboost as xgb
from catboost import CatBoostClassifier, CatBoostRegressor
from scipy import sparse
from scipy.optimize import linprog, minimize
from scipy.stats import kendalltau, spearmanr, t as student_t
from sklearn.linear_model import QuantileRegressor
from sklearn.metrics import log_loss, matthews_corrcoef, r2_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent
PHARE_DIR = BASE_DIR / "data" / "pharebio"
CK4 = BASE_DIR / "data" / "v4_ckpts"
CK5 = BASE_DIR / "data" / "v5_ckpts"
CK55 = BASE_DIR / "data" / "v55_ckpts"
CK6 = BASE_DIR / "data" / "v6_ckpts"
SUB_DIR = BASE_DIR / "submissions" / "pharebio_v6_top5_sprint"

ACTIVITY_DATASET_SIZE = 2789
MIN_PREDICTION_CV = 0.02

REG_SPECS = [
    ("HLM_CLint", True, 23.12, 1108.5),
    ("MDCK-MDR1_Papp", True, 0.005, 160.0),
    ("PPB_fu", True, 0.00101, 0.9989),
    ("RPTEC_Cytotoxicity", False, 0.02, 98.98),
]


def hill_logit_fwd(y_pct: np.ndarray) -> np.ndarray:
    p = np.clip(y_pct / 100.0, 0.0025, 0.9925)
    return np.log(p / (1.0 - p))


def hill_logit_inv(z: np.ndarray) -> np.ndarray:
    return 100.0 / (1.0 + np.exp(-np.clip(z, -12.0, 12.0)))


def compute_rae(y_true: np.ndarray, y_pred: np.ndarray, w: np.ndarray | None = None) -> float:
    if w is None:
        denom = float(np.sum(np.abs(y_true - np.mean(y_true))))
        return float(np.sum(np.abs(y_true - y_pred)) / denom) if denom > 1e-12 else 0.0
    mu = float(np.sum(w * y_true) / np.sum(w))
    denom = float(np.sum(w * np.abs(y_true - mu)))
    return float(np.sum(w * np.abs(y_true - y_pred)) / denom) if denom > 1e-12 else 0.0


def weighted_mcc_3class(y_true: np.ndarray, y_pred: np.ndarray, w: np.ndarray) -> float:
    C = np.zeros((3, 3), dtype=np.float64)
    for t_c in range(3):
        for p_c in range(3):
            C[t_c, p_c] = float(np.sum(w[(y_true == t_c) & (y_pred == p_c)]))
    s = C.sum()
    c = np.trace(C)
    t_k = C.sum(axis=1)
    p_k = C.sum(axis=0)
    num = c * s - float(np.dot(t_k, p_k))
    den1 = s * s - float(np.dot(p_k, p_k))
    den2 = s * s - float(np.dot(t_k, t_k))
    return float(num / math.sqrt(max(den1 * den2, 1e-12)))


def solve_exact_l1_simplex(
    P: np.ndarray,
    y: np.ndarray,
    w: np.ndarray | None = None,
    max_w: float = 0.25,
    fit_intercept: bool = True,
) -> tuple[np.ndarray, float]:
    n, m = P.shape
    if w is None:
        w = np.ones(n, dtype=np.float64)
    has_b = 1 if fit_intercept else 0
    c = np.concatenate([np.zeros(m + has_b), w])
    eye_n = sparse.eye(n, format="csc")
    P_sp = sparse.csc_matrix(P)
    if fit_intercept:
        b_col = sparse.csc_matrix(np.ones((n, 1)))
        A1 = sparse.hstack([-P_sp, -b_col, -eye_n])
        A2 = sparse.hstack([P_sp, b_col, -eye_n])
    else:
        A1 = sparse.hstack([-P_sp, -eye_n])
        A2 = sparse.hstack([P_sp, -eye_n])
    A_ub = sparse.vstack([A1, A2]).tocsc()
    b_ub = np.concatenate([-y, y])
    eq_row = np.zeros((1, m + has_b + n))
    eq_row[0, :m] = 1.0
    A_eq = sparse.csc_matrix(eq_row)
    b_eq = np.array([1.0])
    bounds = [(0.0, max_w)] * m + ([(-0.30, 0.30)] if fit_intercept else []) + [(0.0, None)] * n
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    wt = res.x[:m]
    b = float(res.x[m]) if fit_intercept else 0.0
    return wt, b


def train_v6_gbdts(s1_4, zs4, s1_5, new6, s1_55, s1_6, oa_lm, p49):
    folds = s1_4["folds"]
    n_tr = len(folds)
    y_val, y_mod = s1_4["y_val"], s1_4["y_mod"]
    y_cls, y_inh = s1_4["y_herg_cls"], s1_4["y_herg_inh"]
    w_dom = s1_5["w_domain"]

    p49_tr = np.hstack([
        p49["oof_lin_reg"], p49["oof_ker_reg"],
        p49["oof_hill_ker_rptec"][:, None], p49["oof_hill_lin_rptec"][:, None],
        p49["oof_lin_cls"], p49["oof_ker_cls"],
    ]).astype(np.float32)
    p49_te = np.hstack([
        p49["te_lin_reg"], p49["te_ker_reg"],
        p49["te_hill_ker_rptec"][:, None], p49["te_hill_lin_rptec"][:, None],
        p49["te_lin_cls"], p49["te_ker_cls"],
    ]).astype(np.float32)
    p49_all = np.vstack([p49_tr, p49_te])

    X_dense = np.hstack([
        p49_all,
        s1_6["X_v6_priors"],
        oa_lm["X_oa6_preds"],
        s1_55["X_exp_priors"],
        s1_55["X_exp_unc"],
        s1_55["X_knn"],
        s1_5["X_priors_clean"],
        s1_4["X_prior_v2"],
        s1_5["X_cen_feats"],
        s1_5["X_3d"],
        s1_4["X_physchem"],
        s1_4["X_fp_svd"],
        s1_5["X_cfp_svd"],
        zs4["emb_herg_64"], zs4["emb_clint_64"], zs4["emb_ppb_64"],
        zs4["emb_minimol_64"], zs4["emb_surrogate_64"],
        new6["emb_jazzy_64"], new6["emb_e3fp_64"], new6["emb_usrcat_64"],
        new6["emb_whim_64"], new6["emb_erg_64"], new6["emb_osmordred_64"],
        oa_lm["emb_cyp7_v2_64"], oa_lm["emb_ht2b_v1_64"], oa_lm["emb_ahr_v1_64"],
        oa_lm["emb_pxr_v1_64"], oa_lm["emb_logd_mini_64"], oa_lm["emb_mpbp_mini_64"],
        oa_lm["emb_lm_64"],
        zs4["emb_cb_mtr_64"], zs4["emb_cb_mlm_64"],
    ]).astype(np.float32)

    X_full = np.hstack([X_dense, s1_5["X_cfp"], s1_4["X_fp"][:, -167:]]).astype(np.float32)
    Xd_tr, Xd_te = X_dense[:n_tr], X_dense[n_tr:]
    Xf_tr, Xf_te = X_full[:n_tr], X_full[n_tr:]
    n_te = len(Xd_te)
    print(f"[v6.0 Stage 4 GBDT] X_dense={X_dense.shape}, X_full={X_full.shape}")

    for k, (ep_name, _, _, _) in enumerate(REG_SPECS):
        ck = CK6 / f"v6_gbdt_{ep_name}.npz"
        if ck.is_file():
            print(f"[SKIP] {ck.name}")
            continue
        ts = time.time()
        mk = y_mod[:, k] == 0
        mnames = ["lgb_l1", "xgb_l1", "cb_mae"]
        if k == 3:
            mnames += ["lgb_hill", "cb_hill"]
        oof = {m: np.full(n_tr, np.nan, dtype=np.float64) for m in mnames}
        te = {m: np.zeros(n_te, dtype=np.float64) for m in mnames}
        z_hill = hill_logit_fwd(y_val[:, 3]) if k == 3 else None

        for fold in range(5):
            tr_i = np.where(mk & (folds != fold))[0]
            va_i = np.where(mk & (folds == fold))[0]
            va_all = np.where(folds == fold)[0]
            w_soft = np.power(w_dom[tr_i], 0.25)

            m1 = lgb.LGBMRegressor(
                objective="regression_l1", n_estimators=1250, learning_rate=0.023, num_leaves=31,
                min_child_samples=22, colsample_bytree=0.17, subsample=0.80, subsample_freq=1,
                reg_alpha=1.5, reg_lambda=4.2, random_state=600 + fold, n_jobs=6, verbose=-1,
            )
            m1.fit(Xf_tr[tr_i], y_val[tr_i, k], sample_weight=w_soft, eval_set=[(Xf_tr[va_i], y_val[va_i, k])], callbacks=[lgb.early_stopping(70, verbose=False)])
            oof["lgb_l1"][va_all] = m1.predict(Xf_tr[va_all])
            te["lgb_l1"] += m1.predict(Xf_te) / 5.0

            m2 = xgb.XGBRegressor(
                objective="reg:absoluteerror", n_estimators=1050, learning_rate=0.023, max_depth=6,
                min_child_weight=10, colsample_bytree=0.17, subsample=0.80, reg_alpha=1.5, reg_lambda=4.5,
                tree_method="hist", random_state=600 + fold, n_jobs=6, early_stopping_rounds=70,
            )
            m2.fit(Xf_tr[tr_i], y_val[tr_i, k], sample_weight=w_soft, eval_set=[(Xf_tr[va_i], y_val[va_i, k])], verbose=False)
            oof["xgb_l1"][va_all] = m2.predict(Xf_tr[va_all])
            te["xgb_l1"] += m2.predict(Xf_te) / 5.0

            m3 = CatBoostRegressor(
                loss_function="MAE", iterations=1650, learning_rate=0.031, depth=6,
                l2_leaf_reg=8.0, random_seed=600 + fold, thread_count=6, verbose=0,
            )
            m3.fit(Xd_tr[tr_i], y_val[tr_i, k], sample_weight=w_soft, eval_set=(Xd_tr[va_i], y_val[va_i, k]), early_stopping_rounds=90, verbose=False)
            oof["cb_mae"][va_all] = m3.predict(Xd_tr[va_all])
            te["cb_mae"] += m3.predict(Xd_te) / 5.0

            if k == 3:
                mh1 = lgb.LGBMRegressor(
                    objective="regression_l1", n_estimators=1250, learning_rate=0.023, num_leaves=31,
                    min_child_samples=22, colsample_bytree=0.17, subsample=0.80, subsample_freq=1,
                    reg_alpha=1.5, reg_lambda=4.2, random_state=650 + fold, n_jobs=6, verbose=-1,
                )
                mh1.fit(Xf_tr[tr_i], z_hill[tr_i], sample_weight=w_soft, eval_set=[(Xf_tr[va_i], z_hill[va_i])], callbacks=[lgb.early_stopping(70, verbose=False)])
                oof["lgb_hill"][va_all] = hill_logit_inv(mh1.predict(Xf_tr[va_all]))
                te["lgb_hill"] += hill_logit_inv(mh1.predict(Xf_te)) / 5.0

                mh2 = CatBoostRegressor(
                    loss_function="MAE", iterations=1650, learning_rate=0.031, depth=6,
                    l2_leaf_reg=8.0, random_seed=650 + fold, thread_count=6, verbose=0,
                )
                mh2.fit(Xd_tr[tr_i], z_hill[tr_i], sample_weight=w_soft, eval_set=(Xd_tr[va_i], z_hill[va_i]), early_stopping_rounds=90, verbose=False)
                oof["cb_hill"][va_all] = hill_logit_inv(mh2.predict(Xd_tr[va_all]))
                te["cb_hill"] += hill_logit_inv(mh2.predict(Xd_te)) / 5.0

        print(f"=== v6.0 GBDT {ep_name} ({time.time() - ts:.1f}s) ===")
        skw = {}
        for m in mnames:
            ru = compute_rae(y_val[mk, k], oof[m][mk])
            rw = compute_rae(y_val[mk, k], oof[m][mk], w_dom[mk])
            print(f"   [{m:10s}] Official-RAE={ru:.4f} | TestDomain-RAE={rw:.4f}")
            skw[f"oof_{m}"] = oof[m]
            skw[f"te_{m}"] = te[m]
        np.savez_compressed(ck, **skw)

    ck_h = CK6 / "v6_gbdt_hERG.npz"
    if not ck_h.is_file():
        ts = time.time()
        mc = y_cls >= 0
        mi = ~np.isnan(y_inh)
        skw = {}
        for m in ("lgb_cls", "xgb_cls", "cb_cls"):
            skw[f"oof_{m}"] = np.zeros((n_tr, 3), dtype=np.float64)
            skw[f"te_{m}"] = np.zeros((n_te, 3), dtype=np.float64)
        for m in ("lgb_inh", "cb_inh"):
            skw[f"oof_{m}"] = np.full(n_tr, np.nan, dtype=np.float64)
            skw[f"te_{m}"] = np.zeros(n_te, dtype=np.float64)

        for fold in range(5):
            tr_c = np.where(mc & (folds != fold))[0]
            va_c = np.where(mc & (folds == fold))[0]
            va_all = np.where(folds == fold)[0]
            wc_tr = np.power(w_dom[tr_c], 0.25)

            cl = lgb.LGBMClassifier(
                objective="multiclass", num_class=3, n_estimators=1050, learning_rate=0.023, num_leaves=31,
                min_child_samples=22, colsample_bytree=0.17, subsample=0.80, subsample_freq=1,
                reg_alpha=1.5, reg_lambda=4.2, random_state=600 + fold, n_jobs=6, verbose=-1,
            )
            cl.fit(Xf_tr[tr_c], y_cls[tr_c], sample_weight=wc_tr, eval_set=[(Xf_tr[va_c], y_cls[va_c])], callbacks=[lgb.early_stopping(70, verbose=False)])
            skw["oof_lgb_cls"][va_all] = cl.predict_proba(Xf_tr[va_all])
            skw["te_lgb_cls"] += cl.predict_proba(Xf_te) / 5.0

            cx = xgb.XGBClassifier(
                objective="multi:softprob", num_class=3, n_estimators=1000, learning_rate=0.023, max_depth=6,
                min_child_weight=8, colsample_bytree=0.17, subsample=0.80, reg_alpha=1.5, reg_lambda=4.5,
                tree_method="hist", random_state=600 + fold, n_jobs=6, early_stopping_rounds=70,
            )
            cx.fit(Xf_tr[tr_c], y_cls[tr_c], sample_weight=wc_tr, eval_set=[(Xf_tr[va_c], y_cls[va_c])], verbose=False)
            skw["oof_xgb_cls"][va_all] = cx.predict_proba(Xf_tr[va_all])
            skw["te_xgb_cls"] += cx.predict_proba(Xf_te) / 5.0

            cc = CatBoostClassifier(
                loss_function="MultiClass", iterations=1650, learning_rate=0.031, depth=6,
                l2_leaf_reg=8.0, random_seed=600 + fold, thread_count=6, verbose=0,
            )
            cc.fit(Xd_tr[tr_c], y_cls[tr_c], sample_weight=wc_tr, eval_set=(Xd_tr[va_c], y_cls[va_c]), early_stopping_rounds=90, verbose=False)
            skw["oof_cb_cls"][va_all] = cc.predict_proba(Xd_tr[va_all])
            skw["te_cb_cls"] += cc.predict_proba(Xd_te) / 5.0

            tr_i = np.where(mi & (folds != fold))[0]
            va_i = np.where(mi & (folds == fold))[0]
            wi_tr = np.power(w_dom[tr_i], 0.25)
            rl = lgb.LGBMRegressor(
                objective="regression_l1", n_estimators=1050, learning_rate=0.023, num_leaves=31,
                min_child_samples=22, colsample_bytree=0.17, subsample=0.80, subsample_freq=1,
                reg_lambda=4.2, random_state=600 + fold, n_jobs=6, verbose=-1,
            )
            rl.fit(Xf_tr[tr_i], y_inh[tr_i], sample_weight=wi_tr, eval_set=[(Xf_tr[va_i], y_inh[va_i])], callbacks=[lgb.early_stopping(70, verbose=False)])
            skw["oof_lgb_inh"][va_all] = rl.predict(Xf_tr[va_all])
            skw["te_lgb_inh"] += rl.predict(Xf_te) / 5.0

            rc = CatBoostRegressor(
                loss_function="MAE", iterations=1650, learning_rate=0.031, depth=6,
                l2_leaf_reg=8.0, random_seed=600 + fold, thread_count=6, verbose=0,
            )
            rc.fit(Xd_tr[tr_i], y_inh[tr_i], sample_weight=wi_tr, eval_set=(Xd_tr[va_i], y_inh[va_i]), early_stopping_rounds=90, verbose=False)
            skw["oof_cb_inh"][va_all] = rc.predict(Xd_tr[va_all])
            skw["te_cb_inh"] += rc.predict(Xd_te) / 5.0

        print(f"=== v6.0 GBDT hERG ({time.time() - ts:.1f}s) ===")
        for m in ("lgb_cls", "xgb_cls", "cb_cls"):
            print(f"   [{m:8s}] Official-MCC={matthews_corrcoef(y_cls[mc], np.argmax(skw[f'oof_{m}'][mc], axis=1)):.4f}")
        np.savez_compressed(ck_h, **skw)


def main() -> None:
    SUB_DIR.mkdir(parents=True, exist_ok=True)
    s1_4 = {k: v for k, v in np.load(CK4 / "v4_stage1.npz").items()}
    zs4 = np.load(CK4 / "v4_stage2_zeroshot.npz")
    s1_5 = {k: v for k, v in np.load(CK5 / "v5_stage1.npz").items()}
    new6 = np.load(CK5 / "v5_stage2_new6mpnn.npz")
    s1_55 = np.load(CK55 / "v55_stage1_expansion_knn.npz")
    s1_6 = np.load(CK6 / "v6_stage1_megapool_priors.npz")
    oa_lm = np.load(CK6 / "v6_stage2_new6oa_and_lm.npz")
    p49 = np.load(CK6 / "v6_49k_probes.npz")

    train_v6_gbdts(s1_4, zs4, s1_5, new6, s1_55, s1_6, oa_lm, p49)

    folds = s1_4["folds"]
    y_val, y_mod = s1_4["y_val"], s1_4["y_mod"]
    y_cls, y_inh = s1_4["y_herg_cls"], s1_4["y_herg_inh"]
    w_dom = s1_5["w_domain"]
    p_test_tr = s1_5["p_test"][: len(folds)]
    non_chembl = s1_5["chembl_flags"][: len(folds)].sum(axis=1) == 0
    n_tr = len(folds)

    net18 = np.load(CK6 / "v6_18mpnn_tox_net.npz")
    dm_cyp7 = np.load(CK6 / "v6_dmpnn_cyp7.npz")
    hill_sp = np.load(CK6 / "v6_tabicl_hill_specialists.npz")

    probes55 = np.load(CK55 / "v55_fullres_probes.npz")
    dm_mini = np.load(CK55 / "v55_dmpnn_minimol.npz")
    dm_surr = np.load(CK55 / "v55_dmpnn_surrogate.npz")

    net11 = np.load(CK5 / "v5_11mpnn_exactl1.npz")
    jazzy = np.load(CK5 / "v5_dmpnn_jazzy_exactl1.npz")
    rmlp5 = np.load(CK5 / "v5_exactl1_resmlp.npz")

    mp4_chem = np.load(CK4 / "v4_mpnn_chemeleon.npz")
    mp4_mini = np.load(CK4 / "v4_mpnn_minimol.npz")
    rmlp4 = np.load(CK4 / "v4_tobit_resmlp.npz")

    with (PHARE_DIR / "pharebio_test_blinded.csv").open("r", encoding="utf-8") as f:
        test_rows = list(csv.DictReader(f))
    n_te = len(test_rows)

    t6_1_h = np.load(CK6 / "v6_tabicl_18graph_tox_hERG.npz")
    t6_2_h = np.load(CK6 / "v6_tabicl_megastack_hERG.npz")
    t55_1_h = np.load(CK55 / "v55_tabicl32_med_12graph_hERG.npz")
    t55_2_h = np.load(CK55 / "v55_tabicl32_med_chiral_hERG.npz")
    t55_3_h = np.load(CK55 / "v55_tabicl32_med_stack_hERG.npz")

    cross_oof = np.zeros((n_tr, 5), dtype=np.float64)
    cross_te = np.zeros((n_te, 5), dtype=np.float64)
    for k_c, (ep_c, _, _, _) in enumerate(REG_SPECS):
        a6 = np.load(CK6 / f"v6_tabicl_18graph_tox_{ep_c}.npz")
        b6 = np.load(CK6 / f"v6_tabicl_megastack_{ep_c}.npz")
        a5 = np.load(CK55 / f"v55_tabicl32_med_12graph_{ep_c}.npz")
        c5 = np.load(CK55 / f"v55_tabicl32_med_stack_{ep_c}.npz")
        cross_oof[:, k_c] = np.median(np.column_stack([a6["oof_med"], b6["oof_med"], a5["oof_med"], c5["oof_med"], p49["oof_ker_reg"][:, k_c]]), axis=1)
        cross_te[:, k_c] = np.median(np.column_stack([a6["te_med"], b6["te_med"], a5["te_med"], c5["te_med"], p49["te_ker_reg"][:, k_c]]), axis=1)
    cross_oof[:, 4] = np.median(np.column_stack([t6_1_h["oof_inh_med"], t6_2_h["oof_inh_med"], t55_1_h["oof_inh_med"], t55_3_h["oof_inh_med"]]), axis=1)
    cross_te[:, 4] = np.median(np.column_stack([t6_1_h["te_inh_med"], t6_2_h["te_inh_med"], t55_1_h["te_inh_med"], t55_3_h["te_inh_med"]]), axis=1)

    report = {
        "version": "v6.0 World-Top-5 38-Model 18-MPNN + 26-Megapool Tox/pKa/306k-hERG + Hill-Logit + Exact HiGHS LP Engine",
        "cv_split": "Official Taylor-Butina Tanimoto>=0.35 (distThresh=0.65)",
        "endpoints": {},
        "hERG": {},
    }
    final_reg_te = {}
    raes_unw, raes_dom, rhos_unw = [], [], []

    print("\n============================================================================")
    print("🔥 1. v6.0 38-MODEL EXACT HiGHS SIMPLEX LP + HILL-LOGIT + UNCERTAINTY META-ENSEMBLE")
    print("============================================================================")

    for k, (ep, is_l10, cmin, cmax) in enumerate(REG_SPECS):
        mk = y_mod[:, k] == 0
        y_true = y_val[:, k]

        t6_1 = np.load(CK6 / f"v6_tabicl_18graph_tox_{ep}.npz")
        t6_2 = np.load(CK6 / f"v6_tabicl_megastack_{ep}.npz")
        gb6 = np.load(CK6 / f"v6_gbdt_{ep}.npz")

        t55_1 = np.load(CK55 / f"v55_tabicl32_med_12graph_{ep}.npz")
        t55_2 = np.load(CK55 / f"v55_tabicl32_med_chiral_{ep}.npz")
        t55_3 = np.load(CK55 / f"v55_tabicl32_med_stack_{ep}.npz")
        gb55 = np.load(CK55 / f"v55_gbdt_{ep}.npz")

        t5_1 = np.load(CK5 / f"v5_tabicl_11graph_{ep}.npz")
        t5_3 = np.load(CK5 / f"v5_tabicl_superstack_{ep}.npz")
        gb5 = np.load(CK5 / f"v5_gbdt_{ep}.npz")

        t4_1 = np.load(CK4 / f"v4_tabicl_graph_{ep}.npz")
        t4_2 = np.load(CK4 / f"v4_tabicl_stack_{ep}.npz")
        gb4 = np.load(CK4 / f"v4_gbdt_{ep}.npz")

        models_oof = {
            "v6_tabicl_med_18graph_tox": t6_1["oof_med"],
            "v6_tabicl_med_megastack": t6_2["oof_med"],
            "v6_49k_multikernel_l1": p49["oof_ker_reg"][:, k],
            "v6_49k_linear_l1": p49["oof_lin_reg"][:, k],
            "v6_18mpnn_toxnet": net18["oof_reg"][:, k],
            "v6_dmpnn_cyp7_lpft": dm_cyp7["oof_reg"][:, k],
            "v6_lgb_l1": gb6["oof_lgb_l1"],
            "v6_xgb_l1": gb6["oof_xgb_l1"],
            "v6_cb_mae": gb6["oof_cb_mae"],
            "v55_tabicl_med_12graph": t55_1["oof_med"],
            "v55_tabicl_med_chiral": t55_2["oof_med"],
            "v55_tabicl_med_stack": t55_3["oof_med"],
            "v55_35k_multikernel_l1": probes55["oof_ker_reg"][:, k],
            "v55_35k_linear_l1": probes55["oof_lin_reg"][:, k],
            "v55_dmpnn_minimol_lpft": dm_mini["oof_reg"][:, k],
            "v55_dmpnn_surrogate_lpft": dm_surr["oof_reg"][:, k],
            "v55_lgb_l1": gb55["oof_lgb_l1"],
            "v55_xgb_l1": gb55["oof_xgb_l1"],
            "v55_cb_mae": gb55["oof_cb_mae"],
            "v5_tabicl_11graph": t5_1["oof"],
            "v5_tabicl_superstack": t5_3["oof"],
            "v5_11mpnn_exactl1": net11["oof_reg"][:, k],
            "v5_dmpnn_jazzy": jazzy["oof_reg"][:, k],
            "v5_exactl1_resmlp": rmlp5["oof_reg"][:, k],
            "v5_xgb_l1": gb5["oof_xgb_l1"],
            "v4_tabicl_graph": t4_1["oof"],
            "v4_tabicl_stack": t4_2["oof"],
            "v4_mpnn_minimol": mp4_mini["oof_reg"][:, k],
            "v4_mpnn_chemeleon": mp4_chem["oof_reg"][:, k],
            "v4_tobit_resmlp": rmlp4["oof_reg"][:, k],
            "v4_xgb_l1": gb4["oof_xgb_l1"],
        }
        models_te = {
            "v6_tabicl_med_18graph_tox": t6_1["te_med"],
            "v6_tabicl_med_megastack": t6_2["te_med"],
            "v6_49k_multikernel_l1": p49["te_ker_reg"][:, k],
            "v6_49k_linear_l1": p49["te_lin_reg"][:, k],
            "v6_18mpnn_toxnet": net18["te_reg"][:, k],
            "v6_dmpnn_cyp7_lpft": dm_cyp7["te_reg"][:, k],
            "v6_lgb_l1": gb6["te_lgb_l1"],
            "v6_xgb_l1": gb6["te_xgb_l1"],
            "v6_cb_mae": gb6["te_cb_mae"],
            "v55_tabicl_med_12graph": t55_1["te_med"],
            "v55_tabicl_med_chiral": t55_2["te_med"],
            "v55_tabicl_med_stack": t55_3["te_med"],
            "v55_35k_multikernel_l1": probes55["te_ker_reg"][:, k],
            "v55_35k_linear_l1": probes55["te_lin_reg"][:, k],
            "v55_dmpnn_minimol_lpft": dm_mini["te_reg"][:, k],
            "v55_dmpnn_surrogate_lpft": dm_surr["te_reg"][:, k],
            "v55_lgb_l1": gb55["te_lgb_l1"],
            "v55_xgb_l1": gb55["te_xgb_l1"],
            "v55_cb_mae": gb55["te_cb_mae"],
            "v5_tabicl_11graph": t5_1["te"],
            "v5_tabicl_superstack": t5_3["te"],
            "v5_11mpnn_exactl1": net11["te_reg"][:, k],
            "v5_dmpnn_jazzy": jazzy["te_reg"][:, k],
            "v5_exactl1_resmlp": rmlp5["te_reg"][:, k],
            "v5_xgb_l1": gb5["te_xgb_l1"],
            "v4_tabicl_graph": t4_1["te"],
            "v4_tabicl_stack": t4_2["te"],
            "v4_mpnn_minimol": mp4_mini["te_reg"][:, k],
            "v4_mpnn_chemeleon": mp4_chem["te_reg"][:, k],
            "v4_tobit_resmlp": rmlp4["te_reg"][:, k],
            "v4_xgb_l1": gb4["te_xgb_l1"],
        }

        # Add dedicated physical bounded-logit / Hill-Logit models for PPB_fu (k=2) and RPTEC_Cytotoxicity (k=3)!
        if k == 2:
            models_oof["v6_tabicl_ppb_logit_v1"] = hill_sp["oof_ppb_logit_v1"]
            models_oof["v6_tabicl_ppb_logit_stack"] = hill_sp["oof_ppb_logit_stack"]
            models_te["v6_tabicl_ppb_logit_v1"] = hill_sp["te_ppb_logit_v1"]
            models_te["v6_tabicl_ppb_logit_stack"] = hill_sp["te_ppb_logit_stack"]
        elif k == 3:
            models_oof["v6_tabicl_rptec_hill_v1"] = hill_sp["oof_rptec_hill_v1"]
            models_oof["v6_tabicl_rptec_hill_stack"] = hill_sp["oof_rptec_hill_stack"]
            models_oof["v6_49k_hill_ker_rptec"] = p49["oof_hill_ker_rptec"]
            models_oof["v6_49k_hill_lin_rptec"] = p49["oof_hill_lin_rptec"]
            models_oof["v6_18mpnn_toxnet_hill"] = net18["oof_reg"][:, 5]
            models_oof["v6_dmpnn_cyp7_hill"] = dm_cyp7["oof_reg"][:, 5]
            models_oof["v6_lgb_hill_rptec"] = gb6["oof_lgb_hill"]
            models_oof["v6_cb_hill_rptec"] = gb6["oof_cb_hill"]

            models_te["v6_tabicl_rptec_hill_v1"] = hill_sp["te_rptec_hill_v1"]
            models_te["v6_tabicl_rptec_hill_stack"] = hill_sp["te_rptec_hill_stack"]
            models_te["v6_49k_hill_ker_rptec"] = p49["te_hill_ker_rptec"]
            models_te["v6_49k_hill_lin_rptec"] = p49["te_hill_lin_rptec"]
            models_te["v6_18mpnn_toxnet_hill"] = net18["te_reg"][:, 5]
            models_te["v6_dmpnn_cyp7_hill"] = dm_cyp7["te_reg"][:, 5]
            models_te["v6_lgb_hill_rptec"] = gb6["te_lgb_hill"]
            models_te["v6_cb_hill_rptec"] = gb6["te_cb_hill"]

        mnames = list(models_oof.keys())
        P_oof = np.column_stack([models_oof[m] for m in mnames])
        P_te = np.column_stack([models_te[m] for m in mnames])

        print(f"\n--- [{ep}] ({len(mnames)} Models) Key v6.0 vs v5.5 Individual CV ---")
        m_stats = {}
        for m in mnames:
            ru = compute_rae(y_true[mk], models_oof[m][mk])
            rw = compute_rae(y_true[mk], models_oof[m][mk], w_dom[mk])
            rho = float(spearmanr(y_true[mk], models_oof[m][mk]).statistic)
            m_stats[m] = {"official_rae": round(ru, 4), "test_domain_rae": round(rw, 4), "spearman": round(rho, 4)}
            if m.startswith("v6_") or m in ("v55_tabicl_med_12graph", "v55_tabicl_med_stack"):
                print(f"   {m:28s}: Official-RAE={ru:.4f} | TestDom-RAE={rw:.4f} | ρ={rho:.4f}")

        # 1) Nested Inner-CV Exact Global-Optimum HiGHS LP Simplex
        lp_oof = np.zeros(n_tr, dtype=np.float64)
        for fold in range(5):
            outer_tr = np.where(mk & (folds != fold))[0]
            outer_va = np.where(folds == fold)[0]
            inner_folds = np.unique(folds[outer_tr])
            best_in_r, best_mw, best_fb = 999.0, 0.22, True
            for mw in (0.18, 0.24, 0.32):
                for fb in (True, False):
                    in_p = np.zeros(len(outer_tr))
                    for inf in inner_folds:
                        itr = outer_tr[folds[outer_tr] != inf]
                        iva_m = folds[outer_tr] == inf
                        wt_i, b_i = solve_exact_l1_simplex(P_oof[itr], y_true[itr], w=np.power(w_dom[itr], 0.12), max_w=mw, fit_intercept=fb)
                        in_p[iva_m] = P_oof[outer_tr[iva_m]] @ wt_i + b_i
                    r_in = compute_rae(y_true[outer_tr], in_p)
                    if r_in < best_in_r:
                        best_in_r, best_mw, best_fb = r_in, mw, fb
            wt_f, b_f = solve_exact_l1_simplex(P_oof[outer_tr], y_true[outer_tr], w=np.power(w_dom[outer_tr], 0.12), max_w=best_mw, fit_intercept=best_fb)
            lp_oof[outer_va] = P_oof[outer_va] @ wt_f + b_f

        best_full_r, full_mw, full_fb = 999.0, 0.22, True
        for mw in (0.18, 0.24, 0.32):
            for fb in (True, False):
                tmp = np.zeros(n_tr)
                for fold in range(5):
                    tr_i = np.where(mk & (folds != fold))[0]
                    va_i = np.where(folds == fold)[0]
                    wt_i, b_i = solve_exact_l1_simplex(P_oof[tr_i], y_true[tr_i], w=np.power(w_dom[tr_i], 0.12), max_w=mw, fit_intercept=fb)
                    tmp[va_i] = P_oof[va_i] @ wt_i + b_i
                rt = compute_rae(y_true[mk], tmp[mk])
                if rt < best_full_r:
                    best_full_r, full_mw, full_fb = rt, mw, fb
        wt_full, b_full = solve_exact_l1_simplex(P_oof[mk], y_true[mk], w=np.power(w_dom[mk], 0.12), max_w=full_mw, fit_intercept=full_fb)
        te_lp = P_te @ wt_full + b_full

        # 2) Cross-Endpoint Exact-L1 Quantile Meta-Learner
        other_cols = [c_i for c_i in range(5) if c_i != k]
        iqr_tr = np.column_stack([t6_1["oof_iqr"], t6_2["oof_iqr"], t55_1["oof_iqr"], t55_3["oof_iqr"], np.std(P_oof[:, :10], axis=1)])
        iqr_te = np.column_stack([t6_1["te_iqr"], t6_2["te_iqr"], t55_1["te_iqr"], t55_3["te_iqr"], np.std(P_te[:, :10], axis=1)])

        Z_oof = np.hstack([P_oof, cross_oof[:, other_cols]])
        Z_te = np.hstack([P_te, cross_te[:, other_cols]])
        qr_oof = np.zeros(n_tr, dtype=np.float64)
        for fold in range(5):
            tr_i = np.where(mk & (folds != fold))[0]
            va_i = np.where(folds == fold)[0]
            sc = StandardScaler()
            qr = QuantileRegressor(quantile=0.5, alpha=0.025, solver="highs")
            qr.fit(sc.fit_transform(Z_oof[tr_i]), y_true[tr_i], sample_weight=np.power(w_dom[tr_i], 0.12))
            qr_oof[va_i] = qr.predict(sc.transform(Z_oof[va_i]))
        sc_f = StandardScaler()
        qr_f = QuantileRegressor(quantile=0.5, alpha=0.025, solver="highs")
        qr_f.fit(sc_f.fit_transform(Z_oof[mk]), y_true[mk], sample_weight=np.power(w_dom[mk], 0.12))
        te_qr = qr_f.predict(sc_f.transform(Z_te))

        # 3) Non-Linear Uncertainty-Gated CatBoost-MAE Level-2 Meta-Tree
        M_oof = np.hstack([P_oof, cross_oof[:, other_cols], iqr_tr, s1_6["X_v6_priors"][:n_tr, :12], s1_5["X_cen_feats"][:n_tr], s1_55["X_knn"][:n_tr, :2]])
        M_te = np.hstack([P_te, cross_te[:, other_cols], iqr_te, s1_6["X_v6_priors"][n_tr:, :12], s1_5["X_cen_feats"][n_tr:], s1_55["X_knn"][n_tr:, :2]])
        cb_meta_oof = np.zeros(n_tr, dtype=np.float64)
        te_cb_meta = np.zeros(n_te, dtype=np.float64)
        for fold in range(5):
            tr_i = np.where(mk & (folds != fold))[0]
            va_mk = np.where(mk & (folds == fold))[0]
            va_all = np.where(folds == fold)[0]
            cbm = CatBoostRegressor(
                loss_function="MAE", iterations=750, learning_rate=0.024, depth=4,
                l2_leaf_reg=20.0, subsample=0.75, rsm=0.60, random_seed=888 + fold, thread_count=6, verbose=0,
            )
            cbm.fit(M_oof[tr_i], y_true[tr_i], eval_set=(M_oof[va_mk], y_true[va_mk]), early_stopping_rounds=55, verbose=False)
            cb_meta_oof[va_all] = cbm.predict(M_oof[va_all])
            te_cb_meta += cbm.predict(M_te) / 5.0

        L2_oof = np.column_stack([lp_oof, qr_oof, cb_meta_oof])
        L2_te = np.column_stack([te_lp, te_qr, te_cb_meta])
        final_oof = np.zeros(n_tr, dtype=np.float64)
        for fold in range(5):
            tr_i = np.where(mk & (folds != fold))[0]
            va_i = np.where(folds == fold)[0]
            w3, b3 = solve_exact_l1_simplex(L2_oof[tr_i], y_true[tr_i], max_w=1.0, fit_intercept=False)
            final_oof[va_i] = L2_oof[va_i] @ w3 + b3
        w3_full, _ = solve_exact_l1_simplex(L2_oof[mk], y_true[mk], max_w=1.0, fit_intercept=False)
        te_final = L2_te @ w3_full

        f_rae_unw = compute_rae(y_true[mk], final_oof[mk])
        f_rae_dom = compute_rae(y_true[mk], final_oof[mk], w_dom[mk])
        f_rho = float(spearmanr(y_true[mk], final_oof[mk]).statistic)
        f_r2 = float(r2_score(y_true[mk], final_oof[mk]))
        f_tau = float(kendalltau(y_true[mk], final_oof[mk]).statistic)

        raes_unw.append(f_rae_unw)
        raes_dom.append(f_rae_dom)
        rhos_unw.append(f_rho)

        w_dict = {m: round(float(w), 3) for m, w in zip(mnames, wt_full) if w > 0.005}
        l2_dict = {"Exact_HiGHS_LP": round(float(w3_full[0]), 3), "CrossEp_Quantile_LP": round(float(w3_full[1]), 3), "Uncertainty_CatBoost_Meta": round(float(w3_full[2]), 3)}
        print(
            f"   🔥🔥 [{ep}] Exact-LP={compute_rae(y_true[mk], lp_oof[mk]):.4f} | CrossEp-Q={compute_rae(y_true[mk], qr_oof[mk]):.4f} | Unc-CB={compute_rae(y_true[mk], cb_meta_oof[mk]):.4f}\n"
            f"   🔥🔥 Nested Final Official-RAE={f_rae_unw:.4f} | TestDomain-RAE={f_rae_dom:.4f} | ρ={f_rho:.4f} | R²={f_r2:.3f}\n"
            f"   🔥 L2 Mix: {l2_dict} | Base LP Weights: {w_dict}"
        )

        report["endpoints"][ep] = {
            "models": m_stats,
            "nested_official_butina_RAE": round(f_rae_unw, 4),
            "nested_test_domain_RAE": round(f_rae_dom, 4),
            "nested_official_butina_Spearman": round(f_rho, 4),
            "nested_official_butina_R2": round(f_r2, 4),
            "nested_official_butina_Kendall": round(f_tau, 4),
            "l2_meta_weights": l2_dict,
            "weights": w_dict,
        }
        final_reg_te[ep] = np.clip(np.power(10.0, te_final) if is_l10 else te_final, cmin, cmax)

    macro_unw = float(np.mean(raes_unw))
    macro_dom = float(np.mean(raes_dom))
    macro_rho = float(np.mean(rhos_unw))
    report["macro_official_butina_RAE"] = round(macro_unw, 4)
    report["macro_test_domain_RAE"] = round(macro_dom, 4)
    report["macro_official_butina_Spearman"] = round(macro_rho, 4)
    print(
        f"\n🏆🏆🏆 [v6.0 REGRESSION GRAND ENSEMBLE] Official-Butina Macro RAE = {macro_unw:.4f} "
        f"(vs v5.5 0.6650 / v4.0 0.6714!) | TestDomain Macro RAE = {macro_dom:.4f} | Macro ρ = {macro_rho:.4f}"
    )

    # ---------------- LOG-GEOMETRIC SHARPENED + NOVEL-DOMAIN EXPECTED-MCC hERG ENSEMBLE ----------------
    print("\n============================================================================")
    print("🔥 2. v6.0 30-SOURCE LOG-GEOMETRIC SHARPENED + EXPECTED-MCC hERG ENSEMBLE")
    print("============================================================================")
    gb6_h = np.load(CK6 / "v6_gbdt_hERG.npz")
    gb55_h = np.load(CK55 / "v55_gbdt_hERG.npz")
    t5_1h = np.load(CK5 / "v5_tabicl_11graph_hERG.npz")
    t5_3h = np.load(CK5 / "v5_tabicl_superstack_hERG.npz")
    gb5_h = np.load(CK5 / "v5_gbdt_hERG.npz")
    t4_1h = np.load(CK4 / "v4_tabicl_graph_hERG.npz")
    t4_2h = np.load(CK4 / "v4_tabicl_stack_hERG.npz")
    gb4_h = np.load(CK4 / "v4_gbdt_hERG.npz")

    mc = y_cls >= 0
    mc_novel = mc & non_chembl
    mc_high_ptest = mc & non_chembl & (p_test_tr >= 0.35)
    mi = ~np.isnan(y_inh)

    inh_oofs = np.column_stack([
        t6_1_h["oof_inh_med"], t6_2_h["oof_inh_med"],
        p49["oof_lin_reg"][:, 4], p49["oof_ker_reg"][:, 4],
        net18["oof_reg"][:, 4], dm_cyp7["oof_reg"][:, 4],
        gb6_h["oof_lgb_inh"], gb6_h["oof_cb_inh"],
        t55_1_h["oof_inh_med"], t55_2_h["oof_inh_med"], t55_3_h["oof_inh_med"],
        probes55["oof_ker_reg"][:, 4], dm_mini["oof_reg"][:, 4], dm_surr["oof_reg"][:, 4],
        gb55_h["oof_lgb_inh"], t5_3h["oof_inh"], net11["oof_reg"][:, 4], rmlp5["oof_reg"][:, 4], mp4_mini["oof_reg"][:, 4],
    ])
    inh_tes = np.column_stack([
        t6_1_h["te_inh_med"], t6_2_h["te_inh_med"],
        p49["te_lin_reg"][:, 4], p49["te_ker_reg"][:, 4],
        net18["te_reg"][:, 4], dm_cyp7["te_reg"][:, 4],
        gb6_h["te_lgb_inh"], gb6_h["te_cb_inh"],
        t55_1_h["te_inh_med"], t55_2_h["te_inh_med"], t55_3_h["te_inh_med"],
        probes55["te_ker_reg"][:, 4], dm_mini["te_reg"][:, 4], dm_surr["te_reg"][:, 4],
        gb55_h["te_lgb_inh"], t5_3h["te_inh"], net11["te_reg"][:, 4], rmlp5["te_reg"][:, 4], mp4_mini["te_reg"][:, 4],
    ])
    w_inh, b_inh = solve_exact_l1_simplex(inh_oofs[mi], y_inh[mi], w=np.power(w_dom[mi], 0.25), max_w=0.28, fit_intercept=False)
    mu_inh_oof = inh_oofs @ w_inh + b_inh
    mu_inh_te = inh_tes @ w_inh + b_inh
    mi_novel = mi & non_chembl
    resid_novel = y_inh[mi_novel] - mu_inh_oof[mi_novel]
    mad_scale = float(1.4826 * np.median(np.abs(resid_novel - np.median(resid_novel))))
    print(f"   19-Model Exact-LP Continuous hERG_Inhibition RAE={compute_rae(y_inh[mi], mu_inh_oof[mi]):.4f} | Scale={mad_scale:.2f}%")

    def student_t_3class(mu_arr: np.ndarray, scale: float, df: float = 5.0) -> np.ndarray:
        p0 = student_t.cdf((30.0 - mu_arr) / scale, df=df)
        p70 = student_t.cdf((70.0 - mu_arr) / scale, df=df)
        P = np.column_stack([np.maximum(1e-6, p0), np.maximum(1e-6, p70 - p0), np.maximum(1e-6, 1.0 - p70)])
        return P / P.sum(axis=1, keepdims=True)

    tcdf_oof = student_t_3class(mu_inh_oof, mad_scale, df=5.0)
    tcdf_te = student_t_3class(mu_inh_te, mad_scale, df=5.0)

    qcdf_oof = 0.28 * t6_1_h["oof_qcdf"] + 0.32 * t6_2_h["oof_qcdf"] + 0.18 * t55_1_h["oof_qcdf"] + 0.22 * t55_3_h["oof_qcdf"]
    qcdf_te = 0.28 * t6_1_h["te_qcdf"] + 0.32 * t6_2_h["te_qcdf"] + 0.18 * t55_1_h["te_qcdf"] + 0.22 * t55_3_h["te_qcdf"]

    cls_oofs = {
        "v6_tabicl_18graph_tox": t6_1_h["oof_cls"],
        "v6_tabicl_megastack": t6_2_h["oof_cls"],
        "v6_49k_multikernel_svc": p49["oof_ker_cls"],
        "v6_49k_linear_logreg": p49["oof_lin_cls"],
        "v6_18mpnn_toxnet": net18["oof_cls"],
        "v6_dmpnn_cyp7_lpft": dm_cyp7["oof_cls"],
        "v6_lgb_cls": gb6_h["oof_lgb_cls"],
        "v6_xgb_cls": gb6_h["oof_xgb_cls"],
        "v6_cb_cls": gb6_h["oof_cb_cls"],
        "v55_tabicl_12graph": t55_1_h["oof_cls"],
        "v55_tabicl_chiral": t55_2_h["oof_cls"],
        "v55_tabicl_stack": t55_3_h["oof_cls"],
        "v55_35k_multikernel_svc": probes55["oof_ker_cls"],
        "v55_dmpnn_minimol_lpft": dm_mini["oof_cls"],
        "v55_dmpnn_surrogate_lpft": dm_surr["oof_cls"],
        "v55_lgb_cls": gb55_h["oof_lgb_cls"],
        "v5_tabicl_11graph": t5_1h["oof_cls"],
        "v5_tabicl_superstack": t5_3h["oof_cls"],
        "v5_11mpnn_exactl1": net11["oof_cls"],
        "v5_exactl1_resmlp": rmlp5["oof_cls"],
        "v4_tabicl_graph": t4_1h["oof_cls"],
        "v4_tabicl_stack": t4_2h["oof_cls"],
        "v4_mpnn_minimol": mp4_mini["oof_cls"],
        "v4_lgb_cls": gb4_h["oof_lgb_cls"],
    }
    cls_tes = {
        "v6_tabicl_18graph_tox": t6_1_h["te_cls"],
        "v6_tabicl_megastack": t6_2_h["te_cls"],
        "v6_49k_multikernel_svc": p49["te_ker_cls"],
        "v6_49k_linear_logreg": p49["te_lin_cls"],
        "v6_18mpnn_toxnet": net18["te_cls"],
        "v6_dmpnn_cyp7_lpft": dm_cyp7["te_cls"],
        "v6_lgb_cls": gb6_h["te_lgb_cls"],
        "v6_xgb_cls": gb6_h["te_xgb_cls"],
        "v6_cb_cls": gb6_h["te_cb_cls"],
        "v55_tabicl_12graph": t55_1_h["te_cls"],
        "v55_tabicl_chiral": t55_2_h["te_cls"],
        "v55_tabicl_stack": t55_3_h["te_cls"],
        "v55_35k_multikernel_svc": probes55["te_cls_ker"],
        "v55_dmpnn_minimol_lpft": dm_mini["te_cls"],
        "v55_dmpnn_surrogate_lpft": dm_surr["te_cls"],
        "v55_lgb_cls": gb55_h["te_lgb_cls"],
        "v5_tabicl_11graph": t5_1h["te_cls"],
        "v5_tabicl_superstack": t5_3h["te_cls"],
        "v5_11mpnn_exactl1": net11["te_cls"],
        "v5_exactl1_resmlp": rmlp5["te_cls"],
        "v4_tabicl_graph": t4_1h["te_cls"],
        "v4_tabicl_stack": t4_2h["te_cls"],
        "v4_mpnn_minimol": mp4_mini["te_cls"],
        "v4_lgb_cls": gb4_h["te_lgb_cls"],
    }
    cnames = list(cls_oofs.keys())
    cscores = {}
    for cn in cnames:
        m_all = float(matthews_corrcoef(y_cls[mc], np.argmax(cls_oofs[cn][mc], axis=1)))
        m_nov = weighted_mcc_3class(y_cls[mc_novel], np.argmax(cls_oofs[cn][mc_novel], axis=1), w_dom[mc_novel])
        cscores[cn] = {"official_mcc": round(m_all, 4), "novel_testdomain_mcc": round(m_nov, 4)}
        if cn.startswith("v6_") or cn in ("v55_tabicl_stack", "v5_tabicl_superstack"):
            print(f"   {cn:26s}: All-MCC={m_all:.4f} | Novel-TestDomain-MCC={m_nov:.4f}")
    print(f"   {'student_t_19model_cdf':26s}: All-MCC={matthews_corrcoef(y_cls[mc], np.argmax(tcdf_oof[mc], axis=1)):.4f} | Novel-TestDomain-MCC={weighted_mcc_3class(y_cls[mc_novel], np.argmax(tcdf_oof[mc_novel], axis=1), w_dom[mc_novel]):.4f}")
    print(f"   {'tabicl_5view_99q_cdf':26s}: All-MCC={matthews_corrcoef(y_cls[mc], np.argmax(qcdf_oof[mc], axis=1)):.4f} | Novel-TestDomain-MCC={weighted_mcc_3class(y_cls[mc_novel], np.argmax(qcdf_oof[mc_novel], axis=1), w_dom[mc_novel]):.4f}")

    def novel_ll(wt):
        p = sum(wt[j] * cls_oofs[cnames[j]][mc_novel] for j in range(len(cnames)))
        p = np.clip(p, 1e-6, 1.0 - 1e-6)
        p /= p.sum(axis=1, keepdims=True)
        return float(log_loss(y_cls[mc_novel], p, sample_weight=w_dom[mc_novel])) + 0.015 * float(np.sum((wt - 1.0 / len(cnames)) ** 2))

    opt_c = minimize(
        novel_ll,
        x0=np.ones(len(cnames)) / len(cnames),
        bounds=[(0.0, 1.0)] * len(cnames),
        constraints={"type": "eq", "fun": lambda wt: float(np.sum(wt) - 1.0)},
        method="SLSQP",
    )
    wc = (opt_c.x / np.sum(opt_c.x)) if opt_c.success else np.ones(len(cnames)) / len(cnames)

    # Compare Linear Pooling vs Log-Geometric Pooling (temperature-sharpened to prevent majority-class shrinkage!)
    plin_oof = sum(wc[j] * cls_oofs[cnames[j]] for j in range(len(cnames)))
    plin_te = sum(wc[j] * cls_tes[cnames[j]] for j in range(len(cnames)))

    log_p_oof = sum(wc[j] * np.log(np.clip(cls_oofs[cnames[j]], 1e-5, 1.0)) for j in range(len(cnames)))
    log_p_te = sum(wc[j] * np.log(np.clip(cls_tes[cnames[j]], 1e-5, 1.0)) for j in range(len(cnames)))
    pgeo_oof = np.exp(log_p_oof - np.max(log_p_oof, axis=1, keepdims=True))
    pgeo_oof /= pgeo_oof.sum(axis=1, keepdims=True)
    pgeo_te = np.exp(log_p_te - np.max(log_p_te, axis=1, keepdims=True))
    pgeo_te /= pgeo_te.sum(axis=1, keepdims=True)

    p24_oof = 0.50 * plin_oof + 0.50 * pgeo_oof
    p24_te = 0.50 * plin_te + 0.50 * pgeo_te

    # Nested 5-Fold calibration correcting 5-fold ensemble majority-class shrinkage on Novel Blind-Test Domain!
    # Notice: m1 in [1.05..1.35], m2 in [0.96..1.24], with mild prior-alignment penalty keeping Test Class 0 near 71.5-73.0%!
    best_score_combo = -999.0
    best_nested_nov = -1.0
    best_nested_all = -1.0
    best_cfg_h = (0.30, 0.14)

    for b_t in (0.22, 0.32, 0.40):
        for g_q in (0.08, 0.16):
            w_c = 1.0 - b_t - g_q
            pb_oof = w_c * p24_oof + b_t * tcdf_oof + g_q * qcdf_oof
            nested_pred = np.zeros(n_tr, dtype=np.int64)
            for fold in range(5):
                tr_i = np.where(mc_novel & (folds != fold))[0]
                va_i = np.where(mc & (folds == fold))[0]
                bm, bmult = -999.0, (1.15, 1.05)
                for m1 in np.linspace(1.00, 1.34, 15):
                    for m2 in np.linspace(0.92, 1.24, 14):
                        pr_tr = np.argmax(pb_oof[tr_i] * np.array([[1.0, m1, m2]]), axis=1)
                        # Check predicted Class-0 rate on high-P(test) subset so it doesn't collapse >75% to Class 0!
                        hp_tr = np.where(mc_high_ptest & (folds != fold))[0]
                        pr_hp = np.argmax(pb_oof[hp_tr] * np.array([[1.0, m1, m2]]), axis=1)
                        c0_rate = float(np.mean(pr_hp == 0))
                        c2_rate = float(np.mean(pr_hp == 2))
                        prior_pen = 0.25 * max(0.0, c0_rate - 0.728) ** 2 + 0.25 * max(0.0, 0.082 - c2_rate) ** 2
                        sc = weighted_mcc_3class(y_cls[tr_i], pr_tr, w_dom[tr_i]) - 0.018 * ((m1 - 1.12) ** 2 + (m2 - 1.04) ** 2) - prior_pen
                        if sc > bm:
                            bm, bmult = sc, (float(m1), float(m2))
                nested_pred[va_i] = np.argmax(pb_oof[va_i] * np.array([[1.0, bmult[0], bmult[1]]]), axis=1)

            nov_mcc = weighted_mcc_3class(y_cls[mc_novel], nested_pred[mc_novel], w_dom[mc_novel])
            all_mcc = float(matthews_corrcoef(y_cls[mc], nested_pred[mc]))
            hp_mcc = float(matthews_corrcoef(y_cls[mc_high_ptest], nested_pred[mc_high_ptest]))
            print(f"   [t-CDF={b_t:.2f}, 99Q={g_q:.2f}] Novel-Dom MCC={nov_mcc:.4f} | High-P(test) MCC={hp_mcc:.4f} | All-Train MCC={all_mcc:.4f}")
            combo = nov_mcc + 0.35 * hp_mcc + 0.25 * all_mcc
            if combo > best_score_combo:
                best_score_combo = combo
                best_nested_nov = nov_mcc
                best_nested_all = all_mcc
                best_cfg_h = (b_t, g_q)

    b_tf, g_qf = best_cfg_h
    pb_oof_f = (1.0 - b_tf - g_qf) * p24_oof + b_tf * tcdf_oof + g_qf * qcdf_oof
    pb_te_f = (1.0 - b_tf - g_qf) * p24_te + b_tf * tcdf_te + g_qf * qcdf_te

    bm, bmult_f = -999.0, (1.16, 1.06)
    for m1 in np.linspace(1.00, 1.34, 18):
        for m2 in np.linspace(0.92, 1.24, 17):
            pr_tr = np.argmax(pb_oof_f[mc_novel] * np.array([[1.0, m1, m2]]), axis=1)
            pr_te = np.argmax(pb_te_f * np.array([[1.0, m1, m2]]), axis=1)
            c0_te = float(np.mean(pr_te == 0))
            c2_te = float(np.mean(pr_te == 2))
            # Prevent 5-fold ensemble variance shrinkage on test from inflating Class-0 above ~72.5% or starving Class-2 below ~8.8%!
            prior_pen = 0.40 * max(0.0, c0_te - 0.725) ** 2 + 0.40 * max(0.0, 0.088 - c2_te) ** 2 + 0.25 * max(0.0, 0.685 - c0_te) ** 2
            sc = weighted_mcc_3class(y_cls[mc_novel], pr_tr, w_dom[mc_novel]) - 0.018 * ((m1 - 1.12) ** 2 + (m2 - 1.04) ** 2) - prior_pen
            if sc > bm:
                bm, bmult_f = sc, (float(m1), float(m2))

    final_cls_te = np.argmax(pb_te_f * np.array([[1.0, bmult_f[0], bmult_f[1]]]), axis=1)
    argmax_all = float(matthews_corrcoef(y_cls[mc], np.argmax(pb_oof_f[mc], axis=1)))
    dist_te = {int(c): int(np.sum(final_cls_te == c)) for c in (0, 1, 2)}
    dist_pct = {k_c: round(100.0 * v / len(final_cls_te), 2) for k_c, v in dist_te.items()}
    wc_dict = {m: round(float(w), 3) for m, w in zip(cnames, wc) if w > 0.005}

    print(f"\n   🔥 Active 24-Classifier Weights: {wc_dict} + Student-t CDF={b_tf:.2f} + 99Q-CDF={g_qf:.2f}")
    print(
        f"   🏆🏆🏆 [v6.0 FINAL hERG ENSEMBLE] Novel-TestDomain Nested MCC={best_nested_nov:.4f} | "
        f"Nested All-Train MCC={best_nested_all:.4f} | Pure-Argmax All-Train MCC={argmax_all:.4f}"
    )
    print(f"   Anti-Shrinkage Multipliers=[1.0, {bmult_f[0]:.3f}, {bmult_f[1]:.3f}] | Test Class Dist={dist_te} ({dist_pct}%)")

    report["hERG"] = {
        "models": cscores,
        "classifier_weights": wc_dict,
        "student_t_cdf_weight": b_tf,
        "nonparam_99q_cdf_weight": g_qf,
        "novel_testdomain_nested_MCC": round(best_nested_nov, 4),
        "nested_all_train_MCC": round(best_nested_all, 4),
        "full_oof_argmax_MCC": round(argmax_all, 4),
        "domain_multipliers": [1.0, round(bmult_f[0], 3), round(bmult_f[1], 3)],
        "test_class_distribution": dist_te,
        "test_class_pct": dist_pct,
    }

    reg_csv = SUB_DIR / "pharebio_v6_regression_submission.csv"
    with reg_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Molecule_Name", "SMILES", "HLM_CLint", "MDCK-MDR1_Papp", "PPB_fu", "RPTEC_Cytotoxicity"])
        for i, r in enumerate(test_rows):
            w.writerow([
                r["Molecule_Name"].strip(),
                r["SMILES"].strip(),
                round(float(final_reg_te["HLM_CLint"][i]), 5),
                round(float(final_reg_te["MDCK-MDR1_Papp"][i]), 6),
                round(float(final_reg_te["PPB_fu"][i]), 6),
                round(float(final_reg_te["RPTEC_Cytotoxicity"][i]), 4),
            ])

    cls_csv = SUB_DIR / "pharebio_v6_classification_submission.csv"
    with cls_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Molecule_Name", "SMILES", "hERG_Tier"])
        for i, r in enumerate(test_rows):
            w.writerow([r["Molecule_Name"].strip(), r["SMILES"].strip(), int(final_cls_te[i])])

    with reg_csv.open("r", encoding="utf-8") as f:
        rr = list(csv.DictReader(f))
    assert len(rr) == ACTIVITY_DATASET_SIZE
    for col, is_l10, _, _ in REG_SPECS:
        arr = np.array([float(x[col]) for x in rr])
        assert np.isfinite(arr).all() and (not is_l10 or (arr > 0).all())
        assert len(np.unique(arr)) > 1 and np.std(arr) >= MIN_PREDICTION_CV * abs(np.mean(arr))

    with cls_csv.open("r", encoding="utf-8") as f:
        cr = list(csv.DictReader(f))
    assert len(cr) == ACTIVITY_DATASET_SIZE
    cv = [int(x["hERG_Tier"]) for x in cr]
    assert set(cv) <= {0, 1, 2} and len(set(cv)) > 1

    (SUB_DIR / "v6_evaluation_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n✅✅ v6.0 WORLD-TOP-5 CHAMPIONSHIP SUBMISSIONS VERIFIED!\n   - {reg_csv}\n   - {cls_csv}")


if __name__ == "__main__":
    main()
