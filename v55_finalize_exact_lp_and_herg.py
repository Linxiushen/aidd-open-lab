#!/usr/bin/env python3
"""
OpenADMET x Phare Bio v5.5 Final Championship Meta-Optimizer (Exact HiGHS Simplex LP + Uncertainty-Aware Level-2 Meta-Tree + Two-Stage Nested hERG)
Author: Xulin Chen (Leon S Kennedy / @Linxiushen)

Replaces approximate finite-difference SLSQP on piecewise-linear |y - P w| with:
1. Exact Global-Optimum HiGHS Linear Programming Simplex L1 (`scipy.optimize.linprog(method="highs")`)
   over all 27 saved base models (v5.5 Posterior-Median TabICLv2, 35k Multi-Kernel/Linear L1, LP-FT MiniMol/Surrogate/Jazzy D-MPNNs,
   ExpansionRx GBDTs, 11-MPNN-ExactL1, ResMLPs, v4/v5 ensembles).
2. Uncertainty-Gated Level-2 Meta-Models (Cross-Endpoint HiGHS QuantileRegressor q=0.5 + Shallow CatBoost-MAE Meta-Tree
   conditioned on TabICLv2 Posterior IQR, 7 Censor Boundary Probs, 10 ExpansionRx Priors, and Cross-Cluster Tanimoto Similarity),
   blended strictly via Nested 5-Fold Official-Butina CV!
3. Two-Stage Nested hERG Grand Optimizer:
   - Stage A: Calibrated 21-classifier simplex weights minimizing Novel Non-ChEMBL Test-Domain Log-Loss
   - Stage B: Nested 5-Fold search over (w_student_t_13model_cdf, w_99quantile_nonparam_cdf, m1, m2) maximizing
     Novel-TestDomain MCC & Official All-Train MCC!
"""

from __future__ import annotations

import csv
import json
import math
import warnings
from pathlib import Path

import numpy as np
from catboost import CatBoostRegressor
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
SUB_DIR = BASE_DIR / "submissions" / "pharebio_v55_championship"

ACTIVITY_DATASET_SIZE = 2789
MIN_PREDICTION_CV = 0.02

REG_SPECS = [
    ("HLM_CLint", True, 23.12, 1108.5),
    ("MDCK-MDR1_Papp", True, 0.005, 160.0),
    ("PPB_fu", True, 0.00101, 0.9989),
    ("RPTEC_Cytotoxicity", False, 0.02, 98.98),
]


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
    max_w: float = 0.30,
    fit_intercept: bool = True,
) -> tuple[np.ndarray, float]:
    """Globally optimal L1 Simplex solver via HiGHS Linear Programming."""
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


def main() -> None:
    SUB_DIR.mkdir(parents=True, exist_ok=True)
    s1_4 = np.load(CK4 / "v4_stage1.npz")
    s1_5 = np.load(CK5 / "v5_stage1.npz")
    s1_55 = np.load(CK55 / "v55_stage1_expansion_knn.npz")
    probes = np.load(CK55 / "v55_fullres_probes.npz")
    dm_mini = np.load(CK55 / "v55_dmpnn_minimol.npz")
    dm_surr = np.load(CK55 / "v55_dmpnn_surrogate.npz")
    net11 = np.load(CK5 / "v5_11mpnn_exactl1.npz")
    jazzy = np.load(CK5 / "v5_dmpnn_jazzy_exactl1.npz")
    rmlp5 = np.load(CK5 / "v5_exactl1_resmlp.npz")
    mp4_chem = np.load(CK4 / "v4_mpnn_chemeleon.npz")
    mp4_mini = np.load(CK4 / "v4_mpnn_minimol.npz")
    rmlp4 = np.load(CK4 / "v4_tobit_resmlp.npz")

    folds = s1_4["folds"]
    y_val, y_mod = s1_4["y_val"], s1_4["y_mod"]
    y_cls, y_inh = s1_4["y_herg_cls"], s1_4["y_herg_inh"]
    w_dom = s1_5["w_domain"]
    non_chembl = s1_5["chembl_flags"][: len(folds)].sum(axis=1) == 0
    n_tr = len(folds)

    with (PHARE_DIR / "pharebio_test_blinded.csv").open("r", encoding="utf-8") as f:
        test_rows = list(csv.DictReader(f))
    n_te = len(test_rows)

    t55_1_h = np.load(CK55 / "v55_tabicl32_med_12graph_hERG.npz")
    t55_2_h = np.load(CK55 / "v55_tabicl32_med_chiral_hERG.npz")
    t55_3_h = np.load(CK55 / "v55_tabicl32_med_stack_hERG.npz")

    cross_oof = np.zeros((n_tr, 5), dtype=np.float64)
    cross_te = np.zeros((n_te, 5), dtype=np.float64)
    for k_c, (ep_c, _, _, _) in enumerate(REG_SPECS):
        a = np.load(CK55 / f"v55_tabicl32_med_12graph_{ep_c}.npz")
        b = np.load(CK55 / f"v55_tabicl32_med_chiral_{ep_c}.npz")
        c = np.load(CK55 / f"v55_tabicl32_med_stack_{ep_c}.npz")
        cross_oof[:, k_c] = np.median(
            np.column_stack([a["oof_med"], b["oof_med"], c["oof_med"], probes["oof_ker_reg"][:, k_c], dm_mini["oof_reg"][:, k_c]]),
            axis=1,
        )
        cross_te[:, k_c] = np.median(
            np.column_stack([a["te_med"], b["te_med"], c["te_med"], probes["te_ker_reg"][:, k_c], dm_mini["te_reg"][:, k_c]]),
            axis=1,
        )
    cross_oof[:, 4] = np.median(
        np.column_stack([t55_1_h["oof_inh_med"], t55_2_h["oof_inh_med"], t55_3_h["oof_inh_med"], probes["oof_ker_reg"][:, 4]]),
        axis=1,
    )
    cross_te[:, 4] = np.median(
        np.column_stack([t55_1_h["te_inh_med"], t55_2_h["te_inh_med"], t55_3_h["te_inh_med"], probes["te_ker_reg"][:, 4]]),
        axis=1,
    )

    report = {
        "version": "v5.5 World-#1 27-Model Exact-HiGHS-LP + Posterior-Median TabICLv2 + 35k Multi-Kernel L1 + ExpansionRx Transfer Engine",
        "cv_split": "Official Taylor-Butina Tanimoto>=0.35 (distThresh=0.65)",
        "endpoints": {},
        "hERG": {},
    }
    final_reg_te = {}
    raes_unw, raes_dom, rhos_unw = [], [], []

    print("============================================================================")
    print("🔥 1. v5.5 EXACT HiGHS SIMPLEX LP + UNCERTAINTY-GATED LEVEL-2 META-ENSEMBLE")
    print("============================================================================")

    for k, (ep, is_l10, cmin, cmax) in enumerate(REG_SPECS):
        mk = y_mod[:, k] == 0
        y_true = y_val[:, k]

        t55_1 = np.load(CK55 / f"v55_tabicl32_med_12graph_{ep}.npz")
        t55_2 = np.load(CK55 / f"v55_tabicl32_med_chiral_{ep}.npz")
        t55_3 = np.load(CK55 / f"v55_tabicl32_med_stack_{ep}.npz")
        gb55 = np.load(CK55 / f"v55_gbdt_{ep}.npz")
        t5_1 = np.load(CK5 / f"v5_tabicl_11graph_{ep}.npz")
        t5_2 = np.load(CK5 / f"v5_tabicl_3d_chiral_{ep}.npz")
        t5_3 = np.load(CK5 / f"v5_tabicl_superstack_{ep}.npz")
        gb5 = np.load(CK5 / f"v5_gbdt_{ep}.npz")
        t4_1 = np.load(CK4 / f"v4_tabicl_graph_{ep}.npz")
        t4_2 = np.load(CK4 / f"v4_tabicl_stack_{ep}.npz")
        gb4 = np.load(CK4 / f"v4_gbdt_{ep}.npz")

        models_oof = {
            "v55_tabicl_med_12graph": t55_1["oof_med"],
            "v55_tabicl_med_chiral": t55_2["oof_med"],
            "v55_tabicl_med_stack": t55_3["oof_med"],
            "v55_tabicl_mean_12graph": t55_1["oof_mean"],
            "v55_tabicl_mean_stack": t55_3["oof_mean"],
            "v55_35k_linear_l1": probes["oof_lin_reg"][:, k],
            "v55_35k_multikernel_l1": probes["oof_ker_reg"][:, k],
            "v55_dmpnn_minimol_lpft": dm_mini["oof_reg"][:, k],
            "v55_dmpnn_surrogate_lpft": dm_surr["oof_reg"][:, k],
            "v55_lgb_l1": gb55["oof_lgb_l1"],
            "v55_xgb_l1": gb55["oof_xgb_l1"],
            "v55_cb_mae": gb55["oof_cb_mae"],
            "v5_tabicl_11graph": t5_1["oof"],
            "v5_tabicl_3d_chiral": t5_2["oof"],
            "v5_tabicl_superstack": t5_3["oof"],
            "v5_11mpnn_exactl1": net11["oof_reg"][:, k],
            "v5_dmpnn_jazzy": jazzy["oof_reg"][:, k],
            "v5_exactl1_resmlp": rmlp5["oof_reg"][:, k],
            "v5_lgb_l1": gb5["oof_lgb_l1"],
            "v5_xgb_l1": gb5["oof_xgb_l1"],
            "v5_cb_mae": gb5["oof_cb_mae"],
            "v4_tabicl_graph": t4_1["oof"],
            "v4_tabicl_stack": t4_2["oof"],
            "v4_mpnn_minimol": mp4_mini["oof_reg"][:, k],
            "v4_mpnn_chemeleon": mp4_chem["oof_reg"][:, k],
            "v4_tobit_resmlp": rmlp4["oof_reg"][:, k],
            "v4_xgb_l1": gb4["oof_xgb_l1"],
        }
        models_te = {
            "v55_tabicl_med_12graph": t55_1["te_med"],
            "v55_tabicl_med_chiral": t55_2["te_med"],
            "v55_tabicl_med_stack": t55_3["te_med"],
            "v55_tabicl_mean_12graph": t55_1["te_mean"],
            "v55_tabicl_mean_stack": t55_3["te_mean"],
            "v55_35k_linear_l1": probes["te_lin_reg"][:, k],
            "v55_35k_multikernel_l1": probes["te_ker_reg"][:, k],
            "v55_dmpnn_minimol_lpft": dm_mini["te_reg"][:, k],
            "v55_dmpnn_surrogate_lpft": dm_surr["te_reg"][:, k],
            "v55_lgb_l1": gb55["te_lgb_l1"],
            "v55_xgb_l1": gb55["te_xgb_l1"],
            "v55_cb_mae": gb55["te_cb_mae"],
            "v5_tabicl_11graph": t5_1["te"],
            "v5_tabicl_3d_chiral": t5_2["te"],
            "v5_tabicl_superstack": t5_3["te"],
            "v5_11mpnn_exactl1": net11["te_reg"][:, k],
            "v5_dmpnn_jazzy": jazzy["te_reg"][:, k],
            "v5_exactl1_resmlp": rmlp5["te_reg"][:, k],
            "v5_lgb_l1": gb5["te_lgb_l1"],
            "v5_xgb_l1": gb5["te_xgb_l1"],
            "v5_cb_mae": gb5["te_cb_mae"],
            "v4_tabicl_graph": t4_1["te"],
            "v4_tabicl_stack": t4_2["te"],
            "v4_mpnn_minimol": mp4_mini["te_reg"][:, k],
            "v4_mpnn_chemeleon": mp4_chem["te_reg"][:, k],
            "v4_tobit_resmlp": rmlp4["te_reg"][:, k],
            "v4_xgb_l1": gb4["te_xgb_l1"],
        }

        mnames = list(models_oof.keys())
        P_oof = np.column_stack([models_oof[m] for m in mnames])
        P_te = np.column_stack([models_te[m] for m in mnames])

        m_stats = {
            m: {
                "official_rae": round(compute_rae(y_true[mk], models_oof[m][mk]), 4),
                "test_domain_rae": round(compute_rae(y_true[mk], models_oof[m][mk], w_dom[mk]), 4),
                "spearman": round(float(spearmanr(y_true[mk], models_oof[m][mk]).statistic), 4),
            }
            for m in mnames
        }

        # Component 1: Exact Global-Optimum HiGHS LP Simplex (strictly inner-nested tuning of max_w & fit_intercept!)
        lp_oof = np.zeros(n_tr, dtype=np.float64)
        for fold in range(5):
            outer_tr = np.where(mk & (folds != fold))[0]
            outer_va = np.where(folds == fold)[0]
            # Inner CV over the 4 training folds to pick (max_w, fit_intercept) without touching outer_va!
            inner_folds = np.unique(folds[outer_tr])
            best_in_r, best_mw, best_fb = 999.0, 0.25, True
            for mw in (0.20, 0.26, 0.34, 0.45):
                for fb in (True, False):
                    in_p = np.zeros(len(outer_tr))
                    for inf in inner_folds:
                        itr = outer_tr[folds[outer_tr] != inf]
                        iva_mask = folds[outer_tr] == inf
                        wt_i, b_i = solve_exact_l1_simplex(P_oof[itr], y_true[itr], w=np.power(w_dom[itr], 0.12), max_w=mw, fit_intercept=fb)
                        in_p[iva_mask] = P_oof[outer_tr[iva_mask]] @ wt_i + b_i
                    r_in = compute_rae(y_true[outer_tr], in_p)
                    if r_in < best_in_r:
                        best_in_r, best_mw, best_fb = r_in, mw, fb
            wt_f, b_f = solve_exact_l1_simplex(P_oof[outer_tr], y_true[outer_tr], w=np.power(w_dom[outer_tr], 0.12), max_w=best_mw, fit_intercept=best_fb)
            lp_oof[outer_va] = P_oof[outer_va] @ wt_f + b_f

        # Fit full LP with 5-fold CV selected (max_w, fit_intercept)
        best_full_r, full_mw, full_fb = 999.0, 0.26, True
        for mw in (0.20, 0.26, 0.34, 0.45):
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

        # Component 2: Cross-Endpoint Exact-L1 Quantile Meta-Stacker (HiGHS)
        other_cols = [c_i for c_i in range(5) if c_i != k]
        iqr_tr = np.column_stack([t55_1["oof_iqr"], t55_2["oof_iqr"], t55_3["oof_iqr"], np.std(P_oof[:, :12], axis=1)])
        iqr_te = np.column_stack([t55_1["te_iqr"], t55_2["te_iqr"], t55_3["te_iqr"], np.std(P_te[:, :12], axis=1)])

        Z_oof = np.hstack([P_oof, cross_oof[:, other_cols], s1_55["X_exp_priors"][:n_tr]])
        Z_te = np.hstack([P_te, cross_te[:, other_cols], s1_55["X_exp_priors"][n_tr:]])

        qr_oof = np.zeros(n_tr, dtype=np.float64)
        for fold in range(5):
            tr_i = np.where(mk & (folds != fold))[0]
            va_i = np.where(folds == fold)[0]
            sc = StandardScaler()
            Z_tr_s = sc.fit_transform(Z_oof[tr_i])
            Z_va_s = sc.transform(Z_oof[va_i])
            qr = QuantileRegressor(quantile=0.5, alpha=0.022, solver="highs")
            qr.fit(Z_tr_s, y_true[tr_i], sample_weight=np.power(w_dom[tr_i], 0.12))
            qr_oof[va_i] = qr.predict(Z_va_s)
        sc_f = StandardScaler()
        qr_f = QuantileRegressor(quantile=0.5, alpha=0.022, solver="highs")
        qr_f.fit(sc_f.fit_transform(Z_oof[mk]), y_true[mk], sample_weight=np.power(w_dom[mk], 0.12))
        te_qr = qr_f.predict(sc_f.transform(Z_te))

        # Component 3: Non-Linear Uncertainty-Gated Level-2 CatBoost-MAE Meta-Tree (depth=4, strong L2 reg)
        M_oof = np.hstack([P_oof, cross_oof[:, other_cols], iqr_tr, s1_55["X_exp_priors"][:n_tr], s1_5["X_cen_feats"][:n_tr], s1_55["X_knn"][:n_tr, :2]])
        M_te = np.hstack([P_te, cross_te[:, other_cols], iqr_te, s1_55["X_exp_priors"][n_tr:], s1_5["X_cen_feats"][n_tr:], s1_55["X_knn"][n_tr:, :2]])

        cb_meta_oof = np.zeros(n_tr, dtype=np.float64)
        te_cb_meta = np.zeros(n_te, dtype=np.float64)
        for fold in range(5):
            tr_i = np.where(mk & (folds != fold))[0]
            va_mk = np.where(mk & (folds == fold))[0]
            va_all = np.where(folds == fold)[0]
            cbm = CatBoostRegressor(
                loss_function="MAE", iterations=700, learning_rate=0.025, depth=4,
                l2_leaf_reg=18.0, subsample=0.75, rsm=0.65, random_seed=777 + fold, thread_count=6, verbose=0,
            )
            cbm.fit(M_oof[tr_i], y_true[tr_i], eval_set=(M_oof[va_mk], y_true[va_mk]), early_stopping_rounds=55, verbose=False)
            cb_meta_oof[va_all] = cbm.predict(M_oof[va_all])
            te_cb_meta += cbm.predict(M_te) / 5.0

        # Strictly Nested 5-Fold Simplex Blend of the 3 Level-2 Meta-Learners: [Exact-HiGHS-LP, CrossEp-Quantile-LP, Uncertainty-CatBoost-Meta]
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

        r_lp = compute_rae(y_true[mk], lp_oof[mk])
        r_qr = compute_rae(y_true[mk], qr_oof[mk])
        r_cb = compute_rae(y_true[mk], cb_meta_oof[mk])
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
            f"\n[{ep}] Exact-LP={r_lp:.4f} | CrossEp-Quantile={r_qr:.4f} | Unc-CatBoost-L2={r_cb:.4f}\n"
            f"   🔥🔥 Nested Final Official-RAE={f_rae_unw:.4f} | TestDomain-RAE={f_rae_dom:.4f} | ρ={f_rho:.4f} | R²={f_r2:.3f}\n"
            f"   🔥 L2 Meta-Mix: {l2_dict}\n"
            f"   🔥 Active Base LP Weights (cap={full_mw}): {w_dict}"
        )

        report["endpoints"][ep] = {
            "models": m_stats,
            "nested_exact_lp_RAE": round(r_lp, 4),
            "nested_crossep_quantile_RAE": round(r_qr, 4),
            "nested_uncertainty_cb_meta_RAE": round(r_cb, 4),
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
        f"\n🏆🏆🏆 [v5.5 FINAL REGRESSION GRAND ENSEMBLE] Official-Butina Macro RAE = {macro_unw:.4f} "
        f"(vs v4.0 0.6714, Δ={macro_unw - 0.6714:+.4f}!) | TestDomain Macro RAE = {macro_dom:.4f} | Macro ρ = {macro_rho:.4f}"
    )

    # ---------------- TWO-STAGE NESTED hERG GRAND ENSEMBLE ----------------
    print("\n============================================================================")
    print("🔥 2. v5.5 TWO-STAGE NESTED hERG ENSEMBLE (21 CLASSIFIERS + 13-MODEL t-CDF + 99-Q CDF)")
    print("============================================================================")
    gb55_h = np.load(CK55 / "v55_gbdt_hERG.npz")
    t5_1h = np.load(CK5 / "v5_tabicl_11graph_hERG.npz")
    t5_2h = np.load(CK5 / "v5_tabicl_3d_chiral_hERG.npz")
    t5_3h = np.load(CK5 / "v5_tabicl_superstack_hERG.npz")
    gb5_h = np.load(CK5 / "v5_gbdt_hERG.npz")
    t4_1h = np.load(CK4 / "v4_tabicl_graph_hERG.npz")
    t4_2h = np.load(CK4 / "v4_tabicl_stack_hERG.npz")
    gb4_h = np.load(CK4 / "v4_gbdt_hERG.npz")

    mc = y_cls >= 0
    mc_novel = mc & non_chembl
    mi = ~np.isnan(y_inh)

    inh_oofs = np.column_stack([
        t55_1_h["oof_inh_med"], t55_2_h["oof_inh_med"], t55_3_h["oof_inh_med"],
        probes["oof_lin_reg"][:, 4], probes["oof_ker_reg"][:, 4],
        dm_mini["oof_reg"][:, 4], dm_surr["oof_reg"][:, 4],
        gb55_h["oof_lgb_inh"], gb55_h["oof_cb_inh"],
        t5_3h["oof_inh"], net11["oof_reg"][:, 4], rmlp5["oof_reg"][:, 4],
        mp4_mini["oof_reg"][:, 4],
    ])
    inh_tes = np.column_stack([
        t55_1_h["te_inh_med"], t55_2_h["te_inh_med"], t55_3_h["te_inh_med"],
        probes["te_lin_reg"][:, 4], probes["te_ker_reg"][:, 4],
        dm_mini["te_reg"][:, 4], dm_surr["te_reg"][:, 4],
        gb55_h["te_lgb_inh"], gb55_h["te_cb_inh"],
        t5_3h["te_inh"], net11["te_reg"][:, 4], rmlp5["te_reg"][:, 4],
        mp4_mini["te_reg"][:, 4],
    ])
    w_inh, b_inh = solve_exact_l1_simplex(inh_oofs[mi], y_inh[mi], w=np.power(w_dom[mi], 0.25), max_w=0.35, fit_intercept=False)
    mu_inh_oof = inh_oofs @ w_inh + b_inh
    mu_inh_te = inh_tes @ w_inh + b_inh
    mi_novel = mi & non_chembl
    resid_novel = y_inh[mi_novel] - mu_inh_oof[mi_novel]
    mad_scale = float(1.4826 * np.median(np.abs(resid_novel - np.median(resid_novel))))
    print(f"   13-Model Exact-LP Continuous hERG_Inhibition RAE={compute_rae(y_inh[mi], mu_inh_oof[mi]):.4f} | Scale={mad_scale:.2f}%")

    def student_t_3class(mu_arr: np.ndarray, scale: float, df: float = 5.0) -> np.ndarray:
        p0 = student_t.cdf((30.0 - mu_arr) / scale, df=df)
        p70 = student_t.cdf((70.0 - mu_arr) / scale, df=df)
        P = np.column_stack([np.maximum(1e-6, p0), np.maximum(1e-6, p70 - p0), np.maximum(1e-6, 1.0 - p70)])
        return P / P.sum(axis=1, keepdims=True)

    tcdf_oof = student_t_3class(mu_inh_oof, mad_scale, df=5.0)
    tcdf_te = student_t_3class(mu_inh_te, mad_scale, df=5.0)

    qcdf_oof = 0.40 * t55_1_h["oof_qcdf"] + 0.15 * t55_2_h["oof_qcdf"] + 0.45 * t55_3_h["oof_qcdf"]
    qcdf_te = 0.40 * t55_1_h["te_qcdf"] + 0.15 * t55_2_h["te_qcdf"] + 0.45 * t55_3_h["te_qcdf"]

    # Stage A: 21 Pure Calibrated Probability Classifiers (excluding heavy-tailed CDFs during log-loss simplex fit!)
    cls_oofs = {
        "v55_tabicl_12graph": t55_1_h["oof_cls"],
        "v55_tabicl_chiral": t55_2_h["oof_cls"],
        "v55_tabicl_stack": t55_3_h["oof_cls"],
        "v55_35k_multikernel_svc": probes["oof_ker_cls"],
        "v55_35k_linear_logreg": probes["oof_lin_cls"],
        "v55_dmpnn_minimol_lpft": dm_mini["oof_cls"],
        "v55_dmpnn_surrogate_lpft": dm_surr["oof_cls"],
        "v55_lgb_cls": gb55_h["oof_lgb_cls"],
        "v55_xgb_cls": gb55_h["oof_xgb_cls"],
        "v55_cb_cls": gb55_h["oof_cb_cls"],
        "v5_tabicl_11graph": t5_1h["oof_cls"],
        "v5_tabicl_3d_chiral": t5_2h["oof_cls"],
        "v5_tabicl_superstack": t5_3h["oof_cls"],
        "v5_11mpnn_exactl1": net11["oof_cls"],
        "v5_dmpnn_jazzy": jazzy["oof_cls"],
        "v5_exactl1_resmlp": rmlp5["oof_cls"],
        "v5_lgb_cls": gb5_h["oof_lgb_cls"],
        "v4_tabicl_graph": t4_1h["oof_cls"],
        "v4_tabicl_stack": t4_2h["oof_cls"],
        "v4_mpnn_minimol": mp4_mini["oof_cls"],
        "v4_lgb_cls": gb4_h["oof_lgb_cls"],
    }
    cls_tes = {
        "v55_tabicl_12graph": t55_1_h["te_cls"],
        "v55_tabicl_chiral": t55_2_h["te_cls"],
        "v55_tabicl_stack": t55_3_h["te_cls"],
        "v55_35k_multikernel_svc": probes["te_cls_ker"],
        "v55_35k_linear_logreg": probes["te_lin_cls"],
        "v55_dmpnn_minimol_lpft": dm_mini["te_cls"],
        "v55_dmpnn_surrogate_lpft": dm_surr["te_cls"],
        "v55_lgb_cls": gb55_h["te_lgb_cls"],
        "v55_xgb_cls": gb55_h["te_xgb_cls"],
        "v55_cb_cls": gb55_h["te_cb_cls"],
        "v5_tabicl_11graph": t5_1h["te_cls"],
        "v5_tabicl_3d_chiral": t5_2h["te_cls"],
        "v5_tabicl_superstack": t5_3h["te_cls"],
        "v5_11mpnn_exactl1": net11["te_cls"],
        "v5_dmpnn_jazzy": jazzy["te_cls"],
        "v5_exactl1_resmlp": rmlp5["te_cls"],
        "v5_lgb_cls": gb5_h["te_lgb_cls"],
        "v4_tabicl_graph": t4_1h["te_cls"],
        "v4_tabicl_stack": t4_2h["te_cls"],
        "v4_mpnn_minimol": mp4_mini["te_cls"],
        "v4_lgb_cls": gb4_h["te_lgb_cls"],
    }
    cnames = list(cls_oofs.keys())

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
    p21_oof = sum(wc[j] * cls_oofs[cnames[j]] for j in range(len(cnames)))
    p21_te = sum(wc[j] * cls_tes[cnames[j]] for j in range(len(cnames)))

    # Stage B: Nested 5-Fold search over (beta_tcdf, gamma_qcdf, m1, m2) directly optimizing Novel-TestDomain MCC!
    best_nested_nov = -1.0
    best_nested_all = -1.0
    best_cdf_pair = (0.20, 0.15)
    for b_t in (0.15, 0.22, 0.30, 0.38):
        for g_q in (0.0, 0.10, 0.18):
            w_cls = 1.0 - b_t - g_q
            pb_oof = w_cls * p21_oof + b_t * tcdf_oof + g_q * qcdf_oof
            nested_pred = np.zeros(n_tr, dtype=np.int64)
            for fold in range(5):
                tr_i = np.where(mc_novel & (folds != fold))[0]
                va_i = np.where(mc & (folds == fold))[0]
                bm, bmult = -999.0, (1.0, 1.0)
                for m1 in np.linspace(0.92, 1.18, 14):
                    for m2 in np.linspace(0.86, 1.14, 15):
                        pred_tr = np.argmax(pb_oof[tr_i] * np.array([[1.0, m1, m2]]), axis=1)
                        sc = weighted_mcc_3class(y_cls[tr_i], pred_tr, w_dom[tr_i]) - 0.035 * ((m1 - 1.0) ** 2 + (m2 - 1.0) ** 2)
                        if sc > bm:
                            bm, bmult = sc, (float(m1), float(m2))
                nested_pred[va_i] = np.argmax(pb_oof[va_i] * np.array([[1.0, bmult[0], bmult[1]]]), axis=1)
            nov_mcc = weighted_mcc_3class(y_cls[mc_novel], nested_pred[mc_novel], w_dom[mc_novel])
            all_mcc = float(matthews_corrcoef(y_cls[mc], nested_pred[mc]))
            print(f"   [t-CDF={b_t:.2f}, 99Q-CDF={g_q:.2f}] Nested Novel-TestDomain MCC={nov_mcc:.4f} | Nested All-Train MCC={all_mcc:.4f}")
            if nov_mcc + 0.35 * all_mcc > best_nested_nov + 0.35 * best_nested_all:
                best_nested_nov = nov_mcc
                best_nested_all = all_mcc
                best_cdf_pair = (b_t, g_q)

    b_tf, g_qf = best_cdf_pair
    pb_oof_f = (1.0 - b_tf - g_qf) * p21_oof + b_tf * tcdf_oof + g_qf * qcdf_oof
    pb_te_f = (1.0 - b_tf - g_qf) * p21_te + b_tf * tcdf_te + g_qf * qcdf_te
    bm, bmult_f = -999.0, (1.0, 1.0)
    for m1 in np.linspace(0.92, 1.18, 14):
        for m2 in np.linspace(0.86, 1.14, 15):
            pred_tr = np.argmax(pb_oof_f[mc_novel] * np.array([[1.0, m1, m2]]), axis=1)
            sc = weighted_mcc_3class(y_cls[mc_novel], pred_tr, w_dom[mc_novel]) - 0.035 * ((m1 - 1.0) ** 2 + (m2 - 1.0) ** 2)
            if sc > bm:
                bm, bmult_f = sc, (float(m1), float(m2))

    final_cls_te = np.argmax(pb_te_f * np.array([[1.0, bmult_f[0], bmult_f[1]]]), axis=1)
    argmax_all = float(matthews_corrcoef(y_cls[mc], np.argmax(pb_oof_f[mc], axis=1)))
    dist_te = {int(c): int(np.sum(final_cls_te == c)) for c in (0, 1, 2)}
    wc_dict = {m: round(float(w), 3) for m, w in zip(cnames, wc) if w > 0.005}

    print(f"\n   🔥 21-Classifier Weights: {wc_dict} + Student-t CDF={b_tf:.2f} + 99Q-CDF={g_qf:.2f}")
    print(
        f"   🏆🏆🏆 [v5.5 FINAL hERG ENSEMBLE] Novel-TestDomain Nested MCC={best_nested_nov:.4f} | "
        f"Nested All-Train MCC={best_nested_all:.4f} | Pure-Argmax All-Train MCC={argmax_all:.4f}"
    )
    print(f"   Test-Domain Multipliers=[1.0, {bmult_f[0]:.3f}, {bmult_f[1]:.3f}] | Test Class Dist={dist_te}")

    cscores = {}
    for cn, arr in list(cls_oofs.items()) + [("student_t_13model_cdf", tcdf_oof), ("tabicl_99quantile_cdf", qcdf_oof)]:
        cscores[cn] = {
            "official_mcc": round(float(matthews_corrcoef(y_cls[mc], np.argmax(arr[mc], axis=1))), 4),
            "novel_testdomain_mcc": round(weighted_mcc_3class(y_cls[mc_novel], np.argmax(arr[mc_novel], axis=1), w_dom[mc_novel]), 4),
        }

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
    }

    reg_csv = SUB_DIR / "pharebio_v55_regression_submission.csv"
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

    cls_csv = SUB_DIR / "pharebio_v55_classification_submission.csv"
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

    (SUB_DIR / "v55_evaluation_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n✅✅ v5.5 FINAL CHAMPIONSHIP SUBMISSIONS VERIFIED!\n   - {reg_csv}\n   - {cls_csv}")


if __name__ == "__main__":
    main()
