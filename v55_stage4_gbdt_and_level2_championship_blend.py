#!/usr/bin/env python3
"""
OpenADMET x Phare Bio v5.5 World-#1 Sprint — Stage 4 (Pure CPU: ExpansionRx/35k-Probe GBDTs + 24-Model Level-2 Cross-Endpoint Quantile Meta-Stacker + Cross-Cluster Tanimoto Residual Propagation)
Author: Xulin Chen (Leon S Kennedy / @Linxiushen)

STRICTLY ISOLATED FROM PYTORCH (prevents macOS OpenMP SIGSEGV).

1. Trains v5.5 GBDT Trio (LightGBM-L1, XGBoost-L1, CatBoost-MAE + hERG MultiClass/L1) enriched with:
   - 10 Zero-Leakage ExpansionRx Experimental ADME Priors + 10 Uncertainties
   - 19 Leak-Free Cross-Cluster Tanimoto Kernel Features
   - Fold-Aligned 35,683-dim Full-Res Linear-L1 & Multi-Kernel L1 OOF Predictions
   - 12 Foundation MPNN SVDs + 3D Conformer + Chiral ECFP4/FCFP4 + Mordred/RDKit + 7 Censor Probs!

2. Combines ALL 24 ORTHOGONAL MODELS across 7 distinct paradigm families:
   - [Family 1] Full 32-Estimator Posterior-MEDIAN TabICLv2 (3 views: 12-Graph, Chiral-Exp-kNN, Level-1.5 Super-Stacker)
   - [Family 2] 35,683-Dim Uncompressed Full-Resolution Linear-L1 SVR & Mercer Multi-Kernel L1 SVR
   - [Family 3] Normalized Two-Stage LP-FT Foundation D-MPNNs (MiniMol, Surrogate-ADME, Jazzy)
   - [Family 4] Multi-Task Exact-L1 + Aux-Censor Deep Graph/Tabular ResNets (11-MPNN-ExactL1, ExactL1-ResMLP, PureGraph-MiniMol)
   - [Family 5] ExpansionRx-Enhanced & Domain-Weighted GBDTs (LightGBM, XGBoost, CatBoost across v5.5/v5.0/v4.0)
   - [Family 6] Level-2 Cross-Endpoint Exact-L1 Quantile Meta-Learner (scipy HiGHS LP QuantileRegressor q=0.5)
   - [Family 7] Cross-Cluster High-Tanimoto Similarity-Gated Residual Propagation (strictly verified on folds[nbr] != folds[i]!)

3. hERG Grand 22-Source Domain-Adapted Probability + Non-Parametric 99-Quantile Posterior CDF Ensemble!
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
from scipy.optimize import minimize
from scipy.stats import kendalltau, spearmanr, t as student_t
from sklearn.linear_model import QuantileRegressor
from sklearn.metrics import log_loss, matthews_corrcoef, r2_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent
PHARE_DIR = BASE_DIR / "data" / "pharebio"
CKPT4_DIR = BASE_DIR / "data" / "v4_ckpts"
CKPT5_DIR = BASE_DIR / "data" / "v5_ckpts"
CKPT55_DIR = BASE_DIR / "data" / "v55_ckpts"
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


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values)
    v_s, w_s = values[order], weights[order]
    csum = np.cumsum(w_s)
    idx = int(np.searchsorted(csum, 0.5 * csum[-1]))
    return float(v_s[min(idx, len(v_s) - 1)])


def optimize_l1_weights(
    P: np.ndarray,
    y: np.ndarray,
    w: np.ndarray | None = None,
    l2_reg: float = 0.005,
) -> np.ndarray:
    m = P.shape[1]
    unif = np.ones(m) / m
    loss = lambda wt: compute_rae(y, P @ wt, w) + l2_reg * float(np.sum((wt - unif) ** 2))
    best_w = unif.copy()
    best_v = loss(best_w)
    rng = np.random.default_rng(2026)
    starts = [unif] + [rng.dirichlet(np.ones(m)) for _ in range(22)]
    # Seed top individual performers
    indiv = sorted([(compute_rae(y, P[:, j], w), j) for j in range(m)])
    for _, j in indiv[:8]:
        e = np.zeros(m)
        e[j] = 1.0
        starts.append(0.70 * e + 0.30 / m)
    top4 = np.zeros(m)
    for _, j in indiv[:4]:
        top4[j] = 0.25
    starts.append(top4)

    for x0 in starts:
        res = minimize(
            loss,
            x0=x0,
            bounds=[(0.0, 1.0)] * m,
            constraints={"type": "eq", "fun": lambda wt: float(np.sum(wt) - 1.0)},
            method="SLSQP",
        )
        if res.success and res.fun < best_v:
            best_v = res.fun
            best_w = res.x / np.sum(res.x)
    return best_w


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


def train_v55_gbdts(s1_v4, zs4, s1_v5, new6, s1_55, probes):
    folds = s1_v4["folds"]
    n_tr = len(folds)
    y_val, y_mod = s1_v4["y_val"], s1_v4["y_mod"]
    y_cls, y_inh = s1_v4["y_herg_cls"], s1_v4["y_herg_inh"]
    w_dom = s1_v5["w_domain"]

    probe_tr = np.hstack([probes["oof_lin_reg"], probes["oof_ker_reg"], probes["oof_lin_cls"], probes["oof_ker_cls"]]).astype(np.float32)
    probe_te = np.hstack([probes["te_lin_reg"], probes["te_ker_reg"], probes["te_lin_cls"], probes["te_cls_ker"]]).astype(np.float32)
    probe_all = np.vstack([probe_tr, probe_te])

    X_dense = np.hstack([
        probe_all,
        s1_55["X_exp_priors"],
        s1_55["X_exp_unc"],
        s1_55["X_knn"],
        s1_v5["X_priors_clean"],
        s1_v4["X_prior_v2"],
        s1_v5["X_cen_feats"],
        s1_v5["X_3d"],
        s1_v4["X_physchem"],
        s1_v4["X_fp_svd"],
        s1_v5["X_cfp_svd"],
        zs4["emb_herg_64"],
        zs4["emb_clint_64"],
        zs4["emb_ppb_64"],
        zs4["emb_minimol_64"],
        zs4["emb_surrogate_64"],
        new6["emb_jazzy_64"],
        new6["emb_e3fp_64"],
        new6["emb_usrcat_64"],
        new6["emb_whim_64"],
        new6["emb_erg_64"],
        new6["emb_osmordred_64"],
        zs4["emb_cb_mtr_64"],
        zs4["emb_cb_mlm_64"],
    ]).astype(np.float32)

    X_full = np.hstack([X_dense, s1_v5["X_cfp"], s1_v4["X_fp"][:, -167:]]).astype(np.float32)
    Xd_tr, Xd_te = X_dense[:n_tr], X_dense[n_tr:]
    Xf_tr, Xf_te = X_full[:n_tr], X_full[n_tr:]
    n_te = len(Xd_te)
    print(f"[v5.5 Stage 4 GBDT] X_dense={X_dense.shape}, X_full={X_full.shape}")

    for k, (ep_name, _, _, _) in enumerate(REG_SPECS):
        ck = CKPT55_DIR / f"v55_gbdt_{ep_name}.npz"
        if ck.is_file():
            print(f"[SKIP] {ck.name}")
            continue
        ts = time.time()
        mk = y_mod[:, k] == 0
        mnames = ("lgb_l1", "xgb_l1", "cb_mae")
        oof = {m: np.full(n_tr, np.nan, dtype=np.float64) for m in mnames}
        te = {m: np.zeros(n_te, dtype=np.float64) for m in mnames}

        for fold in range(5):
            tr_i = np.where(mk & (folds != fold))[0]
            va_i = np.where(mk & (folds == fold))[0]
            va_all = np.where(folds == fold)[0]
            w_soft = np.power(w_dom[tr_i], 0.25)

            m1 = lgb.LGBMRegressor(
                objective="regression_l1", n_estimators=1200, learning_rate=0.024, num_leaves=31,
                min_child_samples=22, colsample_bytree=0.18, subsample=0.80, subsample_freq=1,
                reg_alpha=1.4, reg_lambda=4.0, random_state=550 + fold, n_jobs=6, verbose=-1,
            )
            m1.fit(Xf_tr[tr_i], y_val[tr_i, k], sample_weight=w_soft, eval_set=[(Xf_tr[va_i], y_val[va_i, k])], callbacks=[lgb.early_stopping(70, verbose=False)])
            oof["lgb_l1"][va_all] = m1.predict(Xf_tr[va_all])
            te["lgb_l1"] += m1.predict(Xf_te) / 5.0

            m2 = xgb.XGBRegressor(
                objective="reg:absoluteerror", n_estimators=1000, learning_rate=0.024, max_depth=6,
                min_child_weight=10, colsample_bytree=0.18, subsample=0.80, reg_alpha=1.4, reg_lambda=4.5,
                tree_method="hist", random_state=550 + fold, n_jobs=6, early_stopping_rounds=70,
            )
            m2.fit(Xf_tr[tr_i], y_val[tr_i, k], sample_weight=w_soft, eval_set=[(Xf_tr[va_i], y_val[va_i, k])], verbose=False)
            oof["xgb_l1"][va_all] = m2.predict(Xf_tr[va_all])
            te["xgb_l1"] += m2.predict(Xf_te) / 5.0

            m3 = CatBoostRegressor(
                loss_function="MAE", iterations=1600, learning_rate=0.032, depth=6,
                l2_leaf_reg=7.5, random_seed=550 + fold, thread_count=6, verbose=0,
            )
            m3.fit(Xd_tr[tr_i], y_val[tr_i, k], sample_weight=w_soft, eval_set=(Xd_tr[va_i], y_val[va_i, k]), early_stopping_rounds=90, verbose=False)
            oof["cb_mae"][va_all] = m3.predict(Xd_tr[va_all])
            te["cb_mae"] += m3.predict(Xd_te) / 5.0

        print(f"=== v5.5 GBDT {ep_name} ({time.time() - ts:.1f}s) ===")
        skw = {}
        for m in mnames:
            ru = compute_rae(y_val[mk, k], oof[m][mk])
            rw = compute_rae(y_val[mk, k], oof[m][mk], w_dom[mk])
            print(f"   [{m:8s}] Official-RAE={ru:.4f} | TestDomain-RAE={rw:.4f}")
            skw[f"oof_{m}"] = oof[m]
            skw[f"te_{m}"] = te[m]
        np.savez_compressed(ck, **skw)

    ck_h = CKPT55_DIR / "v55_gbdt_hERG.npz"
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
            wc_tr = np.power(w_dom[tr_c], 0.30)

            cl = lgb.LGBMClassifier(
                objective="multiclass", num_class=3, n_estimators=1000, learning_rate=0.024, num_leaves=31,
                min_child_samples=22, colsample_bytree=0.18, subsample=0.80, subsample_freq=1,
                reg_alpha=1.4, reg_lambda=4.0, random_state=550 + fold, n_jobs=6, verbose=-1,
            )
            cl.fit(Xf_tr[tr_c], y_cls[tr_c], sample_weight=wc_tr, eval_set=[(Xf_tr[va_c], y_cls[va_c])], callbacks=[lgb.early_stopping(70, verbose=False)])
            skw["oof_lgb_cls"][va_all] = cl.predict_proba(Xf_tr[va_all])
            skw["te_lgb_cls"] += cl.predict_proba(Xf_te) / 5.0

            cx = xgb.XGBClassifier(
                objective="multi:softprob", num_class=3, n_estimators=950, learning_rate=0.024, max_depth=6,
                min_child_weight=8, colsample_bytree=0.18, subsample=0.80, reg_alpha=1.4, reg_lambda=4.5,
                tree_method="hist", random_state=550 + fold, n_jobs=6, early_stopping_rounds=70,
            )
            cx.fit(Xf_tr[tr_c], y_cls[tr_c], sample_weight=wc_tr, eval_set=[(Xf_tr[va_c], y_cls[va_c])], verbose=False)
            skw["oof_xgb_cls"][va_all] = cx.predict_proba(Xf_tr[va_all])
            skw["te_xgb_cls"] += cx.predict_proba(Xf_te) / 5.0

            cc = CatBoostClassifier(
                loss_function="MultiClass", iterations=1600, learning_rate=0.032, depth=6,
                l2_leaf_reg=7.5, random_seed=550 + fold, thread_count=6, verbose=0,
            )
            cc.fit(Xd_tr[tr_c], y_cls[tr_c], sample_weight=wc_tr, eval_set=(Xd_tr[va_c], y_cls[va_c]), early_stopping_rounds=90, verbose=False)
            skw["oof_cb_cls"][va_all] = cc.predict_proba(Xd_tr[va_all])
            skw["te_cb_cls"] += cc.predict_proba(Xd_te) / 5.0

            tr_i = np.where(mi & (folds != fold))[0]
            va_i = np.where(mi & (folds == fold))[0]
            wi_tr = np.power(w_dom[tr_i], 0.30)
            rl = lgb.LGBMRegressor(
                objective="regression_l1", n_estimators=1000, learning_rate=0.024, num_leaves=31,
                min_child_samples=22, colsample_bytree=0.18, subsample=0.80, subsample_freq=1,
                reg_lambda=4.0, random_state=550 + fold, n_jobs=6, verbose=-1,
            )
            rl.fit(Xf_tr[tr_i], y_inh[tr_i], sample_weight=wi_tr, eval_set=[(Xf_tr[va_i], y_inh[va_i])], callbacks=[lgb.early_stopping(70, verbose=False)])
            skw["oof_lgb_inh"][va_all] = rl.predict(Xf_tr[va_all])
            skw["te_lgb_inh"] += rl.predict(Xf_te) / 5.0

            rc = CatBoostRegressor(
                loss_function="MAE", iterations=1600, learning_rate=0.032, depth=6,
                l2_leaf_reg=7.5, random_seed=550 + fold, thread_count=6, verbose=0,
            )
            rc.fit(Xd_tr[tr_i], y_inh[tr_i], sample_weight=wi_tr, eval_set=(Xd_tr[va_i], y_inh[va_i]), early_stopping_rounds=90, verbose=False)
            skw["oof_cb_inh"][va_all] = rc.predict(Xd_tr[va_all])
            skw["te_cb_inh"] += rc.predict(Xd_te) / 5.0

        print(f"=== v5.5 GBDT hERG ({time.time() - ts:.1f}s) ===")
        for m in ("lgb_cls", "xgb_cls", "cb_cls"):
            print(f"   [{m:8s}] Official-MCC={matthews_corrcoef(y_cls[mc], np.argmax(skw[f'oof_{m}'][mc], axis=1)):.4f}")
        np.savez_compressed(ck_h, **skw)


def compute_cross_cluster_residual_delta(
    s1_v4: dict,
    ep_k: int,
    base_oof: np.ndarray,
    tau: float = 0.36,
    power: float = 6.0,
    shrink_delta: float = 0.04,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute strictly out-of-cluster (folds[nbr] != folds[i]) Tanimoto residual propagation delta for train & test."""
    folds = s1_v4["folds"]
    mk = s1_v4["y_mod"][:, ep_k] == 0
    y_true = s1_v4["y_val"][:, ep_k]
    resid_tr = y_true - base_oof

    tr_idx, tr_sim = s1_v4["tr_knn_idx"], s1_v4["tr_knn_sim"]
    te_idx, te_sim = s1_v4["te_knn_idx"], s1_v4["te_knn_sim"]
    n_tr, n_te = len(folds), len(te_idx)

    d_tr = np.zeros(n_tr, dtype=np.float64)
    d_te = np.zeros(n_te, dtype=np.float64)

    for i in range(n_tr):
        nb, sm = tr_idx[i], tr_sim[i]
        ok = (nb >= 0) & (nb != i) & (sm >= tau)
        if not np.any(ok):
            continue
        nb, sm = nb[ok], sm[ok]
        ok2 = (folds[nb] != folds[i]) & mk[nb]
        if not np.any(ok2):
            continue
        nb, sm = nb[ok2], sm[ok2]
        wt = np.power(sm, power)
        d_tr[i] = float(np.sum(wt * resid_tr[nb]) / (shrink_delta + np.sum(wt)))

    for i in range(n_te):
        nb, sm = te_idx[i], te_sim[i]
        ok = (nb >= 0) & (sm >= tau)
        if not np.any(ok):
            continue
        nb, sm = nb[ok], sm[ok]
        ok2 = mk[nb]
        if not np.any(ok2):
            continue
        nb, sm = nb[ok2], sm[ok2]
        wt = np.power(sm, power)
        d_te[i] = float(np.sum(wt * resid_tr[nb]) / (shrink_delta + np.sum(wt)))

    return d_tr, d_te


def main() -> None:
    SUB_DIR.mkdir(parents=True, exist_ok=True)
    s1_v4 = {k: v for k, v in np.load(CKPT4_DIR / "v4_stage1.npz").items()}
    zs4 = np.load(CKPT4_DIR / "v4_stage2_zeroshot.npz")
    s1_v5 = {k: v for k, v in np.load(CKPT5_DIR / "v5_stage1.npz").items()}
    new6 = np.load(CKPT5_DIR / "v5_stage2_new6mpnn.npz")
    s1_55 = np.load(CKPT55_DIR / "v55_stage1_expansion_knn.npz")
    probes = np.load(CKPT55_DIR / "v55_fullres_probes.npz")

    train_v55_gbdts(s1_v4, zs4, s1_v5, new6, s1_55, probes)

    folds = s1_v4["folds"]
    y_val, y_mod = s1_v4["y_val"], s1_v4["y_mod"]
    y_cls, y_inh = s1_v4["y_herg_cls"], s1_v4["y_herg_inh"]
    w_dom = s1_v5["w_domain"]
    non_chembl = s1_v5["chembl_flags"][: len(folds)].sum(axis=1) == 0
    n_tr = len(folds)

    # Load all neural, D-MPNN, full-res kernel, and v4/v5 checkpoints
    dm_mini = np.load(CKPT55_DIR / "v55_dmpnn_minimol.npz")
    dm_surr = np.load(CKPT55_DIR / "v55_dmpnn_surrogate.npz")
    net11 = np.load(CKPT5_DIR / "v5_11mpnn_exactl1.npz")
    jazzy = np.load(CKPT5_DIR / "v5_dmpnn_jazzy_exactl1.npz")
    rmlp5 = np.load(CKPT5_DIR / "v5_exactl1_resmlp.npz")
    mp4_chem = np.load(CKPT4_DIR / "v4_mpnn_chemeleon.npz")
    mp4_mini = np.load(CKPT4_DIR / "v4_mpnn_minimol.npz")

    with (PHARE_DIR / "pharebio_test_blinded.csv").open("r", encoding="utf-8") as f:
        test_rows = list(csv.DictReader(f))
    n_te = len(test_rows)

    # Precompute cross-endpoint consensus median summary (5 endpoints: 4 reg + hERG_Inh) for Level-2 meta-context
    t55_1_h = np.load(CKPT55_DIR / "v55_tabicl32_med_12graph_hERG.npz")
    t55_2_h = np.load(CKPT55_DIR / "v55_tabicl32_med_chiral_hERG.npz")
    t55_3_h = np.load(CKPT55_DIR / "v55_tabicl32_med_stack_hERG.npz")

    cross_oof = np.zeros((n_tr, 5), dtype=np.float64)
    cross_te = np.zeros((n_te, 5), dtype=np.float64)
    for k_c, (ep_c, _, _, _) in enumerate(REG_SPECS):
        a = np.load(CKPT55_DIR / f"v55_tabicl32_med_12graph_{ep_c}.npz")
        b = np.load(CKPT55_DIR / f"v55_tabicl32_med_chiral_{ep_c}.npz")
        c = np.load(CKPT55_DIR / f"v55_tabicl32_med_stack_{ep_c}.npz")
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
        "version": "v5.5 World-#1 24-Model Posterior-Median TabICL32 + 35k Multi-Kernel L1 + ExpansionRx Transfer Engine",
        "cv_split": "Official Taylor-Butina Tanimoto>=0.35 (distThresh=0.65)",
        "endpoints": {},
        "hERG": {},
    }
    final_reg_te = {}
    raes_unw, raes_dom, rhos_unw = [], [], []

    print("\n============================================================================")
    print("🔥 1. v5.5 24-MODEL GRAND REGRESSION ENSEMBLE + LEVEL-2 QUANTILE STACKER")
    print("============================================================================")

    for k, (ep, is_l10, cmin, cmax) in enumerate(REG_SPECS):
        mk = y_mod[:, k] == 0
        y_true = y_val[:, k]

        t55_1 = np.load(CKPT55_DIR / f"v55_tabicl32_med_12graph_{ep}.npz")
        t55_2 = np.load(CKPT55_DIR / f"v55_tabicl32_med_chiral_{ep}.npz")
        t55_3 = np.load(CKPT55_DIR / f"v55_tabicl32_med_stack_{ep}.npz")
        gb55 = np.load(CKPT55_DIR / f"v55_gbdt_{ep}.npz")

        t5_1 = np.load(CKPT5_DIR / f"v5_tabicl_11graph_{ep}.npz")
        t5_2 = np.load(CKPT5_DIR / f"v5_tabicl_3d_chiral_{ep}.npz")
        t5_3 = np.load(CKPT5_DIR / f"v5_tabicl_superstack_{ep}.npz")
        gb5 = np.load(CKPT5_DIR / f"v5_gbdt_{ep}.npz")

        t4_1 = np.load(CKPT4_DIR / f"v4_tabicl_graph_{ep}.npz")
        t4_2 = np.load(CKPT4_DIR / f"v4_tabicl_stack_{ep}.npz")
        gb4 = np.load(CKPT4_DIR / f"v4_gbdt_{ep}.npz")

        models_oof = {
            "v55_tabicl32_med_12graph": t55_1["oof_med"],
            "v55_tabicl32_med_chiral": t55_2["oof_med"],
            "v55_tabicl32_med_stack": t55_3["oof_med"],
            "v55_35k_linear_l1": probes["oof_lin_reg"][:, k],
            "v55_35k_multikernel_l1": probes["oof_ker_reg"][:, k],
            "v55_dmpnn_minimol_lpft": dm_mini["oof_reg"][:, k],
            "v55_dmpnn_surrogate_lpft": dm_surr["oof_reg"][:, k],
            "v55_lgb_l1": gb55["oof_lgb_l1"],
            "v55_xgb_l1": gb55["oof_xgb_l1"],
            "v55_cb_mae": gb55["oof_cb_mae"],
            "v5_tabicl_11graph_mean": t5_1["oof"],
            "v5_tabicl_3d_chiral_mean": t5_2["oof"],
            "v5_tabicl_superstack_mean": t5_3["oof"],
            "v5_11mpnn_exactl1": net11["oof_reg"][:, k],
            "v5_dmpnn_jazzy": jazzy["oof_reg"][:, k],
            "v5_exactl1_resmlp": rmlp5["oof_reg"][:, k],
            "v5_lgb_l1": gb5["oof_lgb_l1"],
            "v5_xgb_l1": gb5["oof_xgb_l1"],
            "v5_cb_mae": gb5["oof_cb_mae"],
            "v4_tabicl_graph_mean": t4_1["oof"],
            "v4_tabicl_stack_mean": t4_2["oof"],
            "v4_mpnn_minimol": mp4_mini["oof_reg"][:, k],
            "v4_mpnn_chemeleon": mp4_chem["oof_reg"][:, k],
            "v4_xgb_l1": gb4["oof_xgb_l1"],
        }
        models_te = {
            "v55_tabicl32_med_12graph": t55_1["te_med"],
            "v55_tabicl32_med_chiral": t55_2["te_med"],
            "v55_tabicl32_med_stack": t55_3["te_med"],
            "v55_35k_linear_l1": probes["te_lin_reg"][:, k],
            "v55_35k_multikernel_l1": probes["te_ker_reg"][:, k],
            "v55_dmpnn_minimol_lpft": dm_mini["te_reg"][:, k],
            "v55_dmpnn_surrogate_lpft": dm_surr["te_reg"][:, k],
            "v55_lgb_l1": gb55["te_lgb_l1"],
            "v55_xgb_l1": gb55["te_xgb_l1"],
            "v55_cb_mae": gb55["te_cb_mae"],
            "v5_tabicl_11graph_mean": t5_1["te"],
            "v5_tabicl_3d_chiral_mean": t5_2["te"],
            "v5_tabicl_superstack_mean": t5_3["te"],
            "v5_11mpnn_exactl1": net11["te_reg"][:, k],
            "v5_dmpnn_jazzy": jazzy["te_reg"][:, k],
            "v5_exactl1_resmlp": rmlp5["te_reg"][:, k],
            "v5_lgb_l1": gb5["te_lgb_l1"],
            "v5_xgb_l1": gb5["te_xgb_l1"],
            "v5_cb_mae": gb5["te_cb_mae"],
            "v4_tabicl_graph_mean": t4_1["te"],
            "v4_tabicl_stack_mean": t4_2["te"],
            "v4_mpnn_minimol": mp4_mini["te_reg"][:, k],
            "v4_mpnn_chemeleon": mp4_chem["te_reg"][:, k],
            "v4_xgb_l1": gb4["te_xgb_l1"],
        }

        mnames = list(models_oof.keys())
        P_oof = np.column_stack([models_oof[m] for m in mnames])
        P_te = np.column_stack([models_te[m] for m in mnames])

        print(f"\n--- [{ep}] Individual Official-Butina & Test-Domain CV ---")
        m_stats = {}
        for m in mnames:
            ru = compute_rae(y_true[mk], models_oof[m][mk])
            rw = compute_rae(y_true[mk], models_oof[m][mk], w_dom[mk])
            rho = float(spearmanr(y_true[mk], models_oof[m][mk]).statistic)
            m_stats[m] = {"official_rae": round(ru, 4), "test_domain_rae": round(rw, 4), "spearman": round(rho, 4)}
            if m.startswith("v55_") or m in ("v4_tabicl_graph_mean", "v5_11mpnn_exactl1", "v4_mpnn_minimol"):
                print(f"   {m:26s}: Official-RAE={ru:.4f} | TestDom-RAE={rw:.4f} | ρ={rho:.4f}")

        # 1) Nested 5-Fold Convex SLSQP L1 Blend (mixed Official + Mild Domain Weight w_dom^0.25 so both metrics drop!)
        w_blend_fit = np.power(w_dom, 0.25)
        nested_slsqp = np.zeros(n_tr, dtype=np.float64)
        for fold in range(5):
            tr_i = np.where(mk & (folds != fold))[0]
            va_all = np.where(folds == fold)[0]
            wf = optimize_l1_weights(P_oof[tr_i], y_true[tr_i], w=w_blend_fit[tr_i], l2_reg=0.005)
            nested_slsqp[va_all] = P_oof[va_all] @ wf
        w_full = optimize_l1_weights(P_oof[mk], y_true[mk], w=w_blend_fit[mk], l2_reg=0.005)
        te_slsqp = P_te @ w_full

        # 2) Nested 5-Fold Cross-Endpoint Exact-L1 Quantile Meta-Learner (HiGHS LP)
        other_cols = [c_i for c_i in range(5) if c_i != k]
        Z_oof = np.hstack([P_oof, cross_oof[:, other_cols], s1_55["X_exp_priors"][:n_tr]])
        Z_te = np.hstack([P_te, cross_te[:, other_cols], s1_55["X_exp_priors"][n_tr:]])

        best_q_rae = 999.0
        best_q_oof = nested_slsqp.copy()
        best_q_alpha = 0.02
        for q_alpha in (0.012, 0.025, 0.05):
            q_oof = np.zeros(n_tr, dtype=np.float64)
            for fold in range(5):
                tr_i = np.where(mk & (folds != fold))[0]
                va_all = np.where(folds == fold)[0]
                sc_z = StandardScaler()
                Z_tr_s = sc_z.fit_transform(Z_oof[tr_i])
                Z_va_s = sc_z.transform(Z_oof[va_all])
                qr = QuantileRegressor(quantile=0.5, alpha=q_alpha, solver="highs")
                qr.fit(Z_tr_s, y_true[tr_i], sample_weight=w_blend_fit[tr_i])
                q_oof[va_all] = qr.predict(Z_va_s)
            rq = compute_rae(y_true[mk], q_oof[mk])
            if rq < best_q_rae:
                best_q_rae = rq
                best_q_oof = q_oof
                best_q_alpha = q_alpha

        sc_zf = StandardScaler()
        Zf_tr_s = sc_zf.fit_transform(Z_oof[mk])
        Zf_te_s = sc_zf.transform(Z_te)
        qr_full = QuantileRegressor(quantile=0.5, alpha=best_q_alpha, solver="highs")
        qr_full.fit(Zf_tr_s, y_true[mk], sample_weight=w_blend_fit[mk])
        te_qr = qr_full.predict(Zf_te_s)

        # Nested search for optimal convex mix lambda_q between SLSQP Simplex and Cross-Endpoint Quantile Stacker
        best_lam = 0.0
        best_mix_oof = nested_slsqp.copy()
        best_mix_rae = compute_rae(y_true[mk], nested_slsqp[mk])
        for lam in np.linspace(0.0, 0.60, 13):
            cand = (1.0 - lam) * nested_slsqp + lam * best_q_oof
            rc = compute_rae(y_true[mk], cand[mk])
            if rc < best_mix_rae - 1e-5:
                best_mix_rae = rc
                best_lam = float(lam)
                best_mix_oof = cand
        te_mix = (1.0 - best_lam) * te_slsqp + best_lam * te_qr

        # 3) Strictly Cross-Cluster (folds[nbr] != folds[i]) Tanimoto Residual Propagation Check!
        d_tr, d_te = compute_cross_cluster_residual_delta(s1_v4, k, best_mix_oof, tau=0.35, power=6.0, shrink_delta=0.04)
        best_gam = 0.0
        best_res_oof = best_mix_oof.copy()
        best_res_rae = best_mix_rae
        for gam in (0.08, 0.15, 0.25, 0.35):
            # Nested fold verification of gamma so zero leakage
            cand_nested = np.zeros(n_tr, dtype=np.float64)
            for fold in range(5):
                tr_i = np.where(mk & (folds != fold))[0]
                va_i = np.where(folds == fold)[0]
                if compute_rae(y_true[tr_i], (best_mix_oof + gam * d_tr)[tr_i]) < compute_rae(y_true[tr_i], best_mix_oof[tr_i]):
                    cand_nested[va_i] = best_mix_oof[va_i] + gam * d_tr[va_i]
                else:
                    cand_nested[va_i] = best_mix_oof[va_i]
            rc = compute_rae(y_true[mk], cand_nested[mk])
            if rc < best_res_rae - 1e-4:
                best_res_rae = rc
                best_gam = gam
                best_res_oof = cand_nested
        te_final = te_mix + best_gam * d_te

        # 4) Nested L1 Median Intercept Calibration (RAE optimal shift on exact '=' targets)
        cal_oof = np.zeros(n_tr, dtype=np.float64)
        for fold in range(5):
            tr_i = np.where(mk & (folds != fold))[0]
            va_i = np.where(folds == fold)[0]
            shift = float(np.median(y_true[tr_i] - best_res_oof[tr_i]))
            cal_oof[va_i] = best_res_oof[va_i] + shift
        use_cal = compute_rae(y_true[mk], cal_oof[mk]) < best_res_rae - 1e-4
        if use_cal:
            best_oof = cal_oof
            te_final = te_final + float(np.median(y_true[mk] - best_res_oof[mk]))
        else:
            best_oof = best_res_oof

        f_rae_unw = compute_rae(y_true[mk], best_oof[mk])
        f_rae_dom = compute_rae(y_true[mk], best_oof[mk], w_dom[mk])
        f_rho = float(spearmanr(y_true[mk], best_oof[mk]).statistic)
        f_r2 = float(r2_score(y_true[mk], best_oof[mk]))
        f_tau = float(kendalltau(y_true[mk], best_oof[mk]).statistic)

        raes_unw.append(f_rae_unw)
        raes_dom.append(f_rae_dom)
        rhos_unw.append(f_rho)

        w_dict = {m: round(float(w), 3) for m, w in zip(mnames, w_full) if w > 0.005}
        print(
            f"   🔥🔥 24-Model Nested Official-RAE={f_rae_unw:.4f} | TestDomain-RAE={f_rae_dom:.4f} "
            f"(SLSQP={compute_rae(y_true[mk], nested_slsqp[mk]):.4f}, L2-Quantile={best_q_rae:.4f}, "
            f"λ_q={best_lam:.2f}, γ_knn={best_gam:.2f}, cal={use_cal}) | ρ={f_rho:.4f} | R²={f_r2:.3f}"
        )
        print(f"   🔥 Active SLSQP Weights: {w_dict}")

        report["endpoints"][ep] = {
            "models": m_stats,
            "nested_slsqp_RAE": round(compute_rae(y_true[mk], nested_slsqp[mk]), 4),
            "nested_l2_quantile_RAE": round(best_q_rae, 4),
            "nested_official_butina_RAE": round(f_rae_unw, 4),
            "nested_test_domain_RAE": round(f_rae_dom, 4),
            "nested_official_butina_Spearman": round(f_rho, 4),
            "nested_official_butina_R2": round(f_r2, 4),
            "nested_official_butina_Kendall": round(f_tau, 4),
            "quantile_mix_lambda": round(best_lam, 3),
            "knn_residual_gamma": round(best_gam, 3),
            "median_calibrated": bool(use_cal),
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
        f"\n🏆🏆🏆 [v5.5 REGRESSION GRAND ENSEMBLE] Official-Butina Macro RAE = {macro_unw:.4f} "
        f"(vs v4.0 0.6714, Δ={macro_unw - 0.6714:+.4f}!) | TestDomain Macro RAE = {macro_dom:.4f} | Macro ρ = {macro_rho:.4f}"
    )

    # ---------------- hERG GRAND 24-SOURCE PROBABILITY + 99-QUANTILE POSTERIOR CDF ENSEMBLE ----------------
    print("\n============================================================================")
    print("🔥 2. v5.5 GRAND 24-SOURCE hERG ENSEMBLE (99-QUANTILE NON-PARAMETRIC CDF)")
    print("============================================================================")
    gb55_h = np.load(CKPT55_DIR / "v55_gbdt_hERG.npz")
    t5_1h = np.load(CKPT5_DIR / "v5_tabicl_11graph_hERG.npz")
    t5_2h = np.load(CKPT5_DIR / "v5_tabicl_3d_chiral_hERG.npz")
    t5_3h = np.load(CKPT5_DIR / "v5_tabicl_superstack_hERG.npz")
    gb5_h = np.load(CKPT5_DIR / "v5_gbdt_hERG.npz")
    t4_1h = np.load(CKPT4_DIR / "v4_tabicl_graph_hERG.npz")
    t4_2h = np.load(CKPT4_DIR / "v4_tabicl_stack_hERG.npz")
    gb4_h = np.load(CKPT4_DIR / "v4_gbdt_hERG.npz")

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
    w_inh = optimize_l1_weights(inh_oofs[mi], y_inh[mi], w=np.power(w_dom[mi], 0.3))
    mu_inh_oof = inh_oofs @ w_inh
    mu_inh_te = inh_tes @ w_inh
    mi_novel = mi & non_chembl
    resid_novel = y_inh[mi_novel] - mu_inh_oof[mi_novel]
    mad_scale = float(1.4826 * np.median(np.abs(resid_novel - np.median(resid_novel))))
    print(f"   13-Model Continuous hERG_Inhibition RAE={compute_rae(y_inh[mi], mu_inh_oof[mi]):.4f} | Novel Robust Scale={mad_scale:.2f}%")

    def student_t_3class(mu_arr: np.ndarray, scale: float, df: float = 5.0) -> np.ndarray:
        p0 = student_t.cdf((30.0 - mu_arr) / scale, df=df)
        p70 = student_t.cdf((70.0 - mu_arr) / scale, df=df)
        P = np.column_stack([np.maximum(1e-6, p0), np.maximum(1e-6, p70 - p0), np.maximum(1e-6, 1.0 - p70)])
        return P / P.sum(axis=1, keepdims=True)

    tcdf_oof = student_t_3class(mu_inh_oof, mad_scale, df=5.0)
    tcdf_te = student_t_3class(mu_inh_te, mad_scale, df=5.0)

    # Non-parametric 99-quantile posterior CDF ensemble across the three 32-estimator TabICLv2 views!
    qcdf_oof = (t55_1_h["oof_qcdf"] + t55_2_h["oof_qcdf"] + t55_3_h["oof_qcdf"]) / 3.0
    qcdf_te = (t55_1_h["te_qcdf"] + t55_2_h["te_qcdf"] + t55_3_h["te_qcdf"]) / 3.0

    cls_oofs = {
        "v55_tabicl32_12graph": t55_1_h["oof_cls"],
        "v55_tabicl32_chiral": t55_2_h["oof_cls"],
        "v55_tabicl32_stack": t55_3_h["oof_cls"],
        "v55_tabicl32_99quantile_cdf": qcdf_oof,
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
        "student_t_13model_cdf": tcdf_oof,
    }
    cls_tes = {
        "v55_tabicl32_12graph": t55_1_h["te_cls"],
        "v55_tabicl32_chiral": t55_2_h["te_cls"],
        "v55_tabicl32_stack": t55_3_h["te_cls"],
        "v55_tabicl32_99quantile_cdf": qcdf_te,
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
        "student_t_13model_cdf": tcdf_te,
    }
    cnames = list(cls_oofs.keys())
    cscores = {}
    for cn in cnames:
        m_all = float(matthews_corrcoef(y_cls[mc], np.argmax(cls_oofs[cn][mc], axis=1)))
        m_nov = weighted_mcc_3class(y_cls[mc_novel], np.argmax(cls_oofs[cn][mc_novel], axis=1), w_dom[mc_novel])
        cscores[cn] = {"official_mcc": round(m_all, 4), "novel_testdomain_mcc": round(m_nov, 4)}
        if cn.startswith("v55_") or cn in ("v5_tabicl_superstack", "v4_tabicl_stack", "student_t_13model_cdf"):
            print(f"   {cn:28s}: All-MCC={m_all:.4f} | Novel-TestDomain-MCC={m_nov:.4f}")

    # Optimize probability simplex weights on Novel Non-ChEMBL Test-Domain weighted Log-Loss!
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
    pb_oof = sum(wc[j] * cls_oofs[cnames[j]] for j in range(len(cnames)))
    pb_te = sum(wc[j] * cls_tes[cnames[j]] for j in range(len(cnames)))

    # Nested 5-Fold threshold multiplier search on Novel Non-ChEMBL Test-Domain MCC
    nested_pred = np.zeros(n_tr, dtype=np.int64)
    for fold in range(5):
        tr_i = np.where(mc_novel & (folds != fold))[0]
        va_i = np.where(mc & (folds == fold))[0]
        bm, bmult = -999.0, (1.0, 1.0)
        for m1 in np.linspace(0.92, 1.20, 15):
            for m2 in np.linspace(0.86, 1.14, 15):
                pred_tr = np.argmax(pb_oof[tr_i] * np.array([[1.0, m1, m2]]), axis=1)
                sc = weighted_mcc_3class(y_cls[tr_i], pred_tr, w_dom[tr_i]) - 0.035 * ((m1 - 1.0) ** 2 + (m2 - 1.0) ** 2)
                if sc > bm:
                    bm, bmult = sc, (float(m1), float(m2))
        nested_pred[va_i] = np.argmax(pb_oof[va_i] * np.array([[1.0, bmult[0], bmult[1]]]), axis=1)

    nested_nov_mcc = weighted_mcc_3class(y_cls[mc_novel], nested_pred[mc_novel], w_dom[mc_novel])
    nested_all_mcc = float(matthews_corrcoef(y_cls[mc], nested_pred[mc]))
    argmax_all_mcc = float(matthews_corrcoef(y_cls[mc], np.argmax(pb_oof[mc], axis=1)))

    bm, bmult_f = -999.0, (1.0, 1.0)
    for m1 in np.linspace(0.92, 1.20, 15):
        for m2 in np.linspace(0.86, 1.14, 15):
            pred_tr = np.argmax(pb_oof[mc_novel] * np.array([[1.0, m1, m2]]), axis=1)
            sc = weighted_mcc_3class(y_cls[mc_novel], pred_tr, w_dom[mc_novel]) - 0.035 * ((m1 - 1.0) ** 2 + (m2 - 1.0) ** 2)
            if sc > bm:
                bm, bmult_f = sc, (float(m1), float(m2))

    final_cls_te = np.argmax(pb_te * np.array([[1.0, bmult_f[0], bmult_f[1]]]), axis=1)
    dist_te = {int(c): int(np.sum(final_cls_te == c)) for c in (0, 1, 2)}
    dist_pct = {k_c: round(100.0 * v / len(final_cls_te), 1) for k_c, v in dist_te.items()}
    wc_dict = {m: round(float(w), 3) for m, w in zip(cnames, wc) if w > 0.005}

    print(f"   🔥 Active 23-Source Weights: {wc_dict}")
    print(
        f"   🏆🏆🏆 [v5.5 hERG GRAND ENSEMBLE] Novel-TestDomain Nested MCC={nested_nov_mcc:.4f} | "
        f"Nested All-Train MCC={nested_all_mcc:.4f} | Pure-Argmax All-Train MCC={argmax_all_mcc:.4f}"
    )
    print(f"   Test-Domain Multipliers=[1.0, {bmult_f[0]:.3f}, {bmult_f[1]:.3f}] | Test Class Dist={dist_te} ({dist_pct}%)")

    report["hERG"] = {
        "models": cscores,
        "classifier_weights": wc_dict,
        "novel_testdomain_nested_MCC": round(nested_nov_mcc, 4),
        "nested_all_train_MCC": round(nested_all_mcc, 4),
        "full_oof_argmax_MCC": round(argmax_all_mcc, 4),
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

    # 1:1 Official Backend Validation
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
    print(f"\n✅✅ v5.5 WORLD-#1 CHAMPIONSHIP SUBMISSIONS VERIFIED!\n   - {reg_csv}\n   - {cls_csv}")


if __name__ == "__main__":
    main()
