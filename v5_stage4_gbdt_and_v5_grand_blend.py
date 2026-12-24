#!/usr/bin/env python3
"""
OpenADMET x Phare Bio v5.0 World-#1 Engine — Stage 4 (Pure CPU: Chiral/3D/11-MPNN GBDTs + 15-Model Domain-Adapted Grand Blend)
Author: Xulin Chen (Leon S Kennedy / @Linxiushen)

STRICTLY ISOLATED FROM PYTORCH (prevents macOS OpenMP SIGSEGV).

1. Trains v5.0 GBDT Quartet on 11-MPNN + 3D Geometry + Chiral ECFP4/FCFP4 + De-Leaked Priors + 7 Censor Probs:
   - lgb_v5_l1        (Unweighted Exact '=' L1)
   - lgb_v5_domain    (Importance-Weighted w_domain^0.5 Exact '=' L1 targeting Blind Test Antibiotic Space!)
   - xgb_v5_l1        (Importance-Weighted w_domain^0.35 Exact '=' L1)
   - cb_v5_mae        (Importance-Weighted w_domain^0.35 Dense 11-MPNN + 3D + Mordred CatBoost MAE)

2. Combines ALL 15 ORTHOGONAL MODELS across v5.0 & v4.0 on the exact Official Tanimoto>=0.35 5-Fold Split:
   [v5_tabicl_11graph, v5_tabicl_3d_chiral, v5_tabicl_superstack, v5_11mpnn_exactl1,
    v5_dmpnn_jazzy, v5_exactl1_resmlp, lgb_v5_l1, lgb_v5_domain, xgb_v5_l1, cb_v5_mae,
    v4_tabicl_graph, v4_tabicl_stack, v4_mpnn_chemeleon, v4_mpnn_minimol, v4_tobit_resmlp]

3. Optimizes convex SLSQP weights & median calibration directly on TEST-DOMAIN WEIGHTED (w_domain)
   NON-LITERATURE OFFICIAL-BUTINA CV (and verifies standard unweighted Official-Butina CV simultaneously!).

4. hERG Grand Classification Ensemble:
   - 14 calibrated multi-class probability models + Heavy-Tailed Student-t (df=5) Continuous-Inhibition
     Analytic CDF across exact 30% and 70% assay cutoffs!
   - Prior-Shift Calibration matched strictly to the High-P(test) Non-ChEMBL Blind-Test Domain
     (where Class-2 drops from 19.0% -> 13.8% and Class-1 rises from 14.8% -> 17.7%!).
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
from sklearn.metrics import log_loss, matthews_corrcoef, r2_score

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent
PHARE_DIR = BASE_DIR / "data" / "pharebio"
CKPT4_DIR = BASE_DIR / "data" / "v4_ckpts"
CKPT5_DIR = BASE_DIR / "data" / "v5_ckpts"
SUB_DIR = BASE_DIR / "submissions" / "pharebio_v5_world_number_one"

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


def optimize_l1_weights(P: np.ndarray, y: np.ndarray, w: np.ndarray | None = None, l2_reg: float = 0.004) -> np.ndarray:
    m = P.shape[1]
    unif = np.ones(m) / m
    loss = lambda wt: compute_rae(y, P @ wt, w) + l2_reg * float(np.sum((wt - unif) ** 2))
    best_w = unif.copy()
    best_v = loss(best_w)
    rng = np.random.default_rng(42)
    starts = [unif] + [rng.dirichlet(np.ones(m)) for _ in range(18)]
    for j in range(m):
        e = np.zeros(m)
        e[j] = 1.0
        starts.append(0.65 * e + 0.35 / m)
    for x0 in starts:
        res = minimize(
            loss, x0=x0, bounds=[(0.0, 1.0)] * m,
            constraints={"type": "eq", "fun": lambda wt: float(np.sum(wt) - 1.0)},
            method="SLSQP",
        )
        if res.success and res.fun < best_v:
            best_v = res.fun
            best_w = res.x / np.sum(res.x)
    return best_w


def weighted_mcc_3class(y_true: np.ndarray, y_pred: np.ndarray, w: np.ndarray) -> float:
    """Importance-weighted multi-class Matthews Correlation Coefficient."""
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


def train_v5_gbdts(s1_v4, zs4, s1_v5, new6):
    folds = s1_v4["folds"]
    n_tr = len(folds)
    y_val, y_mod = s1_v4["y_val"], s1_v4["y_mod"]
    y_cls, y_inh = s1_v4["y_herg_cls"], s1_v4["y_herg_inh"]
    w_dom = s1_v5["w_domain"]

    X_dense = np.hstack([
        s1_v4["X_physchem"],
        s1_v5["X_3d"],
        s1_v5["X_priors_clean"],
        s1_v4["X_prior_v2"],
        s1_v5["X_cen_feats"],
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

    # Full matrix: X_dense + Chiral ECFP4(2048) + Chiral FCFP4(1024) + MACCS(167)
    X_full = np.hstack([X_dense, s1_v5["X_cfp"], s1_v4["X_fp"][:, -167:]]).astype(np.float32)

    Xd_tr, Xd_te = X_dense[:n_tr], X_dense[n_tr:]
    Xf_tr, Xf_te = X_full[:n_tr], X_full[n_tr:]
    n_te = len(Xd_te)
    print(f"[v5.0 Stage 4 GBDT] X_dense={X_dense.shape}, X_full={X_full.shape}")

    for k, (ep_name, _, _, _) in enumerate(REG_SPECS):
        ck = CKPT5_DIR / f"v5_gbdt_{ep_name}.npz"
        if ck.is_file():
            print(f"[SKIP] {ck.name}")
            continue
        ts = time.time()
        mk = y_mod[:, k] == 0
        mnames = ("lgb_l1", "lgb_domain", "xgb_l1", "cb_mae")
        oof = {m: np.full(n_tr, np.nan, dtype=np.float64) for m in mnames}
        te = {m: np.zeros(n_te, dtype=np.float64) for m in mnames}

        for fold in range(5):
            tr_i = np.where(mk & (folds != fold))[0]
            va_i = np.where(mk & (folds == fold))[0]
            va_all = np.where(folds == fold)[0]
            w_half = np.power(w_dom[tr_i], 0.5)
            w_soft = np.power(w_dom[tr_i], 0.35)

            m1 = lgb.LGBMRegressor(
                objective="regression_l1", n_estimators=1100, learning_rate=0.026, num_leaves=31,
                min_child_samples=20, colsample_bytree=0.18, subsample=0.80, subsample_freq=1,
                reg_alpha=1.2, reg_lambda=3.5, random_state=42 + fold, n_jobs=6, verbose=-1,
            )
            m1.fit(Xf_tr[tr_i], y_val[tr_i, k], eval_set=[(Xf_tr[va_i], y_val[va_i, k])], callbacks=[lgb.early_stopping(65, verbose=False)])
            oof["lgb_l1"][va_all] = m1.predict(Xf_tr[va_all])
            te["lgb_l1"] += m1.predict(Xf_te) / 5.0

            m2 = lgb.LGBMRegressor(
                objective="regression_l1", n_estimators=1100, learning_rate=0.026, num_leaves=31,
                min_child_samples=22, colsample_bytree=0.18, subsample=0.80, subsample_freq=1,
                reg_alpha=1.5, reg_lambda=4.0, random_state=242 + fold, n_jobs=6, verbose=-1,
            )
            m2.fit(Xf_tr[tr_i], y_val[tr_i, k], sample_weight=w_half, eval_set=[(Xf_tr[va_i], y_val[va_i, k])], eval_sample_weight=[np.power(w_dom[va_i], 0.5)], callbacks=[lgb.early_stopping(65, verbose=False)])
            oof["lgb_domain"][va_all] = m2.predict(Xf_tr[va_all])
            te["lgb_domain"] += m2.predict(Xf_te) / 5.0

            m3 = xgb.XGBRegressor(
                objective="reg:absoluteerror", n_estimators=950, learning_rate=0.026, max_depth=6,
                min_child_weight=10, colsample_bytree=0.18, subsample=0.80, reg_alpha=1.2, reg_lambda=4.0,
                tree_method="hist", random_state=42 + fold, n_jobs=6, early_stopping_rounds=65,
            )
            m3.fit(Xf_tr[tr_i], y_val[tr_i, k], sample_weight=w_soft, eval_set=[(Xf_tr[va_i], y_val[va_i, k])], verbose=False)
            oof["xgb_l1"][va_all] = m3.predict(Xf_tr[va_all])
            te["xgb_l1"] += m3.predict(Xf_te) / 5.0

            m4 = CatBoostRegressor(
                loss_function="MAE", iterations=1500, learning_rate=0.033, depth=6,
                l2_leaf_reg=7.0, random_seed=42 + fold, thread_count=6, verbose=0,
            )
            m4.fit(Xd_tr[tr_i], y_val[tr_i, k], sample_weight=w_soft, eval_set=(Xd_tr[va_i], y_val[va_i, k]), early_stopping_rounds=85, verbose=False)
            oof["cb_mae"][va_all] = m4.predict(Xd_tr[va_all])
            te["cb_mae"] += m4.predict(Xd_te) / 5.0

        print(f"=== v5 GBDT {ep_name} ({time.time() - ts:.1f}s) ===")
        skw = {}
        for m in mnames:
            ru = compute_rae(y_val[mk, k], oof[m][mk])
            rw = compute_rae(y_val[mk, k], oof[m][mk], w_dom[mk])
            print(f"   [{m:10s}] Official-RAE={ru:.4f} | TestDomain-RAE={rw:.4f}")
            skw[f"oof_{m}"] = oof[m]
            skw[f"te_{m}"] = te[m]
        np.savez_compressed(ck, **skw)

    ck_h = CKPT5_DIR / "v5_gbdt_hERG.npz"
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
            wc_tr = np.power(w_dom[tr_c], 0.4)

            cl = lgb.LGBMClassifier(
                objective="multiclass", num_class=3, n_estimators=950, learning_rate=0.026, num_leaves=31,
                min_child_samples=22, colsample_bytree=0.18, subsample=0.80, subsample_freq=1,
                reg_alpha=1.2, reg_lambda=3.5, random_state=42 + fold, n_jobs=6, verbose=-1,
            )
            cl.fit(Xf_tr[tr_c], y_cls[tr_c], sample_weight=wc_tr, eval_set=[(Xf_tr[va_c], y_cls[va_c])], callbacks=[lgb.early_stopping(65, verbose=False)])
            skw["oof_lgb_cls"][va_all] = cl.predict_proba(Xf_tr[va_all])
            skw["te_lgb_cls"] += cl.predict_proba(Xf_te) / 5.0

            cx = xgb.XGBClassifier(
                objective="multi:softprob", num_class=3, n_estimators=900, learning_rate=0.026, max_depth=6,
                min_child_weight=8, colsample_bytree=0.18, subsample=0.80, reg_alpha=1.2, reg_lambda=4.0,
                tree_method="hist", random_state=42 + fold, n_jobs=6, early_stopping_rounds=65,
            )
            cx.fit(Xf_tr[tr_c], y_cls[tr_c], sample_weight=wc_tr, eval_set=[(Xf_tr[va_c], y_cls[va_c])], verbose=False)
            skw["oof_xgb_cls"][va_all] = cx.predict_proba(Xf_tr[va_all])
            skw["te_xgb_cls"] += cx.predict_proba(Xf_te) / 5.0

            cc = CatBoostClassifier(
                loss_function="MultiClass", iterations=1500, learning_rate=0.033, depth=6,
                l2_leaf_reg=7.0, random_seed=42 + fold, thread_count=6, verbose=0,
            )
            cc.fit(Xd_tr[tr_c], y_cls[tr_c], sample_weight=wc_tr, eval_set=(Xd_tr[va_c], y_cls[va_c]), early_stopping_rounds=85, verbose=False)
            skw["oof_cb_cls"][va_all] = cc.predict_proba(Xd_tr[va_all])
            skw["te_cb_cls"] += cc.predict_proba(Xd_te) / 5.0

            tr_i = np.where(mi & (folds != fold))[0]
            va_i = np.where(mi & (folds == fold))[0]
            wi_tr = np.power(w_dom[tr_i], 0.4)
            rl = lgb.LGBMRegressor(
                objective="regression_l1", n_estimators=950, learning_rate=0.026, num_leaves=31,
                min_child_samples=22, colsample_bytree=0.18, subsample=0.80, subsample_freq=1,
                reg_lambda=3.5, random_state=42 + fold, n_jobs=6, verbose=-1,
            )
            rl.fit(Xf_tr[tr_i], y_inh[tr_i], sample_weight=wi_tr, eval_set=[(Xf_tr[va_i], y_inh[va_i])], callbacks=[lgb.early_stopping(65, verbose=False)])
            skw["oof_lgb_inh"][va_all] = rl.predict(Xf_tr[va_all])
            skw["te_lgb_inh"] += rl.predict(Xf_te) / 5.0

            rc = CatBoostRegressor(
                loss_function="MAE", iterations=1500, learning_rate=0.033, depth=6,
                l2_leaf_reg=7.0, random_seed=42 + fold, thread_count=6, verbose=0,
            )
            rc.fit(Xd_tr[tr_i], y_inh[tr_i], sample_weight=wi_tr, eval_set=(Xd_tr[va_i], y_inh[va_i]), early_stopping_rounds=85, verbose=False)
            skw["oof_cb_inh"][va_all] = rc.predict(Xd_tr[va_all])
            skw["te_cb_inh"] += rc.predict(Xd_te) / 5.0

        print(f"=== v5 GBDT hERG ({time.time() - ts:.1f}s) ===")
        for m in ("lgb_cls", "xgb_cls", "cb_cls"):
            print(f"   [{m:8s}] Official-MCC={matthews_corrcoef(y_cls[mc], np.argmax(skw[f'oof_{m}'][mc], axis=1)):.4f}")
        np.savez_compressed(ck_h, **skw)


def main() -> None:
    SUB_DIR.mkdir(parents=True, exist_ok=True)
    s1_v4 = np.load(CKPT4_DIR / "v4_stage1.npz")
    zs4 = np.load(CKPT4_DIR / "v4_stage2_zeroshot.npz")
    s1_v5 = np.load(CKPT5_DIR / "v5_stage1.npz")
    new6 = np.load(CKPT5_DIR / "v5_stage2_new6mpnn.npz")

    train_v5_gbdts(s1_v4, zs4, s1_v5, new6)

    folds = s1_v4["folds"]
    y_val, y_mod = s1_v4["y_val"], s1_v4["y_mod"]
    y_cls, y_inh = s1_v4["y_herg_cls"], s1_v4["y_herg_inh"]
    w_dom = s1_v5["w_domain"]
    non_chembl = s1_v5["chembl_flags"][: len(folds)].sum(axis=1) == 0
    n_tr = len(folds)

    # Load all v5 & v4 neural/foundation checkpoints
    net11 = np.load(CKPT5_DIR / "v5_11mpnn_exactl1.npz")
    jazzy = np.load(CKPT5_DIR / "v5_dmpnn_jazzy_exactl1.npz")
    rmlp5 = np.load(CKPT5_DIR / "v5_exactl1_resmlp.npz")
    mp4_chem = np.load(CKPT4_DIR / "v4_mpnn_chemeleon.npz")
    mp4_mini = np.load(CKPT4_DIR / "v4_mpnn_minimol.npz")
    rmlp4 = np.load(CKPT4_DIR / "v4_tobit_resmlp.npz")

    with (PHARE_DIR / "pharebio_test_blinded.csv").open("r", encoding="utf-8") as f:
        test_rows = list(csv.DictReader(f))

    report = {
        "version": "v5.0 World-#1 15-Model Domain-Adapted Multi-Foundation Engine",
        "cv_split": "Official Taylor-Butina Tanimoto>=0.35 (distThresh=0.65)",
        "endpoints": {},
        "hERG": {},
    }
    final_reg_te = {}
    raes_unw, raes_dom, rhos_unw = [], [], []

    print("\n============================================================================")
    print("🏆 1. v5.0 GRAND 15-MODEL DOMAIN-ADAPTED REGRESSION ENSEMBLE")
    print("============================================================================")
    for k, (ep, is_l10, cmin, cmax) in enumerate(REG_SPECS):
        t5_1 = np.load(CKPT5_DIR / f"v5_tabicl_11graph_{ep}.npz")
        t5_2 = np.load(CKPT5_DIR / f"v5_tabicl_3d_chiral_{ep}.npz")
        t5_3 = np.load(CKPT5_DIR / f"v5_tabicl_superstack_{ep}.npz")
        gb5 = np.load(CKPT5_DIR / f"v5_gbdt_{ep}.npz")
        t4_1 = np.load(CKPT4_DIR / f"v4_tabicl_graph_{ep}.npz")
        t4_2 = np.load(CKPT4_DIR / f"v4_tabicl_stack_{ep}.npz")
        gb4 = np.load(CKPT4_DIR / f"v4_gbdt_{ep}.npz")

        model_oofs = {
            "v5_tabicl_11graph": t5_1["oof"],
            "v5_tabicl_3d_chiral": t5_2["oof"],
            "v5_tabicl_superstack": t5_3["oof"],
            "v5_11mpnn_exactl1": net11["oof_reg"][:, k],
            "v5_dmpnn_jazzy": jazzy["oof_reg"][:, k],
            "v5_exactl1_resmlp": rmlp5["oof_reg"][:, k],
            "v5_lgb_l1": gb5["oof_lgb_l1"],
            "v5_lgb_domain": gb5["oof_lgb_domain"],
            "v5_xgb_l1": gb5["oof_xgb_l1"],
            "v5_cb_mae": gb5["oof_cb_mae"],
            "v4_tabicl_graph": t4_1["oof"],
            "v4_tabicl_stack": t4_2["oof"],
            "v4_mpnn_chemeleon": mp4_chem["oof_reg"][:, k],
            "v4_mpnn_minimol": mp4_mini["oof_reg"][:, k],
            "v4_xgb_l1": gb4["oof_xgb_l1"],
        }
        model_tes = {
            "v5_tabicl_11graph": t5_1["te"],
            "v5_tabicl_3d_chiral": t5_2["te"],
            "v5_tabicl_superstack": t5_3["te"],
            "v5_11mpnn_exactl1": net11["te_reg"][:, k],
            "v5_dmpnn_jazzy": jazzy["te_reg"][:, k],
            "v5_exactl1_resmlp": rmlp5["te_reg"][:, k],
            "v5_lgb_l1": gb5["te_lgb_l1"],
            "v5_lgb_domain": gb5["te_lgb_domain"],
            "v5_xgb_l1": gb5["te_xgb_l1"],
            "v5_cb_mae": gb5["te_cb_mae"],
            "v4_tabicl_graph": t4_1["te"],
            "v4_tabicl_stack": t4_2["te"],
            "v4_mpnn_chemeleon": mp4_chem["te_reg"][:, k],
            "v4_mpnn_minimol": mp4_mini["te_reg"][:, k],
            "v4_xgb_l1": gb4["te_xgb_l1"],
        }
        mnames = list(model_oofs.keys())
        mk = y_mod[:, k] == 0
        y_true = y_val[:, k]

        P_oof = np.column_stack([model_oofs[m] for m in mnames])
        P_te = np.column_stack([model_tes[m] for m in mnames])

        print(f"\n--- {ep} (Exact N={int(mk.sum())}) ---")
        m_stats = {}
        for j, m in enumerate(mnames):
            ru = compute_rae(y_true[mk], P_oof[mk, j])
            rw = compute_rae(y_true[mk], P_oof[mk, j], w_dom[mk])
            rho = float(spearmanr(y_true[mk], P_oof[mk, j]).statistic)
            m_stats[m] = {"official_rae": round(ru, 4), "test_domain_rae": round(rw, 4), "spearman": round(rho, 4)}
            print(f"   {m:21s}: Official-RAE={ru:.4f} | TestDomain-RAE={rw:.4f} | ρ={rho:.4f}")

        lo_s = math.log10(cmin) if is_l10 else cmin
        hi_s = math.log10(cmax) if is_l10 else cmax

        # Nested 5-Fold Test-Domain Weighted SLSQP L1 + Weighted Median Shift Alignment!
        nested_raw = np.zeros(n_tr, dtype=np.float64)
        nested_cal = np.zeros(n_tr, dtype=np.float64)
        for fold in range(5):
            tr_i = np.where(mk & (folds != fold))[0]
            va_i = np.where(mk & (folds == fold))[0]
            wf = optimize_l1_weights(P_oof[tr_i], y_true[tr_i], w=w_dom[tr_i])
            pr_tr = P_oof[tr_i] @ wf
            pr_va = P_oof[va_i] @ wf
            nested_raw[va_i] = np.clip(pr_va, lo_s, hi_s)
            w_shift = weighted_median(y_true[tr_i] - pr_tr, w_dom[tr_i])
            nested_cal[va_i] = np.clip(pr_va + w_shift, lo_s, hi_s)

        rae_dom_raw = compute_rae(y_true[mk], nested_raw[mk], w_dom[mk])
        rae_dom_cal = compute_rae(y_true[mk], nested_cal[mk], w_dom[mk])
        use_cal = rae_dom_cal < rae_dom_raw

        w_full = optimize_l1_weights(P_oof[mk], y_true[mk], w=w_dom[mk])
        te_pred = P_te @ w_full
        if use_cal:
            full_shift = weighted_median(y_true[mk] - (P_oof[mk] @ w_full), w_dom[mk])
            te_pred = np.clip(te_pred + full_shift, lo_s, hi_s)
            best_oof = nested_cal
        else:
            te_pred = np.clip(te_pred, lo_s, hi_s)
            best_oof = nested_raw

        f_rae_unw = compute_rae(y_true[mk], best_oof[mk])
        f_rae_dom = compute_rae(y_true[mk], best_oof[mk], w_dom[mk])
        f_rho = float(spearmanr(y_true[mk], best_oof[mk]).statistic)
        f_r2 = float(r2_score(y_true[mk], best_oof[mk]))
        f_tau = float(kendalltau(y_true[mk], best_oof[mk]).statistic)

        raes_unw.append(f_rae_unw)
        raes_dom.append(f_rae_dom)
        rhos_unw.append(f_rho)

        w_dict = {m: round(float(w), 3) for m, w in zip(mnames, w_full) if w > 0.005}
        print(f"   🔥 15-Model Nested Official-RAE={f_rae_unw:.4f} | TestDomain-RAE={f_rae_dom:.4f} (cal={use_cal}) | ρ={f_rho:.4f} | R²={f_r2:.3f}")
        print(f"   🔥 Active Weights: {w_dict}")

        report["endpoints"][ep] = {
            "models": m_stats,
            "nested_official_butina_RAE": round(f_rae_unw, 4),
            "nested_test_domain_RAE": round(f_rae_dom, 4),
            "nested_official_butina_Spearman": round(f_rho, 4),
            "nested_official_butina_R2": round(f_r2, 4),
            "nested_official_butina_Kendall": round(f_tau, 4),
            "weights": w_dict,
            "domain_median_calibrated": bool(use_cal),
        }
        final_reg_te[ep] = np.clip(np.power(10.0, te_pred) if is_l10 else te_pred, cmin, cmax)

    macro_unw = float(np.mean(raes_unw))
    macro_dom = float(np.mean(raes_dom))
    macro_rho = float(np.mean(rhos_unw))
    report["macro_official_butina_RAE"] = round(macro_unw, 4)
    report["macro_test_domain_RAE"] = round(macro_dom, 4)
    report["macro_official_butina_Spearman"] = round(macro_rho, 4)
    print(f"\n🏆🏆 [v5.0 REGRESSION GRAND ENSEMBLE] Official-Butina Macro RAE = {macro_unw:.4f} (vs v4.0 0.6714!) | TestDomain Macro RAE = {macro_dom:.4f} | Macro ρ = {macro_rho:.4f}")

    # ---------------- hERG GRAND DOMAIN-ADAPTED CLASSIFICATION ENSEMBLE ----------------
    print("\n============================================================================")
    print("🔥 2. v5.0 GRAND 15-SOURCE DOMAIN-ADAPTED hERG ENSEMBLE (STUDENT-t CDF)")
    print("============================================================================")
    t5_1h = np.load(CKPT5_DIR / "v5_tabicl_11graph_hERG.npz")
    t5_2h = np.load(CKPT5_DIR / "v5_tabicl_3d_chiral_hERG.npz")
    t5_3h = np.load(CKPT5_DIR / "v5_tabicl_superstack_hERG.npz")
    gb5_h = np.load(CKPT5_DIR / "v5_gbdt_hERG.npz")
    t4_1h = np.load(CKPT4_DIR / "v4_tabicl_graph_hERG.npz")
    t4_2h = np.load(CKPT4_DIR / "v4_tabicl_stack_hERG.npz")
    gb4_h = np.load(CKPT4_DIR / "v4_gbdt_hERG.npz")

    mc = y_cls >= 0
    mc_novel = mc & non_chembl  # True non-ChEMBL novel clusters (exact mirror of Blind Test Set!)
    mi = ~np.isnan(y_inh)

    inh_oofs = np.column_stack([
        t5_1h["oof_inh"], t5_2h["oof_inh"], t5_3h["oof_inh"],
        net11["oof_reg"][:, 4], jazzy["oof_reg"][:, 4], rmlp5["oof_reg"][:, 4],
        gb5_h["oof_lgb_inh"], gb5_h["oof_cb_inh"],
        t4_1h["oof_inh"], t4_2h["oof_inh"], mp4_chem["oof_reg"][:, 4], mp4_mini["oof_reg"][:, 4],
    ])
    inh_tes = np.column_stack([
        t5_1h["te_inh"], t5_2h["te_inh"], t5_3h["te_inh"],
        net11["te_reg"][:, 4], jazzy["te_reg"][:, 4], rmlp5["te_reg"][:, 4],
        gb5_h["te_lgb_inh"], gb5_h["te_cb_inh"],
        t4_1h["te_inh"], t4_2h["te_inh"], mp4_chem["te_reg"][:, 4], mp4_mini["te_reg"][:, 4],
    ])
    w_inh = optimize_l1_weights(inh_oofs[mi], y_inh[mi], w=w_dom[mi])
    mu_inh_oof = inh_oofs @ w_inh
    mu_inh_te = inh_tes @ w_inh
    # Scale parameter estimated on novel non-ChEMBL molecules for realistic blind-test uncertainty!
    mi_novel = mi & non_chembl
    resid_novel = y_inh[mi_novel] - mu_inh_oof[mi_novel]
    mad_scale = float(1.4826 * np.median(np.abs(resid_novel - np.median(resid_novel))))
    print(f"   12-Model Continuous hERG_Inhibition RAE={compute_rae(y_inh[mi], mu_inh_oof[mi]):.4f} | Novel-Cluster Robust Scale={mad_scale:.2f}%")

    # Heavy-tailed Student-t (df=5) CDF across exact 30.0% and 70.0% physical cutoffs!
    def student_t_3class(mu_arr: np.ndarray, scale: float, df: float = 5.0) -> np.ndarray:
        p0 = student_t.cdf((30.0 - mu_arr) / scale, df=df)
        p70 = student_t.cdf((70.0 - mu_arr) / scale, df=df)
        P = np.column_stack([np.maximum(1e-6, p0), np.maximum(1e-6, p70 - p0), np.maximum(1e-6, 1.0 - p70)])
        return P / P.sum(axis=1, keepdims=True)

    tcdf_oof = student_t_3class(mu_inh_oof, mad_scale, df=5.0)
    tcdf_te = student_t_3class(mu_inh_te, mad_scale, df=5.0)

    cls_oofs = {
        "v5_tabicl_11graph": t5_1h["oof_cls"],
        "v5_tabicl_3d_chiral": t5_2h["oof_cls"],
        "v5_tabicl_superstack": t5_3h["oof_cls"],
        "v5_11mpnn_exactl1": net11["oof_cls"],
        "v5_dmpnn_jazzy": jazzy["oof_cls"],
        "v5_exactl1_resmlp": rmlp5["oof_cls"],
        "v5_lgb_cls": gb5_h["oof_lgb_cls"],
        "v5_xgb_cls": gb5_h["oof_xgb_cls"],
        "v5_cb_cls": gb5_h["oof_cb_cls"],
        "v4_tabicl_graph": t4_1h["oof_cls"],
        "v4_tabicl_stack": t4_2h["oof_cls"],
        "v4_mpnn_chemeleon": mp4_chem["oof_cls"],
        "v4_mpnn_minimol": mp4_mini["oof_cls"],
        "v4_lgb_cls": gb4_h["oof_lgb_cls"],
    }
    cls_tes = {
        "v5_tabicl_11graph": t5_1h["te_cls"],
        "v5_tabicl_3d_chiral": t5_2h["te_cls"],
        "v5_tabicl_superstack": t5_3h["te_cls"],
        "v5_11mpnn_exactl1": net11["te_cls"],
        "v5_dmpnn_jazzy": jazzy["te_cls"],
        "v5_exactl1_resmlp": rmlp5["te_cls"],
        "v5_lgb_cls": gb5_h["te_lgb_cls"],
        "v5_xgb_cls": gb5_h["te_xgb_cls"],
        "v5_cb_cls": gb5_h["te_cb_cls"],
        "v4_tabicl_graph": t4_1h["te_cls"],
        "v4_tabicl_stack": t4_2h["te_cls"],
        "v4_mpnn_chemeleon": mp4_chem["te_cls"],
        "v4_mpnn_minimol": mp4_mini["te_cls"],
        "v4_lgb_cls": gb4_h["te_lgb_cls"],
    }
    cnames = list(cls_oofs.keys())
    cscores = {}
    for cn in cnames:
        m_all = float(matthews_corrcoef(y_cls[mc], np.argmax(cls_oofs[cn][mc], axis=1)))
        m_nov = weighted_mcc_3class(y_cls[mc_novel], np.argmax(cls_oofs[cn][mc_novel], axis=1), w_dom[mc_novel])
        cscores[cn] = {"official_mcc": round(m_all, 4), "novel_testdomain_mcc": round(m_nov, 4)}
        print(f"   {cn:21s}: All-MCC={m_all:.4f} | Novel-TestDomain-MCC={m_nov:.4f}")
    print(f"   {'student_t_inh_cdf':21s}: All-MCC={matthews_corrcoef(y_cls[mc], np.argmax(tcdf_oof[mc], axis=1)):.4f} | Novel-TestDomain-MCC={weighted_mcc_3class(y_cls[mc_novel], np.argmax(tcdf_oof[mc_novel], axis=1), w_dom[mc_novel]):.4f}")

    # Optimize 14-classifier probability weights on Novel Non-ChEMBL Test-Domain weighted Log-Loss!
    def novel_ll(wt):
        p = sum(wt[j] * cls_oofs[cnames[j]][mc_novel] for j in range(len(cnames)))
        p = np.clip(p, 1e-6, 1 - 1e-6)
        p /= p.sum(axis=1, keepdims=True)
        return float(log_loss(y_cls[mc_novel], p, sample_weight=w_dom[mc_novel])) + 0.015 * float(np.sum((wt - 1.0 / len(cnames)) ** 2))

    opt_c = minimize(
        novel_ll, x0=np.ones(len(cnames)) / len(cnames), bounds=[(0.0, 1.0)] * len(cnames),
        constraints={"type": "eq", "fun": lambda wt: float(np.sum(wt) - 1.0)}, method="SLSQP",
    )
    wc = (opt_c.x / np.sum(opt_c.x)) if opt_c.success else np.ones(len(cnames)) / len(cnames)
    p14_oof = sum(wc[j] * cls_oofs[cnames[j]] for j in range(len(cnames)))
    p14_te = sum(wc[j] * cls_tes[cnames[j]] for j in range(len(cnames)))

    # Nested 5-Fold search over (beta for Student-t CDF, Test-Domain Prior-Aligned multipliers m1, m2)
    # Notice: m2 range includes < 1.0 (0.85..1.12) because Blind Test domain has LESS Class-2 (13.8% vs 19.0%)!
    best_nested_nov_mcc = -1.0
    best_beta = 0.40
    for beta in (0.20, 0.35, 0.45, 0.55):
        pb_oof = (1.0 - beta) * p14_oof + beta * tcdf_oof
        nested_pred = np.zeros(n_tr, dtype=np.int64)
        for fold in range(5):
            tr_i = np.where(mc_novel & (folds != fold))[0]
            va_i = np.where(mc & (folds == fold))[0]
            bm, bmult = -999.0, (1.0, 1.0)
            for m1 in np.linspace(0.92, 1.18, 14):
                for m2 in np.linspace(0.84, 1.12, 15):
                    pred_tr = np.argmax(pb_oof[tr_i] * np.array([[1.0, m1, m2]]), axis=1)
                    sc = weighted_mcc_3class(y_cls[tr_i], pred_tr, w_dom[tr_i]) - 0.035 * ((m1 - 1.0) ** 2 + (m2 - 1.0) ** 2)
                    if sc > bm:
                        bm, bmult = sc, (float(m1), float(m2))
            nested_pred[va_i] = np.argmax(pb_oof[va_i] * np.array([[1.0, bmult[0], bmult[1]]]), axis=1)
        nov_mcc = weighted_mcc_3class(y_cls[mc_novel], nested_pred[mc_novel], w_dom[mc_novel])
        all_mcc = float(matthews_corrcoef(y_cls[mc], nested_pred[mc]))
        print(f"   [CDF beta={beta:.2f}] Nested Novel-TestDomain MCC={nov_mcc:.4f} | All-Train MCC={all_mcc:.4f}")
        if nov_mcc > best_nested_nov_mcc:
            best_nested_nov_mcc = nov_mcc
            best_beta = beta

    pb_oof_f = (1.0 - best_beta) * p14_oof + best_beta * tcdf_oof
    pb_te_f = (1.0 - best_beta) * p14_te + best_beta * tcdf_te
    bm, bmult_f = -999.0, (1.0, 1.0)
    for m1 in np.linspace(0.92, 1.18, 14):
        for m2 in np.linspace(0.84, 1.12, 15):
            pred_tr = np.argmax(pb_oof_f[mc_novel] * np.array([[1.0, m1, m2]]), axis=1)
            sc = weighted_mcc_3class(y_cls[mc_novel], pred_tr, w_dom[mc_novel]) - 0.035 * ((m1 - 1.0) ** 2 + (m2 - 1.0) ** 2)
            if sc > bm:
                bm, bmult_f = sc, (float(m1), float(m2))

    final_cls_te = np.argmax(pb_te_f * np.array([[1.0, bmult_f[0], bmult_f[1]]]), axis=1)
    all_argmax_mcc = float(matthews_corrcoef(y_cls[mc], np.argmax(pb_oof_f[mc], axis=1)))
    dist_te = {int(c): int(np.sum(final_cls_te == c)) for c in (0, 1, 2)}
    dist_pct = {k: round(100.0 * v / len(final_cls_te), 1) for k, v in dist_te.items()}
    wc_dict = {m: round(float(w), 3) for m, w in zip(cnames, wc) if w > 0.005}

    print(f"   🔥 14-Classifier Weights: {wc_dict} + Student-t CDF beta={best_beta}")
    print(f"   🏆🏆 [v5.0 hERG GRAND ENSEMBLE] Novel-TestDomain Nested MCC={best_nested_nov_mcc:.4f} | Full-OOF Argmax MCC={all_argmax_mcc:.4f}")
    print(f"   Test-Domain Multipliers=[1.0, {bmult_f[0]:.3f}, {bmult_f[1]:.3f}] | Test Class Dist={dist_te} ({dist_pct}%)")

    report["hERG"] = {
        "models": cscores,
        "classifier_weights": wc_dict,
        "student_t_cdf_beta": best_beta,
        "novel_testdomain_nested_MCC": round(best_nested_nov_mcc, 4),
        "full_oof_argmax_MCC": round(all_argmax_mcc, 4),
        "domain_multipliers": [1.0, round(bmult_f[0], 3), round(bmult_f[1], 3)],
        "test_class_distribution": dist_te,
    }

    reg_csv = SUB_DIR / "pharebio_v5_regression_submission.csv"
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

    cls_csv = SUB_DIR / "pharebio_v5_classification_submission.csv"
    with cls_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Molecule_Name", "SMILES", "hERG_Tier"])
        for i, r in enumerate(test_rows):
            w.writerow([r["Molecule_Name"].strip(), r["SMILES"].strip(), int(final_cls_te[i])])

    # 1:1 Official Backend Verification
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

    (SUB_DIR / "v5_evaluation_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n✅✅ v5.0 WORLD-#1 CHAMPIONSHIP SUBMISSIONS VERIFIED!\n   - {reg_csv}\n   - {cls_csv}")


if __name__ == "__main__":
    main()
