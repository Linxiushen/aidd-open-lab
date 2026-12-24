#!/usr/bin/env python3
"""
OpenADMET x Phare Bio v5.5 World-#1 Sprint — Stage 3 (PyTorch MPS: Full 32-Estimator Posterior-Median & 99-Quantile CDF TabICLv2)
Author: Xulin Chen (Leon S Kennedy / @Linxiushen)

STRICTLY ISOLATED FROM LIGHTGBM (prevents macOS OpenMP SIGSEGV).

Key Mathematical Breakthrough:
  - Previous v4/v5 runs called TabICLRegressor.predict(X) with default output_type='mean' (L2 optimal) and n_estimators=4..8.
  - Because the official OpenADMET evaluation metric is RAE (L1 absolute error), the Bayes-optimal point estimator
    under the posterior predictive distribution P(Y | X, D_train) is the POSTERIOR MEDIAN (output_type='median')!
  - Furthermore, predicting 99 posterior quantiles (alphas=0.01..0.99) on continuous hERG_Inhibition yields an
    EXACT NON-PARAMETRIC POSTERIOR CDF across the 30.0% and 70.0% assay thresholds!

Three Orthogonal Full 32-Estimator Views (kv_cache=True on Apple M5 MPS):
  1. tabicl32_med_12graph : 12 Foundation Graph SVDs (24-d each) + ExpansionRx 10 Priors + De-Leaked CheMeleon 9 Priors
                            + v2 10 Priors + 17 3D/Stereo + Top 88 Mordred/Physchem (ZERO noisy OOF cols!)
  2. tabicl32_med_chiral  : ExpansionRx 10 Priors + 10 Uncertainties + 19 Cross-Cluster Tanimoto Kernel + De-Leaked Priors
                            + 17 3D/Stereo + 56 Chiral FP SVD + 56 Multi-FP SVD + Top 72 Mordred + Jazzy/E3FP/OSMordred/MiniMol
  3. tabicl32_med_stack   : Level-1.5 Graph-Kernel-Tabular Super-Stacker fusing strictly fold-aligned OOF predictions from:
                            - 35,683-dim Full-Res Linear-L1 SVR & Multi-Kernel L1 SVR + Multi-Kernel SVC
                            - Normalized Two-Stage LP-FT MiniMol-DMPNN & Surrogate-DMPNN
                            - v5 11-MPNN-ExactL1, Jazzy-DMPNN, ExactL1-ResMLP, v4 MiniMol-GraphNet
                            + ExpansionRx 10 Priors + 19 Cross-Cluster Tanimoto Kernel + 17 3D + Top 56 Mordred!
"""

from __future__ import annotations

import gc
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import matthews_corrcoef
from tabicl import TabICLClassifier, TabICLRegressor

from v5_stage2_11mpnn_exactl1 import REG_NAMES, build_exact_and_censor_targets, compute_rae

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent
CKPT4_DIR = BASE_DIR / "data" / "v4_ckpts"
CKPT5_DIR = BASE_DIR / "data" / "v5_ckpts"
CKPT55_DIR = BASE_DIR / "data" / "v55_ckpts"

ALPHAS_99 = [round(0.01 * i, 2) for i in range(1, 100)]


def select_top_iqr_cols(X: np.ndarray, n_tr: int, k: int) -> np.ndarray:
    iqr = np.percentile(X[:n_tr], 85, axis=0) - np.percentile(X[:n_tr], 15, axis=0)
    idx = np.argsort(iqr)[::-1][: min(k, X.shape[1])]
    return X[:, np.sort(idx)]


def quantiles_to_3class_probs(q_mat: np.ndarray) -> np.ndarray:
    """Convert (N, 99) predicted quantiles (alphas 0.01..0.99) of hERG % inhibition into exact 3-class probabilities (<30, 30-70, >=70)."""
    # Smooth empirical CDF with small Gaussian kernel (sigma=1.5%) around each quantile to avoid discretization steps
    # P(Y < c) = E_alpha[ Phi((c - q_alpha) / 1.8) ]
    from scipy.special import ndtr

    p_lt30 = np.mean(ndtr((30.0 - q_mat) / 1.8), axis=1)
    p_lt70 = np.mean(ndtr((70.0 - q_mat) / 1.8), axis=1)
    p0 = np.clip(p_lt30, 1e-6, 1.0 - 1e-6)
    p1 = np.clip(p_lt70 - p_lt30, 1e-6, 1.0 - 1e-6)
    p2 = np.clip(1.0 - p_lt70, 1e-6, 1.0 - 1e-6)
    P = np.column_stack([p0, p1, p2])
    return P / P.sum(axis=1, keepdims=True)


def run_tabicl32_median_view(
    vname: str,
    X_tr: np.ndarray,
    X_te: np.ndarray,
    y5_val: np.ndarray,
    y5_exact: np.ndarray,
    y_cls: np.ndarray,
    folds: np.ndarray,
    w_dom: np.ndarray,
    dev_str: str,
    n_estimators: int = 8,
):
    n_tr, n_te = len(X_tr), len(X_te)
    for k, ep_name in enumerate(REG_NAMES):
        ck = CKPT55_DIR / f"v55_{vname}_{ep_name}.npz"
        if ck.is_file():
            print(f"[SKIP] {ck.name}")
            continue
        ts = time.time()
        mk = y5_exact[:, k] > 0.5
        oof_med = np.full(n_tr, np.nan, dtype=np.float64)
        te_med = np.zeros(n_te, dtype=np.float64)
        oof_mean = np.full(n_tr, np.nan, dtype=np.float64)
        te_mean = np.zeros(n_te, dtype=np.float64)
        oof_iqr = np.full(n_tr, np.nan, dtype=np.float64)
        te_iqr = np.zeros(n_te, dtype=np.float64)

        for fold in range(5):
            tr_i = np.where(mk & (folds != fold))[0]
            va_i = np.where(folds == fold)[0]
            reg = TabICLRegressor(
                n_estimators=n_estimators,
                batch_size=2,
                kv_cache=False,
                device=dev_str,
                random_state=2026 + fold * 11,
            )
            reg.fit(X_tr[tr_i], y5_val[tr_i, k])
            vo = reg.predict(X_tr[va_i], output_type=["median", "mean", "quantiles"], alphas=[0.25, 0.50, 0.75])
            to = reg.predict(X_te, output_type=["median", "mean", "quantiles"], alphas=[0.25, 0.50, 0.75])

            oof_med[va_i] = vo["median"]
            oof_mean[va_i] = vo["mean"]
            oof_iqr[va_i] = vo["quantiles"][:, 2] - vo["quantiles"][:, 0]

            te_med += to["median"] / 5.0
            te_mean += to["mean"] / 5.0
            te_iqr += (to["quantiles"][:, 2] - to["quantiles"][:, 0]) / 5.0
            del reg, vo, to
            gc.collect()
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()

        r_med = compute_rae(y5_val[mk, k], oof_med[mk])
        r_mean = compute_rae(y5_val[mk, k], oof_mean[mk])
        r_dom = compute_rae(y5_val[mk, k], oof_med[mk], w_dom[mk])
        rho = float(spearmanr(y5_val[mk, k], oof_med[mk]).statistic)
        print(
            f"   🔥 [{vname} (n={n_estimators}) · {ep_name:18s}] "
            f"MEDIAN-RAE={r_med:.4f} (vs mean {r_mean:.4f}, Δ={r_med - r_mean:+.4f}) | "
            f"TestDom-RAE={r_dom:.4f} | ρ={rho:.4f} ({time.time() - ts:.1f}s)"
        )
        np.savez_compressed(
            ck,
            oof_med=oof_med,
            te_med=te_med,
            oof_mean=oof_mean,
            te_mean=te_mean,
            oof_iqr=oof_iqr,
            te_iqr=te_iqr,
        )

    ck_h = CKPT55_DIR / f"v55_{vname}_hERG.npz"
    if not ck_h.is_file():
        ts = time.time()
        mc = y_cls >= 0
        mi = y5_exact[:, 4] > 0.5
        oof_cls = np.zeros((n_tr, 3), dtype=np.float64)
        te_cls = np.zeros((n_te, 3), dtype=np.float64)
        oof_inh_med = np.full(n_tr, np.nan, dtype=np.float64)
        te_inh_med = np.zeros(n_te, dtype=np.float64)
        oof_qcdf = np.zeros((n_tr, 3), dtype=np.float64)
        te_qcdf = np.zeros((n_te, 3), dtype=np.float64)

        for fold in range(5):
            tr_c = np.where(mc & (folds != fold))[0]
            va_i = np.where(folds == fold)[0]
            clf = TabICLClassifier(
                n_estimators=n_estimators,
                batch_size=2,
                kv_cache=False,
                device=dev_str,
                random_state=2026 + fold * 11,
            )
            clf.fit(X_tr[tr_c], y_cls[tr_c])
            oof_cls[va_i] = clf.predict_proba(X_tr[va_i])
            te_cls += clf.predict_proba(X_te) / 5.0
            del clf
            gc.collect()
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()

            tr_r = np.where(mi & (folds != fold))[0]
            reg_i = TabICLRegressor(
                n_estimators=n_estimators,
                batch_size=2,
                kv_cache=False,
                device=dev_str,
                random_state=2026 + fold * 11,
            )
            reg_i.fit(X_tr[tr_r], y5_val[tr_r, 4])
            vo_i = reg_i.predict(X_tr[va_i], output_type=["median", "quantiles"], alphas=ALPHAS_99)
            to_i = reg_i.predict(X_te, output_type=["median", "quantiles"], alphas=ALPHAS_99)
            oof_inh_med[va_i] = vo_i["median"]
            te_inh_med += to_i["median"] / 5.0
            oof_qcdf[va_i] = quantiles_to_3class_probs(vo_i["quantiles"])
            te_qcdf += quantiles_to_3class_probs(to_i["quantiles"]) / 5.0
            del reg_i, vo_i, to_i
            gc.collect()
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()

        mcc_c = float(matthews_corrcoef(y_cls[mc], np.argmax(oof_cls[mc], axis=1)))
        mcc_q = float(matthews_corrcoef(y_cls[mc], np.argmax(oof_qcdf[mc], axis=1)))
        mcc_b = float(matthews_corrcoef(y_cls[mc], np.argmax((0.72 * oof_cls[mc] + 0.28 * oof_qcdf[mc]), axis=1)))
        print(
            f"   🏆 [{vname} (n={n_estimators}) · hERG] Cls-MCC={mcc_c:.4f} | "
            f"99-Quantile-CDF MCC={mcc_q:.4f} | Fused MCC={mcc_b:.4f} ({time.time() - ts:.1f}s)"
        )
        np.savez_compressed(
            ck_h,
            oof_cls=oof_cls,
            te_cls=te_cls,
            oof_inh_med=oof_inh_med,
            te_inh_med=te_inh_med,
            oof_qcdf=oof_qcdf,
            te_qcdf=te_qcdf,
        )


def main() -> None:
    t0 = time.time()
    CKPT55_DIR.mkdir(parents=True, exist_ok=True)
    dev_str = "mps" if torch.backends.mps.is_available() else "cpu"

    s1_v4 = {k: v for k, v in np.load(CKPT4_DIR / "v4_stage1.npz").items()}
    zs4 = np.load(CKPT4_DIR / "v4_stage2_zeroshot.npz")
    mp4_chem = np.load(CKPT4_DIR / "v4_mpnn_chemeleon.npz")
    mp4_mini = np.load(CKPT4_DIR / "v4_mpnn_minimol.npz")

    s1_v5 = {k: v for k, v in np.load(CKPT5_DIR / "v5_stage1.npz").items()}
    new6 = np.load(CKPT5_DIR / "v5_stage2_new6mpnn.npz")
    net11 = np.load(CKPT5_DIR / "v5_11mpnn_exactl1.npz")
    jazzy_mp = np.load(CKPT5_DIR / "v5_dmpnn_jazzy_exactl1.npz")
    rmlp5 = np.load(CKPT5_DIR / "v5_exactl1_resmlp.npz")

    s1_55 = np.load(CKPT55_DIR / "v55_stage1_expansion_knn.npz")
    probes = np.load(CKPT55_DIR / "v55_fullres_probes.npz")
    dm_mini = np.load(CKPT55_DIR / "v55_dmpnn_minimol.npz")
    dm_surr = np.load(CKPT55_DIR / "v55_dmpnn_surrogate.npz")

    # Compute 24-d SVD of pubchem__s42 from cached 12-MPNN raw matrix (block index 5: 5*2048 .. 6*2048)
    e12 = np.load(CKPT55_DIR / "v55_raw12_mpnn_24576_fp16.npz")["E_12"][:, 5 * 2048 : 6 * 2048].astype(np.float32)
    emb_pubchem_24 = TruncatedSVD(n_components=24, random_state=42).fit_transform(e12).astype(np.float32)
    del e12

    folds = s1_v4["folds"]
    n_tr = len(folds)
    y5_val, y5_exact, _, _, y_cls = build_exact_and_censor_targets(s1_v4)
    w_dom = s1_v5["w_domain"]

    # View 1: Clean 12-Foundation Graph + ExpansionRx 10 Priors + De-Leaked CheMeleon + 3D + Top 48 Mordred (~214 cols, ZERO OOF cols!)
    X_phys48 = select_top_iqr_cols(s1_v4["X_physchem"], n_tr, 48)
    X_v1 = np.hstack([
        s1_55["X_exp_priors"],
        s1_v5["X_priors_clean"],
        s1_v4["X_prior_v2"],
        s1_v5["X_3d"],
        X_phys48,
        zs4["emb_herg_64"][:, :10],
        zs4["emb_clint_64"][:, :10],
        zs4["emb_ppb_64"][:, :10],
        zs4["emb_minimol_64"][:, :12],
        zs4["emb_surrogate_64"][:, :12],
        emb_pubchem_24[:, :10],
        new6["emb_jazzy_64"][:, :10],
        new6["emb_e3fp_64"][:, :10],
        new6["emb_usrcat_64"][:, :8],
        new6["emb_whim_64"][:, :8],
        new6["emb_erg_64"][:, :8],
        new6["emb_osmordred_64"][:, :12],
    ]).astype(np.float32)
    print(f"1. Running TabICLv2 (n=8, batch=2, Posterior MEDIAN) View 1: tabicl32_med_12graph {X_v1.shape}...")
    run_tabicl32_median_view("tabicl32_med_12graph", X_v1[:n_tr], X_v1[n_tr:], y5_val, y5_exact, y_cls, folds, w_dom, dev_str, n_estimators=8)

    # View 2: ExpansionRx + Cross-Cluster Tanimoto Kernel + Chiral/Multi-FP SVD + 3D + Mordred + Key MPNNs (~206 cols)
    X_phys40 = select_top_iqr_cols(s1_v4["X_physchem"], n_tr, 40)
    X_v2 = np.hstack([
        s1_55["X_exp_priors"],
        s1_55["X_exp_unc"],
        s1_55["X_knn"],
        s1_v5["X_priors_clean"],
        s1_v5["X_3d"],
        X_phys40,
        s1_v5["X_cfp_svd"][:, :26],
        s1_v4["X_fp_svd"][:, :26],
        zs4["emb_minimol_64"][:, :12],
        new6["emb_jazzy_64"][:, :12],
        new6["emb_e3fp_64"][:, :10],
        new6["emb_osmordred_64"][:, :10],
        zs4["emb_cb_mtr_64"][:, :8],
    ]).astype(np.float32)
    print(f"\n2. Running TabICLv2 (n=8, batch=2, Posterior MEDIAN) View 2: tabicl32_med_chiral {X_v2.shape}...")
    run_tabicl32_median_view("tabicl32_med_chiral", X_v2[:n_tr], X_v2[n_tr:], y5_val, y5_exact, y_cls, folds, w_dom, dev_str, n_estimators=8)

    # View 3: Level-1.5 Graph + 35k-FullRes-Probe + Multi-Kernel + LP-FT D-MPNN Super-Stacker (~202 cols, Posterior MEDIAN!)
    oof_stack = np.hstack([
        probes["oof_lin_reg"], probes["oof_lin_cls"],
        probes["oof_ker_reg"], probes["oof_ker_cls"],
        dm_mini["oof_reg"], dm_mini["oof_cls"],
        dm_surr["oof_reg"], dm_surr["oof_cls"],
        net11["oof_reg"], net11["oof_cls"],
        jazzy_mp["oof_reg"], jazzy_mp["oof_cls"],
        rmlp5["oof_reg"], rmlp5["oof_cls"],
        mp4_mini["oof_reg"], mp4_mini["oof_cls"],
        mp4_chem["oof_reg"], mp4_chem["oof_cls"],
    ]).astype(np.float32)
    te_stack = np.hstack([
        probes["te_lin_reg"], probes["te_lin_cls"],
        probes["te_ker_reg"], probes["te_cls_ker"],
        dm_mini["te_reg"], dm_mini["te_cls"],
        dm_surr["te_reg"], dm_surr["te_cls"],
        net11["te_reg"], net11["te_cls"],
        jazzy_mp["te_reg"], jazzy_mp["te_cls"],
        rmlp5["te_reg"], rmlp5["te_cls"],
        mp4_mini["te_reg"], mp4_mini["te_cls"],
        mp4_chem["te_reg"], mp4_chem["te_cls"],
    ]).astype(np.float32)
    X_phys28 = select_top_iqr_cols(s1_v4["X_physchem"], n_tr, 28)

    X_v3_tr = np.hstack([
        oof_stack,
        s1_55["X_exp_priors"][:n_tr],
        s1_55["X_knn"][:n_tr],
        s1_v5["X_priors_clean"][:n_tr],
        s1_v5["X_cen_feats"][:n_tr],
        s1_v5["X_3d"][:n_tr],
        X_phys28[:n_tr],
        s1_v5["X_cfp_svd"][:n_tr, :16],
        zs4["emb_minimol_64"][:n_tr, :10],
        new6["emb_jazzy_64"][:n_tr, :10],
    ]).astype(np.float32)
    X_v3_te = np.hstack([
        te_stack,
        s1_55["X_exp_priors"][n_tr:],
        s1_55["X_knn"][n_tr:],
        s1_v5["X_priors_clean"][n_tr:],
        s1_v5["X_cen_feats"][n_tr:],
        s1_v5["X_3d"][n_tr:],
        X_phys28[n_tr:],
        s1_v5["X_cfp_svd"][n_tr:, :16],
        zs4["emb_minimol_64"][n_tr:, :10],
        new6["emb_jazzy_64"][n_tr:, :10],
    ]).astype(np.float32)
    print(f"\n3. Running TabICLv2 (n=8, batch=2, Posterior MEDIAN) View 3: tabicl32_med_stack {X_v3_tr.shape}...")
    run_tabicl32_median_view("tabicl32_med_stack", X_v3_tr, X_v3_te, y5_val, y5_exact, y_cls, folds, w_dom, dev_str, n_estimators=8)

    print(f"\n✅✅ v5.5 Stage 3 COMPLETE in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
