#!/usr/bin/env python3
"""
OpenADMET x Phare Bio v6.0 World-Top-5 Sprint — Stage 3 (PyTorch MPS: 18-MPNN + 26-Megapool Posterior-Median & Hill-Logit TabICLv2 + 99-Quantile CDF)
Author: Xulin Chen (Leon S Kennedy / @Linxiushen)

STRICTLY ISOLATED FROM LIGHTGBM (prevents macOS OpenMP SIGSEGV).
Uses MPS-safe batch_size=2 + gc.collect() + torch.mps.empty_cache() after every fold (~205-215 cols).

1. tabicl_v6_18graph_tox : All 18 Foundation MPNN SVDs + MoLFormer/LM SVD + 26 Megapool (Tox21/ClinTox/LD50/DILI/pKa/Biogen/306k-hERG)
                           + 14 CYP7/5-HT2B/AhR/PXR/LogD/MPBP Priors + 10 ExpansionRx Priors + 17 3D/Stereo + Top 36 Mordred!
2. tabicl_v6_megastack   : Level-1.5 Super-Stacker fusing strictly fold-aligned OOF predictions from:
                           - 48,790-dim 18-MPNN Multi-Kernel L1, Linear L1, Hill-Logit RPTEC Multi-Kernel L1, Multi-Kernel SVC
                           - 18-MPNN Dual-Space ToxNet (6 reg heads incl. Hill-Logit RPTEC + 3 cls)
                           - LP-FT Human CYP450-7 Specialist D-MPNN + LP-FT MiniMol-DMPNN + LP-FT Surrogate-DMPNN
                           - v5 11-MPNN-ExactL1 + ExactL1-ResMLP
                           + 26 Megapool Priors + 14 CYP7/5-HT2B/AhR/PXR Priors + 10 ExpansionRx + Cross-Cluster Tanimoto Kernel!
3. Dedicated Hill-Logit Dose-Response Posterior-Median TabICLv2 (`tabicl_v6_hill_rptec_ppb`) on:
   - RPTEC_Cytotoxicity: z = logit(clip(y/100, 0.0025, 0.9925)) -> 100 * sigmoid(z_median)
   - PPB_fu:             z = logit(clip(10^y_log10, 0.001, 0.9985)) -> log10(sigmoid(z_median)) (physical fu < 1.0 ceiling!)
"""

from __future__ import annotations

import gc
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from scipy.special import ndtr
from scipy.stats import spearmanr
from sklearn.metrics import matthews_corrcoef
from tabicl import TabICLClassifier, TabICLRegressor

from v5_stage2_11mpnn_exactl1 import REG_NAMES, build_exact_and_censor_targets, compute_rae
from v6_stage2_18mpnn_49k_hill_and_cyp7_dmpnn import hill_logit_fwd, hill_logit_inv

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent
CK4_DIR = BASE_DIR / "data" / "v4_ckpts"
CK5_DIR = BASE_DIR / "data" / "v5_ckpts"
CK55_DIR = BASE_DIR / "data" / "v55_ckpts"
CK6_DIR = BASE_DIR / "data" / "v6_ckpts"

ALPHAS_99 = [round(0.01 * i, 2) for i in range(1, 100)]


def select_top_iqr_cols(X: np.ndarray, n_tr: int, k: int) -> np.ndarray:
    iqr = np.percentile(X[:n_tr], 85, axis=0) - np.percentile(X[:n_tr], 15, axis=0)
    idx = np.argsort(iqr)[::-1][: min(k, X.shape[1])]
    return X[:, np.sort(idx)]


def quantiles_to_3class_probs(q_mat: np.ndarray) -> np.ndarray:
    p_lt30 = np.mean(ndtr((30.0 - q_mat) / 1.8), axis=1)
    p_lt70 = np.mean(ndtr((70.0 - q_mat) / 1.8), axis=1)
    P = np.column_stack([
        np.clip(p_lt30, 1e-6, 1.0 - 1e-6),
        np.clip(p_lt70 - p_lt30, 1e-6, 1.0 - 1e-6),
        np.clip(1.0 - p_lt70, 1e-6, 1.0 - 1e-6),
    ])
    return P / P.sum(axis=1, keepdims=True)


def run_tabicl_v6_view(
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
        ck = CK6_DIR / f"v6_{vname}_{ep_name}.npz"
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
                random_state=606 + fold * 13,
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
        r_dom = compute_rae(y5_val[mk, k], oof_med[mk], w_dom[mk])
        rho = float(spearmanr(y5_val[mk, k], oof_med[mk]).statistic)
        print(f"   🔥 [{vname} · {ep_name:18s}] MEDIAN-RAE={r_med:.4f} | TestDom-RAE={r_dom:.4f} | ρ={rho:.4f} ({time.time() - ts:.1f}s)")
        np.savez_compressed(ck, oof_med=oof_med, te_med=te_med, oof_mean=oof_mean, te_mean=te_mean, oof_iqr=oof_iqr, te_iqr=te_iqr)

    ck_h = CK6_DIR / f"v6_{vname}_hERG.npz"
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
            clf = TabICLClassifier(n_estimators=n_estimators, batch_size=2, kv_cache=False, device=dev_str, random_state=606 + fold * 13)
            clf.fit(X_tr[tr_c], y_cls[tr_c])
            oof_cls[va_i] = clf.predict_proba(X_tr[va_i])
            te_cls += clf.predict_proba(X_te) / 5.0
            del clf
            gc.collect()
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()

            tr_r = np.where(mi & (folds != fold))[0]
            reg_i = TabICLRegressor(n_estimators=n_estimators, batch_size=2, kv_cache=False, device=dev_str, random_state=606 + fold * 13)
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
        print(f"   🏆 [{vname} · hERG] Cls-MCC={mcc_c:.4f} | 99Q-CDF MCC={mcc_q:.4f} ({time.time() - ts:.1f}s)")
        np.savez_compressed(ck_h, oof_cls=oof_cls, te_cls=te_cls, oof_inh_med=oof_inh_med, te_inh_med=te_inh_med, oof_qcdf=oof_qcdf, te_qcdf=te_qcdf)


def run_hill_logit_specialists(
    X1_tr: np.ndarray,
    X1_te: np.ndarray,
    X2_tr: np.ndarray,
    X2_te: np.ndarray,
    y5_val: np.ndarray,
    y5_exact: np.ndarray,
    folds: np.ndarray,
    w_dom: np.ndarray,
    dev_str: str,
):
    """Train Posterior-Median TabICLv2 in exact physical Hill-Logit space on RPTEC_Cytotoxicity (0..100%) and PPB_fu (0..1.0)!"""
    ck = CK6_DIR / "v6_tabicl_hill_specialists.npz"
    if ck.is_file():
        print(f"[SKIP] {ck.name}")
        return

    ts = time.time()
    n_tr, n_te = len(X1_tr), len(X1_te)

    # 1. RPTEC Hill-Logit across View 1 (18graph_tox) and View 2 (megastack)
    mk_r = y5_exact[:, 3] > 0.5
    z_r = hill_logit_fwd(y5_val[:, 3])
    oof_r1, te_r1 = np.zeros(n_tr), np.zeros(n_te)
    oof_r2, te_r2 = np.zeros(n_tr), np.zeros(n_te)

    for fold in range(5):
        tr_i = np.where(mk_r & (folds != fold))[0]
        va_i = np.where(folds == fold)[0]
        for (Xtr, Xte, oof_a, te_a, sd_off) in [(X1_tr, X1_te, oof_r1, te_r1, 0), (X2_tr, X2_te, oof_r2, te_r2, 50)]:
            reg = TabICLRegressor(n_estimators=8, batch_size=2, kv_cache=False, device=dev_str, random_state=700 + sd_off + fold)
            reg.fit(Xtr[tr_i], z_r[tr_i])
            oof_a[va_i] = hill_logit_inv(reg.predict(Xtr[va_i], output_type="median"))
            te_a += hill_logit_inv(reg.predict(Xte, output_type="median")) / 5.0
            del reg
            gc.collect()
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()

    print(
        f"   🔥🔥 [Hill-Logit TabICLv2 · RPTEC_Cytotoxicity] View1 RAE={compute_rae(y5_val[mk_r, 3], oof_r1[mk_r]):.4f} "
        f"(TestDom={compute_rae(y5_val[mk_r, 3], oof_r1[mk_r], w_dom[mk_r]):.4f}) | "
        f"MegaStack RAE={compute_rae(y5_val[mk_r, 3], oof_r2[mk_r]):.4f} "
        f"(TestDom={compute_rae(y5_val[mk_r, 3], oof_r2[mk_r], w_dom[mk_r]):.4f})"
    )

    # 2. PPB_fu Logit-Fraction (y_val[:, 2] is log10(fu) -> fu = 10^y in (0.001, 0.999) -> z = ln(fu / (1 - fu)))
    mk_p = y5_exact[:, 2] > 0.5
    fu = np.clip(np.power(10.0, y5_val[:, 2]), 0.001, 0.9985)
    z_p = np.log(fu / (1.0 - fu))
    oof_p1, te_p1 = np.zeros(n_tr), np.zeros(n_te)
    oof_p2, te_p2 = np.zeros(n_tr), np.zeros(n_te)

    def _inv_ppb(z_arr: np.ndarray) -> np.ndarray:
        fu_hat = 1.0 / (1.0 + np.exp(-np.clip(z_arr, -9.0, 9.0)))
        return np.log10(np.clip(fu_hat, 1e-4, 0.999))

    for fold in range(5):
        tr_i = np.where(mk_p & (folds != fold))[0]
        va_i = np.where(folds == fold)[0]
        for (Xtr, Xte, oof_a, te_a, sd_off) in [(X1_tr, X1_te, oof_p1, te_p1, 100), (X2_tr, X2_te, oof_p2, te_p2, 150)]:
            reg = TabICLRegressor(n_estimators=8, batch_size=2, kv_cache=False, device=dev_str, random_state=700 + sd_off + fold)
            reg.fit(Xtr[tr_i], z_p[tr_i])
            oof_a[va_i] = _inv_ppb(reg.predict(Xtr[va_i], output_type="median"))
            te_a += _inv_ppb(reg.predict(Xte, output_type="median")) / 5.0
            del reg
            gc.collect()
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()

    print(
        f"   🔥🔥 [Bounded-Logit TabICLv2 · PPB_fu] View1 RAE={compute_rae(y5_val[mk_p, 2], oof_p1[mk_p]):.4f} | "
        f"MegaStack RAE={compute_rae(y5_val[mk_p, 2], oof_p2[mk_p]):.4f} ({time.time() - ts:.1f}s)"
    )

    np.savez_compressed(
        ck,
        oof_rptec_hill_v1=oof_r1,
        te_rptec_hill_v1=te_r1,
        oof_rptec_hill_stack=oof_r2,
        te_rptec_hill_stack=te_r2,
        oof_ppb_logit_v1=oof_p1,
        te_ppb_logit_v1=te_p1,
        oof_ppb_logit_stack=oof_p2,
        te_ppb_logit_stack=te_p2,
    )


def main() -> None:
    t0 = time.time()
    CK6_DIR.mkdir(parents=True, exist_ok=True)
    dev_str = "mps" if torch.backends.mps.is_available() else "cpu"

    s1_v4 = {k: v for k, v in np.load(CK4_DIR / "v4_stage1.npz").items()}
    zs4 = np.load(CK4_DIR / "v4_stage2_zeroshot.npz")
    mp4_mini = np.load(CK4_DIR / "v4_mpnn_minimol.npz")

    s1_v5 = {k: v for k, v in np.load(CK5_DIR / "v5_stage1.npz").items()}
    new6 = np.load(CK5_DIR / "v5_stage2_new6mpnn.npz")
    net11 = np.load(CK5_DIR / "v5_11mpnn_exactl1.npz")
    rmlp5 = np.load(CK5_DIR / "v5_exactl1_resmlp.npz")

    s1_55 = np.load(CK55_DIR / "v55_stage1_expansion_knn.npz")
    dm_mini = np.load(CK55_DIR / "v55_dmpnn_minimol.npz")
    dm_surr = np.load(CK55_DIR / "v55_dmpnn_surrogate.npz")

    s1_6 = np.load(CK6_DIR / "v6_stage1_megapool_priors.npz")
    oa_lm = np.load(CK6_DIR / "v6_stage2_new6oa_and_lm.npz")
    p49 = np.load(CK6_DIR / "v6_49k_probes.npz")
    net18 = np.load(CK6_DIR / "v6_18mpnn_tox_net.npz")
    dm_cyp7 = np.load(CK6_DIR / "v6_dmpnn_cyp7.npz")

    folds = s1_v4["folds"]
    n_tr = len(folds)
    y5_val, y5_exact, _, _, y_cls = build_exact_and_censor_targets(s1_v4)
    w_dom = s1_v5["w_domain"]

    # View 1: 18-MPNN + Chemical LM + 26 Megapool (Tox21/LD50/ClinTox/pKa/Biogen/306k-hERG) + 14 CYP7/5-HT2B/AhR/PXR + 10 ExpansionRx + 3D + Mordred (~214 cols)
    X_phys32 = select_top_iqr_cols(s1_v4["X_physchem"], n_tr, 32)
    X_v1 = np.hstack([
        s1_6["X_v6_priors"],            # 26
        oa_lm["X_oa6_preds"],           # 14
        s1_55["X_exp_priors"],          # 10
        s1_v5["X_priors_clean"],        # 9
        s1_v5["X_3d"],                  # 17
        X_phys32,                       # 32
        oa_lm["emb_lm_64"][:, :10],     # 10
        oa_lm["emb_cyp7_v2_64"][:, :8],
        oa_lm["emb_ht2b_v1_64"][:, :6],
        oa_lm["emb_ahr_v1_64"][:, :6],
        oa_lm["emb_pxr_v1_64"][:, :6],
        oa_lm["emb_logd_mini_64"][:, :6],
        oa_lm["emb_mpbp_mini_64"][:, :6],
        zs4["emb_herg_64"][:, :6],
        zs4["emb_clint_64"][:, :6],
        zs4["emb_ppb_64"][:, :6],
        zs4["emb_minimol_64"][:, :8],
        zs4["emb_surrogate_64"][:, :8],
        new6["emb_jazzy_64"][:, :6],
        new6["emb_e3fp_64"][:, :6],
        new6["emb_osmordred_64"][:, :8],
    ]).astype(np.float32)
    print(f"1. Running TabICLv2 (n=8, batch=2, Posterior MEDIAN) View 1: tabicl_v6_18graph_tox {X_v1.shape}...")
    run_tabicl_v6_view("tabicl_18graph_tox", X_v1[:n_tr], X_v1[n_tr:], y5_val, y5_exact, y_cls, folds, w_dom, dev_str, n_estimators=8)

    # View 2: Level-1.5 Mega-Stacker fusing 49k Multi-Kernel/Hill-Logit + 18MPNN-ToxNet + CYP7/MiniMol/Surrogate D-MPNNs + 26 Megapool Priors (~208 cols)
    oof_st = np.hstack([
        p49["oof_ker_reg"], p49["oof_lin_reg"],
        p49["oof_hill_ker_rptec"][:, None], p49["oof_hill_lin_rptec"][:, None],
        p49["oof_ker_cls"], p49["oof_lin_cls"],
        net18["oof_reg"], net18["oof_cls"],
        dm_cyp7["oof_reg"], dm_cyp7["oof_cls"],
        dm_mini["oof_reg"], dm_mini["oof_cls"],
        dm_surr["oof_reg"], dm_surr["oof_cls"],
        net11["oof_reg"], net11["oof_cls"],
        rmlp5["oof_reg"], rmlp5["oof_cls"],
        mp4_mini["oof_reg"], mp4_mini["oof_cls"],
    ]).astype(np.float32)
    te_st = np.hstack([
        p49["te_ker_reg"], p49["te_lin_reg"],
        p49["te_hill_ker_rptec"][:, None], p49["te_hill_lin_rptec"][:, None],
        p49["te_ker_cls"], p49["te_lin_cls"],
        net18["te_reg"], net18["te_cls"],
        dm_cyp7["te_reg"], dm_cyp7["te_cls"],
        dm_mini["te_reg"], dm_mini["te_cls"],
        dm_surr["te_reg"], dm_surr["te_cls"],
        net11["te_reg"], net11["te_cls"],
        rmlp5["te_reg"], rmlp5["te_cls"],
        mp4_mini["te_reg"], mp4_mini["te_cls"],
    ]).astype(np.float32)
    X_phys20 = select_top_iqr_cols(s1_v4["X_physchem"], n_tr, 20)

    X_v2_tr = np.hstack([
        oof_st,
        s1_6["X_v6_priors"][:n_tr],
        oa_lm["X_oa6_preds"][:n_tr],
        s1_55["X_exp_priors"][:n_tr],
        s1_55["X_knn"][:n_tr],
        s1_v5["X_cen_feats"][:n_tr],
        s1_v5["X_3d"][:n_tr],
        X_phys20[:n_tr],
        s1_v5["X_cfp_svd"][:n_tr, :14],
    ]).astype(np.float32)
    X_v2_te = np.hstack([
        te_st,
        s1_6["X_v6_priors"][n_tr:],
        oa_lm["X_oa6_preds"][n_tr:],
        s1_55["X_exp_priors"][n_tr:],
        s1_55["X_knn"][n_tr:],
        s1_v5["X_cen_feats"][n_tr:],
        s1_v5["X_3d"][n_tr:],
        X_phys20[n_tr:],
        s1_v5["X_cfp_svd"][n_tr:, :14],
    ]).astype(np.float32)
    print(f"\n2. Running TabICLv2 (n=8, batch=2, Posterior MEDIAN) View 2: tabicl_v6_megastack {X_v2_tr.shape}...")
    run_tabicl_v6_view("tabicl_megastack", X_v2_tr, X_v2_te, y5_val, y5_exact, y_cls, folds, w_dom, dev_str, n_estimators=8)

    print("\n3. Running Dedicated Physical Hill-Logit Specialists for RPTEC_Cytotoxicity & PPB_fu...")
    run_hill_logit_specialists(X_v1[:n_tr], X_v1[n_tr:], X_v2_tr, X_v2_te, y5_val, y5_exact, folds, w_dom, dev_str)

    print(f"\n✅✅ v6.0 Stage 3 COMPLETE in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
