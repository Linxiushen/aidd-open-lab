#!/usr/bin/env python3
"""
OpenADMET x Phare Bio v5.5 World-#1 Sprint — Stage 1 (Pure CPU: ExpansionRx 10-Endpoint Transfer + Leak-Free Inter-Cluster Tanimoto Kernel)
Author: Xulin Chen (Leon S Kennedy / @Linxiushen)

STRICTLY ISOLATED FROM PYTORCH (prevents macOS OpenMP SIGSEGV).

1. Parses all 7,618 experimental compounds from OpenADMET-ExpansionRx (expansion_data_raw.csv) across 10 ADME assays:
   [LogD, KSOL, HLM CLint, RLM CLint, MLM CLint, Caco-2 Papp A>B, Caco-2 Efflux, MPPB, MBPB, MGMB].
   - Strips any connectivity-InChIKey overlap with Phare Bio train/test to guarantee ZERO target/literature bias.
   - Featurizes all 7,618 ExpansionRx + 9,303 Phare Bio molecules identically with 210 RDKit 2D descriptors +
     Count Chiral ECFP4(2048) + Count Chiral FCFP4(1024) + AtomPair(1024) + Torsion(512) + MACCS(167) + 128-d SVD.
   - Trains 5-Fold LightGBM (L1) + CatBoost (MAE) ensembles on each of the 10 ExpansionRx endpoints and predicts
     20 zero-leakage experimental ADME transfer features (10 LGBM + 10 CatBoost + 10 mean = 10 clean fused priors
     + 10 model disagreement uncertainties) for all 9,303 Phare Bio molecules!

2. Computes Strictly Out-Of-Fold (cross-cluster, folds[nbr] != folds[i]) Tanimoto Nadaraya-Watson Kernel Priors
   across all 5 Phare Bio endpoints + censor rates + max cross-cluster Tanimoto similarity!
"""

from __future__ import annotations

import csv
import json
import math
import re
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import lightgbm as lgb
import numpy as np
from catboost import CatBoostRegressor
from rdkit import Chem
from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator
from scipy.stats import spearmanr
from sklearn.decomposition import TruncatedSVD
from sklearn.model_selection import KFold

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent
FOUND_DIR = BASE_DIR / "data" / "v4_foundation"
CKPT4_DIR = BASE_DIR / "data" / "v4_ckpts"
CKPT55_DIR = BASE_DIR / "data" / "v55_ckpts"

EXP_ENDPOINTS = [
    ("LogD", False),
    ("KSOL", True),
    ("HLM CLint", True),
    ("RLM CLint", True),
    ("MLM CLint", True),
    ("Caco-2 Permeability Papp A>B", True),
    ("Caco-2 Permeability Efflux", True),
    ("MPPB", True),
    ("MBPB", True),
    ("MGMB", True),
]

DESC_FUNCS = [(nm, fn) for nm, fn in Descriptors._descList if nm != "Ipc"]


def parse_censored_float(raw: str, is_log10: bool) -> tuple[float, int]:
    """Return (transformed_val, mod_code) where mod_code in {0: exact, -1: <, 1: >, -9: missing}."""
    if not raw:
        return (np.nan, -9)
    s = raw.strip()
    if not s:
        return (np.nan, -9)
    mod = 0
    if s.startswith("<"):
        mod = -1
        s = s.lstrip("<=").strip()
    elif s.startswith(">"):
        mod = 1
        s = s.lstrip(">=").strip()
    m = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", s)
    if not m:
        return (np.nan, -9)
    v = float(m.group(0))
    if not math.isfinite(v):
        return (np.nan, -9)
    if is_log10:
        if v <= 0:
            v = 1e-4
        v = math.log10(v)
    return (v, mod)


def _featurize_chunk(smiles_chunk: list[str]) -> tuple[np.ndarray, np.ndarray]:
    n = len(smiles_chunk)
    n_desc = len(DESC_FUNCS)
    X_d = np.zeros((n, n_desc), dtype=np.float32)
    X_fp = np.zeros((n, 2048 + 1024 + 1024 + 512 + 167), dtype=np.float32)

    g_ec4 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)
    inv_f = rdFingerprintGenerator.GetMorganFeatureAtomInvGen()
    g_fc4 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024, includeChirality=True, atomInvariantsGenerator=inv_f)
    g_ap = rdFingerprintGenerator.GetAtomPairGenerator(fpSize=1024, includeChirality=True)
    g_tt = rdFingerprintGenerator.GetTopologicalTorsionGenerator(fpSize=512, includeChirality=True)

    for i, smi in enumerate(smiles_chunk):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        for j, (_, fn) in enumerate(DESC_FUNCS):
            try:
                val = float(fn(mol))
                if math.isfinite(val):
                    X_d[i, j] = max(-1e5, min(1e5, val))
            except Exception:
                pass
        f1 = np.log1p(g_ec4.GetCountFingerprintAsNumPy(mol).astype(np.float32))
        f2 = np.log1p(g_fc4.GetCountFingerprintAsNumPy(mol).astype(np.float32))
        f3 = np.log1p(g_ap.GetCountFingerprintAsNumPy(mol).astype(np.float32))
        f4 = np.log1p(g_tt.GetCountFingerprintAsNumPy(mol).astype(np.float32))
        mc = np.array(MACCSkeys.GenMACCSKeys(mol), dtype=np.float32)
        X_fp[i] = np.concatenate([f1, f2, f3, f4, mc])
    return X_d, X_fp


def featurize_parallel(smiles_list: list[str]) -> tuple[np.ndarray, np.ndarray]:
    chunks = [smiles_list[i : i + 650] for i in range(0, len(smiles_list), 650)]
    with ProcessPoolExecutor(max_workers=6) as ex:
        parts = list(ex.map(_featurize_chunk, chunks))
    X_d = np.vstack([p[0] for p in parts])
    X_fp = np.vstack([p[1] for p in parts])
    return X_d, X_fp


def compute_oof_tanimoto_kernel(s1_v4: dict) -> np.ndarray:
    """Strictly cross-fold (out-of-cluster) multi-bandwidth Tanimoto kernel predictions across all 5 endpoints."""
    folds = s1_v4["folds"]
    y_val, y_mod = s1_v4["y_val"], s1_v4["y_mod"]
    y_cls, y_inh = s1_v4["y_herg_cls"], s1_v4["y_herg_inh"]
    tr_idx, tr_sim = s1_v4["tr_knn_idx"], s1_v4["tr_knn_sim"]
    te_idx, te_sim = s1_v4["te_knn_idx"], s1_v4["te_knn_sim"]

    n_tr = len(folds)
    n_te = len(te_idx)

    # Global training medians for fallback when similarities are very small
    meds = np.zeros(5, dtype=np.float64)
    for k in range(4):
        meds[k] = float(np.median(y_val[y_mod[:, k] == 0, k]))
    meds[4] = float(np.median(y_inh[~np.isnan(y_inh)]))
    cls_prior = np.array([np.mean(y_cls[y_cls >= 0] == c) for c in range(3)], dtype=np.float64)

    # Features per molecule:
    # - max_sim, mean_top5_sim (2)
    # - 5 endpoints x 2 bandwidths (p=2, p=6) exact-value Nadaraya-Watson predictions (10)
    # - 3 hERG class kernel probabilities (p=4) (3)
    # - 4 left/right censor local neighbor rates (HLM<, PPB<, RPTEC<, RPTEC>) (4)
    # Total = 19 clean out-of-cluster Tanimoto neighborhood features!
    F_tr = np.zeros((n_tr, 19), dtype=np.float32)
    F_te = np.zeros((n_te, 19), dtype=np.float32)

    def _fill_row(nbrs: np.ndarray, sims: np.ndarray) -> np.ndarray:
        feat = np.zeros(19, dtype=np.float32)
        if len(nbrs) == 0:
            feat[2:7] = meds
            feat[7:12] = meds
            feat[12:15] = cls_prior
            return feat
        feat[0] = float(sims[0])
        feat[1] = float(np.mean(sims[: min(5, len(sims))]))
        w2 = np.power(np.maximum(sims, 1e-4), 2.0)
        w6 = np.power(np.maximum(sims, 1e-4), 6.0)
        w4 = np.power(np.maximum(sims, 1e-4), 4.0)

        for k in range(4):
            mk = y_mod[nbrs, k] == 0
            if np.any(mk):
                yk = y_val[nbrs[mk], k]
                s2, s6 = w2[mk], w6[mk]
                # Shrink toward global median when max similarity is low
                alpha2 = float(np.sum(s2)) / (float(np.sum(s2)) + 0.15)
                alpha6 = float(np.sum(s6)) / (float(np.sum(s6)) + 0.02)
                feat[2 + k] = float(alpha2 * (np.sum(s2 * yk) / np.sum(s2)) + (1.0 - alpha2) * meds[k])
                feat[7 + k] = float(alpha6 * (np.sum(s6 * yk) / np.sum(s6)) + (1.0 - alpha6) * meds[k])
            else:
                feat[2 + k] = float(meds[k])
                feat[7 + k] = float(meds[k])

        mi = ~np.isnan(y_inh[nbrs])
        if np.any(mi):
            yi = y_inh[nbrs[mi]]
            s2, s6 = w2[mi], w6[mi]
            a2 = float(np.sum(s2)) / (float(np.sum(s2)) + 0.15)
            a6 = float(np.sum(s6)) / (float(np.sum(s6)) + 0.02)
            feat[6] = float(a2 * (np.sum(s2 * yi) / np.sum(s2)) + (1.0 - a2) * meds[4])
            feat[11] = float(a6 * (np.sum(s6 * yi) / np.sum(s6)) + (1.0 - a6) * meds[4])
        else:
            feat[6] = float(meds[4])
            feat[11] = float(meds[4])

        mc = y_cls[nbrs] >= 0
        if np.any(mc):
            yc = y_cls[nbrs[mc]]
            s4 = w4[mc]
            a4 = float(np.sum(s4)) / (float(np.sum(s4)) + 0.08)
            for c in range(3):
                p_loc = float(np.sum(s4[yc == c]) / np.sum(s4))
                feat[12 + c] = float(a4 * p_loc + (1.0 - a4) * cls_prior[c])
        else:
            feat[12:15] = cls_prior

        # Local censor probabilities
        for ci, (ep_i, mcode) in enumerate([(0, -1), (2, -1), (3, -1), (3, 1)]):
            ms = y_mod[nbrs, ep_i] != -9
            if np.any(ms):
                s4 = w4[ms]
                feat[15 + ci] = float(np.sum(s4[y_mod[nbrs[ms], ep_i] == mcode]) / np.sum(s4))
        return feat

    for i in range(n_tr):
        nb = tr_idx[i]
        sm = tr_sim[i]
        valid = (nb >= 0) & (nb != i)
        nb, sm = nb[valid], sm[valid]
        cross = folds[nb] != folds[i]
        F_tr[i] = _fill_row(nb[cross], sm[cross])

    for i in range(n_te):
        nb = te_idx[i]
        sm = te_sim[i]
        valid = nb >= 0
        F_te[i] = _fill_row(nb[valid], sm[valid])

    return np.vstack([F_tr, F_te])


def main() -> None:
    t0 = time.time()
    CKPT55_DIR.mkdir(parents=True, exist_ok=True)
    out_p = CKPT55_DIR / "v55_stage1_expansion_knn.npz"
    if out_p.is_file():
        print(f"[SKIP] {out_p.name} already exists")
        return

    smi_doc = json.loads((CKPT4_DIR / "v4_smiles.json").read_text(encoding="utf-8"))
    phare_smiles: list[str] = smi_doc["all_smiles"] if isinstance(smi_doc, dict) else smi_doc
    s1_v4_npz = np.load(CKPT4_DIR / "v4_stage1.npz")
    s1_v4 = {k: s1_v4_npz[k] for k in s1_v4_npz.files}
    n_phare = len(phare_smiles)
    n_tr = len(s1_v4["folds"])

    # Compute Phare Bio connectivity InChIKeys to guarantee zero leakage from ExpansionRx
    phare_iks = set()
    for s in phare_smiles:
        m = Chem.MolFromSmiles(s)
        if m is not None:
            phare_iks.add(Chem.MolToInchiKey(m).split("-")[0])

    exp_smiles = []
    exp_y = []
    exp_mod = []
    n_overlap = 0
    with (FOUND_DIR / "expansion_data_raw.csv").open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            smi = (row.get("SMILES") or "").strip()
            if not smi:
                continue
            m = Chem.MolFromSmiles(smi)
            if m is None:
                continue
            ik = Chem.MolToInchiKey(m).split("-")[0]
            if ik in phare_iks:
                n_overlap += 1
                continue
            yv = np.full(len(EXP_ENDPOINTS), np.nan, dtype=np.float64)
            ym = np.full(len(EXP_ENDPOINTS), -9, dtype=np.int8)
            for j, (col, is_l10) in enumerate(EXP_ENDPOINTS):
                v, mc = parse_censored_float(row.get(col, ""), is_l10)
                yv[j] = v
                ym[j] = mc
            exp_smiles.append(Chem.MolToSmiles(m, isomericSmiles=True))
            exp_y.append(yv)
            exp_mod.append(ym)

    exp_y_arr = np.vstack(exp_y)
    exp_mod_arr = np.vstack(exp_mod)
    n_exp = len(exp_smiles)
    print(f"[v5.5 Stage 1] ExpansionRx clean molecules={n_exp} (excluded {n_overlap} connectivity overlaps with Phare Bio)")

    ts = time.time()
    all_comb_smiles = exp_smiles + phare_smiles
    X_d_all, X_fp_all = featurize_parallel(all_comb_smiles)
    svd128 = TruncatedSVD(n_components=128, random_state=42).fit_transform(X_fp_all).astype(np.float32)

    X_dense_all = np.hstack([X_d_all, svd128]).astype(np.float32)
    X_full_all = np.hstack([X_d_all, svd128, X_fp_all]).astype(np.float32)

    Xd_exp, Xd_ph = X_dense_all[:n_exp], X_dense_all[n_exp:]
    Xf_exp, Xf_ph = X_full_all[:n_exp], X_full_all[n_exp:]
    print(f"   Featurized {len(all_comb_smiles)} total molecules (X_full={X_full_all.shape}) in {time.time() - ts:.1f}s!")

    X_exp_priors = np.zeros((n_phare, len(EXP_ENDPOINTS)), dtype=np.float32)
    X_exp_unc = np.zeros((n_phare, len(EXP_ENDPOINTS)), dtype=np.float32)

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    for j, (col, _) in enumerate(EXP_ENDPOINTS):
        t_ep = time.time()
        # Use exact '=' plus informative censored rows for ExpansionRx endpoints, prioritizing exact '='
        valid = ~np.isnan(exp_y_arr[:, j])
        idx_v = np.where(valid)[0]
        yj = exp_y_arr[idx_v, j]
        mj = exp_mod_arr[idx_v, j]
        # Downweight '<'/'>' boundary rows slightly (0.45) vs exact '=' (1.0)
        wj = np.where(mj == 0, 1.0, 0.45)

        oof_ep = np.zeros(len(idx_v), dtype=np.float64)
        pred_lgb = np.zeros(n_phare, dtype=np.float64)
        pred_cb = np.zeros(n_phare, dtype=np.float64)

        for fold, (tr_rel, va_rel) in enumerate(kf.split(idx_v)):
            tr_i, va_i = idx_v[tr_rel], idx_v[va_rel]
            m_lgb = lgb.LGBMRegressor(
                objective="regression_l1", n_estimators=850, learning_rate=0.032, num_leaves=31,
                min_child_samples=18, colsample_bytree=0.20, subsample=0.82, subsample_freq=1,
                reg_alpha=1.0, reg_lambda=3.0, random_state=42 + fold, n_jobs=6, verbose=-1,
            )
            m_lgb.fit(
                Xf_exp[tr_i], exp_y_arr[tr_i, j], sample_weight=wj[tr_rel],
                eval_set=[(Xf_exp[va_i], exp_y_arr[va_i, j])],
                callbacks=[lgb.early_stopping(55, verbose=False)],
            )
            p_va_l = m_lgb.predict(Xf_exp[va_i])
            p_ph_l = m_lgb.predict(Xf_ph)

            m_cb = CatBoostRegressor(
                loss_function="MAE", iterations=1100, learning_rate=0.04, depth=6,
                l2_leaf_reg=6.0, random_seed=42 + fold, thread_count=6, verbose=0,
            )
            m_cb.fit(
                Xd_exp[tr_i], exp_y_arr[tr_i, j], sample_weight=wj[tr_rel],
                eval_set=(Xd_exp[va_i], exp_y_arr[va_i, j]),
                early_stopping_rounds=65, verbose=False,
            )
            p_va_c = m_cb.predict(Xd_exp[va_i])
            p_ph_c = m_cb.predict(Xd_ph)

            oof_ep[va_rel] = 0.55 * p_va_l + 0.45 * p_va_c
            pred_lgb += p_ph_l / 5.0
            pred_cb += p_ph_c / 5.0

        ex_mask = mj == 0
        y_ex, p_ex = yj[ex_mask], oof_ep[ex_mask]
        rae = float(np.sum(np.abs(y_ex - p_ex)) / max(1e-9, np.sum(np.abs(y_ex - np.mean(y_ex)))))
        rho = float(spearmanr(y_ex, p_ex).statistic)
        X_exp_priors[:, j] = (0.55 * pred_lgb + 0.45 * pred_cb).astype(np.float32)
        X_exp_unc[:, j] = np.abs(pred_lgb - pred_cb).astype(np.float32)
        print(f"   [ExpansionRx · {col:30s}] n={len(idx_v):4d} (exact={int(ex_mask.sum()):4d}) | CV RAE={rae:.4f} | ρ={rho:.4f} ({time.time() - t_ep:.1f}s)")

    # Print zero-shot correlations of ExpansionRx priors with Phare Bio exact targets!
    print("\n   [Zero-Shot Correlation of ExpansionRx Transfer Priors on Phare Bio Train]:")
    for k, ph_ep in enumerate(["HLM_CLint", "MDCK-MDR1_Papp", "PPB_fu", "RPTEC_Cytotoxicity"]):
        mk = s1_v4["y_mod"][:, k] == 0
        corrs = [
            (EXP_ENDPOINTS[j][0], float(spearmanr(s1_v4["y_val"][mk, k], X_exp_priors[:n_tr][mk, j]).statistic))
            for j in range(len(EXP_ENDPOINTS))
        ]
        top3 = sorted(corrs, key=lambda x: abs(x[1]), reverse=True)[:3]
        print(f"      -> {ph_ep:18s}: " + ", ".join(f"{nm} ρ={r:+.3f}" for nm, r in top3))

    X_knn = compute_oof_tanimoto_kernel(s1_v4)
    print(f"\n   Computed Leak-Free Cross-Cluster Tanimoto Kernel Features: X_knn={X_knn.shape}")
    for k, ph_ep in enumerate(["HLM_CLint", "MDCK-MDR1_Papp", "PPB_fu", "RPTEC_Cytotoxicity"]):
        mk = s1_v4["y_mod"][:, k] == 0
        r_p6 = float(spearmanr(s1_v4["y_val"][mk, k], X_knn[:n_tr][mk, 7 + k]).statistic)
        print(f"      -> Cross-Cluster Tanimoto Kernel ({ph_ep:18s}): ρ={r_p6:+.4f}")

    np.savez_compressed(
        out_p,
        X_exp_priors=X_exp_priors,
        X_exp_unc=X_exp_unc,
        X_knn=X_knn,
    )
    print(f"\n✅✅ v5.5 Stage 1 SAVED -> {out_p} in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
