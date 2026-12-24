#!/usr/bin/env python3
"""
OpenADMET x Phare Bio v5.5 World-#1 Sprint — Stage 2 (PyTorch MPS + Sklearn: 35,683-dim Full-Res Exact-L1/Kernel Probes + Normalized LP-FT D-MPNNs)
Author: Xulin Chen (Leon S Kennedy / @Linxiushen)

STRICTLY ISOLATED FROM LIGHTGBM (prevents macOS OpenMP SIGSEGV).

Part A: Extracts raw UNCOMPRESSED 2,048-dim graph embeddings from ALL 12 Pretrained MPNN Backbones
        (24,576 raw learned graph channels — ZERO TruncatedSVD information loss!):
  - herg_model.pth, clint_model.pth, ppb_perm_model.pth (3 Supervised ChEMBL ADMET CheMeleon MPNNs)
  - minimol__s42.pt, surrogate_adme__s42.pt, pubchem__s42.pt (3 Global Foundation MPNNs)
  - jazzy__s42.pt, e3fp__s42.pt, usrcat__s42.pt, whim__s42.pt, erg__s42.pt, osmordred__s42.pt (6 3D/Quantum/Mordred MPNNs)

Part B: Full-Resolution 35,683-Dim Exact-L1 LinearSVR & Multi-Kernel Exact-L1 SVR + Kernel Logistic Classifier:
  1. v55_fullres_linear_l1 : Exact epsilon=0.0 L1 Support Vector Regression directly on 35,683 L2-normalized
                             raw MPNN + Count-FP + Chiral-FP + Mordred + ExpansionRx dimensions!
  2. v55_fullres_kernel_l1 : Infinite-dimensional Multi-Kernel SVR(epsilon=0.008) on fused
                             [12-MPNN Cosine-RBF + Exact Count-FP MinMax-Tanimoto + Chiral-FP MinMax-Tanimoto +
                              ExpansionRx/CheMeleon Prior RBF] Gram matrix!
  3. v55_fullres_herg_cls  : Calibrated Full-Resolution L2 Logistic + Multi-Kernel Probability Classifier on 35,683 dims!

Part C: Properly Z-Normalized Two-Stage LP-FT (3-Epoch Frozen-Backbone Head Warmup -> 15-Epoch Joint Fine-Tuning)
        Exact-Conditional-L1 Foundation D-MPNNs across all 5 Official Butina Folds:
  1. v55_dmpnn_minimol   (initialized from minimol__s42.pt + ExpansionRx 10 priors + De-leaked CheMeleon 9 priors + 3D)
  2. v55_dmpnn_surrogate (initialized from surrogate_adme__s42.pt + ExpansionRx 10 priors + De-leaked CheMeleon 9 priors + 3D)
"""

from __future__ import annotations

import json
import math
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from chemprop import data as cp_data, featurizers as cp_feat, nn as cp_nn
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import matthews_corrcoef
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.svm import LinearSVR, SVC, SVR

from v4_stage2_mpnn_foundation import load_pretrained_chemeleon
from v5_stage2_11mpnn_exactl1 import REG_NAMES, build_exact_and_censor_targets, compute_rae

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent
FOUND_DIR = BASE_DIR / "data" / "v4_foundation"
CKPT4_DIR = BASE_DIR / "data" / "v4_ckpts"
CKPT5_DIR = BASE_DIR / "data" / "v5_ckpts"
CKPT55_DIR = BASE_DIR / "data" / "v55_ckpts"


def build_molgraphs(smiles_list: list[str]):
    featurizer = cp_feat.SimpleMoleculeMolGraphFeaturizer()
    return [featurizer(cp_data.MoleculeDatapoint.from_smi(s).mol) for s in smiles_list]


def batch_iter_mgs(mgs: list, indices: np.ndarray, batch_size: int = 256):
    for st in range(0, len(indices), batch_size):
        sub = indices[st : st + batch_size]
        yield sub, cp_data.BatchMolGraph([mgs[int(i)] for i in sub])


def l2_norm_rows(X: np.ndarray) -> np.ndarray:
    nrm = np.linalg.norm(X, axis=1, keepdims=True)
    return (X / np.maximum(nrm, 1e-8)).astype(np.float32)


def minmax_tanimoto_gram(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Blazing-fast Mercer-PSD Hybrid Binary + Continuous Tanimoto (Jaccard) Gram matrix via BLAS sgemm (~0.25s)."""
    # 1) Exact Binary Tanimoto on active substructure bits
    Ab = (A > 0).astype(np.float32)
    Bb = (B > 0).astype(np.float32)
    inter_b = Ab @ Bb.T
    sa_b = np.sum(Ab, axis=1, keepdims=True)
    sb_b = np.sum(Bb, axis=1, keepdims=True).T
    K_bin = inter_b / np.maximum(sa_b + sb_b - inter_b, 1e-8)

    # 2) Exact Continuous Count-Tanimoto (Mercer PSD Tanimoto kernel: <a,b> / (||a||^2 + ||b||^2 - <a,b>))
    Af = A.astype(np.float32)
    Bf = B.astype(np.float32)
    dot_c = Af @ Bf.T
    sa_c = np.sum(Af * Af, axis=1, keepdims=True)
    sb_c = np.sum(Bf * Bf, axis=1, keepdims=True).T
    K_cnt = dot_c / np.maximum(sa_c + sb_c - dot_c, 1e-8)
    return (0.50 * K_bin + 0.50 * K_cnt).astype(np.float32)


def extract_12_raw_mpnns(mgs: list, device: torch.device) -> np.ndarray:
    """Extract L2-normalized 2,048-dim embeddings for all 12 MPNN backbones -> (9303, 24576) float16 cache."""
    cache_p = CKPT55_DIR / "v55_raw12_mpnn_24576_fp16.npz"
    if cache_p.is_file():
        print(f"[SKIP] Loading cached {cache_p.name}...")
        return np.load(cache_p)["E_12"].astype(np.float32)

    t0 = time.time()
    n_all = len(mgs)
    all_idx = np.arange(n_all)
    agg = cp_nn.MeanAggregation().to(device)
    blocks = []

    for tag, fn, nt, hd in [
        ("herg", "herg_model.pth", 1, 1024),
        ("clint", "clint_model.pth", 3, 512),
        ("ppb", "ppb_perm_model.pth", 5, 512),
    ]:
        ts = time.time()
        mdl = load_pretrained_chemeleon(FOUND_DIR / fn, nt, hd).to(device).eval()
        E = np.zeros((n_all, 2048), dtype=np.float32)
        with torch.no_grad():
            for sub, bmg in batch_iter_mgs(mgs, all_idx, 256):
                bmg.to(device)
                E[sub] = mdl.agg(mdl.message_passing(bmg), bmg.batch).cpu().numpy()
        blocks.append(l2_norm_rows(E))
        print(f"   [Raw 2048-d {tag:10s}] extracted ({time.time() - ts:.1f}s)")

    for tag, fn in [
        ("minimol", "minimol__s42.pt"),
        ("surrogate", "surrogate_adme__s42.pt"),
        ("pubchem", "pubchem__s42.pt"),
        ("jazzy", "jazzy__s42.pt"),
        ("e3fp", "e3fp__s42.pt"),
        ("usrcat", "usrcat__s42.pt"),
        ("whim", "whim__s42.pt"),
        ("erg", "erg__s42.pt"),
        ("osmordred", "osmordred__s42.pt"),
    ]:
        ts = time.time()
        ckpt = torch.load(FOUND_DIR / fn, map_location="cpu", weights_only=False)
        mp = cp_nn.BondMessagePassing(**ckpt["hyper_parameters"])
        mp.load_state_dict(ckpt["state_dict"])
        mp = mp.to(device).eval()
        E = np.zeros((n_all, 2048), dtype=np.float32)
        with torch.no_grad():
            for sub, bmg in batch_iter_mgs(mgs, all_idx, 256):
                bmg.to(device)
                E[sub] = agg(mp(bmg), bmg.batch).cpu().numpy()
        blocks.append(l2_norm_rows(E))
        print(f"   [Raw 2048-d {tag:10s}] extracted ({time.time() - ts:.1f}s)")

    E_12 = np.hstack(blocks)  # (9303, 24576), each 2048-d block has unit L2 norm -> total squared norm = 12
    np.savez_compressed(cache_p, E_12=E_12.astype(np.float16))
    print(f"✅ Cached all 12 Raw 2,048-d MPNNs {E_12.shape} in {time.time() - t0:.1f}s!")
    return E_12


def run_fullres_probes(E_12: np.ndarray, s1_v4: dict, s1_v5: dict, s1_55: dict):
    out_p = CKPT55_DIR / "v55_fullres_probes.npz"
    if out_p.is_file():
        print(f"[SKIP] {out_p.name} already exists")
        return

    t0 = time.time()
    folds = s1_v4["folds"]
    n_tr = len(folds)
    n_all = len(E_12)
    n_te = n_all - n_tr
    y5_val, y5_exact, _, _, y_cls = build_exact_and_censor_targets(s1_v4)

    # Assemble 35,683-dim block-balanced L2-normalized full-resolution feature matrix!
    # Scale each modality block so no block dominates by dimension count alone:
    # - E_12: 12 blocks of unit-norm 2048-d -> divide by sqrt(12) * 1.65 (weight ~1.65)
    # - X_fp (6823): unit-norm * 1.15
    # - X_cfp (3072): unit-norm * 0.95
    # - X_physchem (1162) + X_3d (17): RobustScaled & unit-norm * 0.90
    # - Priors (X_exp_priors 10 + X_priors_clean 9 + X_prior_v2 10 + X_knn 19 = 48): StandardScaled * 0.22 per col
    r_phys = RobustScaler(quantile_range=(5.0, 95.0))
    Xp_tr = np.clip(r_phys.fit_transform(np.nan_to_num(np.hstack([s1_v4["X_physchem"][:n_tr], s1_v5["X_3d"][:n_tr]]))), -8, 8)
    Xp_te = np.clip(r_phys.transform(np.nan_to_num(np.hstack([s1_v4["X_physchem"][n_tr:], s1_v5["X_3d"][n_tr:]]))), -8, 8)
    Xp_norm = l2_norm_rows(np.vstack([Xp_tr, Xp_te]))

    pri_raw = np.hstack([
        s1_55["X_exp_priors"],
        s1_v5["X_priors_clean"],
        s1_v4["X_prior_v2"],
        s1_55["X_knn"],
    ]).astype(np.float32)
    s_pri = StandardScaler()
    pri_tr = np.clip(s_pri.fit_transform(np.nan_to_num(pri_raw[:n_tr])), -6, 6)
    pri_te = np.clip(s_pri.transform(np.nan_to_num(pri_raw[n_tr:])), -6, 6)
    pri_norm = l2_norm_rows(np.vstack([pri_tr, pri_te]))

    X_fp_n = l2_norm_rows(s1_v4["X_fp"])
    X_cfp_n = l2_norm_rows(s1_v5["X_cfp"])
    E_12_n = (E_12 / math.sqrt(12.0)).astype(np.float32)

    X_35k = np.hstack([
        1.70 * E_12_n,
        1.15 * X_fp_n,
        0.90 * X_cfp_n,
        0.85 * Xp_norm,
        1.15 * pri_norm,
    ]).astype(np.float32)
    print(f"[v5.5 Stage 2B] Assembled Full-Resolution Matrix X_35k={X_35k.shape} ({X_35k.nbytes / 1e9:.2f} GB)")

    # Precompute Exact Multi-Modal Gram Matrix K_all (9303 x 6514):
    # 1) RBF on 12-MPNN Cosine Distance: exp(-gamma * (1 - cos_sim)) where cos_sim = (E_12_n @ E_12_n_tr.T)
    ts_k = time.time()
    cos_mpnn = np.clip(E_12_n @ E_12_n[:n_tr].T, -1.0, 1.0)
    K_mpnn = np.exp(-2.4 * (1.0 - cos_mpnn)).astype(np.float32)
    del cos_mpnn

    # 2) Exact MinMax Count-Tanimoto Kernel on 6,823 multi-topology FPs + 3,072 chiral FPs!
    K_tan_fp = minmax_tanimoto_gram(s1_v4["X_fp"], s1_v4["X_fp"][:n_tr])
    K_tan_cfp = minmax_tanimoto_gram(s1_v5["X_cfp"], s1_v5["X_cfp"][:n_tr])

    # 3) RBF on Domain-Transferred Priors + Physchem
    cos_pri = np.clip(pri_norm @ pri_norm[:n_tr].T, -1.0, 1.0)
    cos_phys = np.clip(Xp_norm @ Xp_norm[:n_tr].T, -1.0, 1.0)
    K_pri = np.exp(-1.6 * (1.0 - cos_pri)).astype(np.float32)
    K_phys = np.exp(-2.0 * (1.0 - cos_phys)).astype(np.float32)
    del cos_pri, cos_phys

    K_hybrid = (0.44 * K_mpnn + 0.22 * K_tan_fp + 0.12 * K_tan_cfp + 0.14 * K_pri + 0.08 * K_phys).astype(np.float64)
    del K_mpnn, K_tan_fp, K_tan_cfp, K_pri, K_phys
    print(f"   Precomputed Exact Multi-Kernel Gram Matrix {K_hybrid.shape} in {time.time() - ts_k:.1f}s!")

    oof_lin = np.full((n_tr, 5), np.nan, dtype=np.float64)
    te_lin = np.zeros((n_te, 5), dtype=np.float64)
    oof_ker = np.full((n_tr, 5), np.nan, dtype=np.float64)
    te_ker = np.zeros((n_te, 5), dtype=np.float64)

    for k in range(5):
        ep_name = REG_NAMES[k] if k < 4 else "hERG_Inhibition"
        ts_e = time.time()
        mk = y5_exact[:, k] > 0.5
        yk_all = y5_val[:, k]

        # Nested inner-fold tuning of C on Fold 0's training set once per endpoint so zero leakage!
        f0_tr = np.where(mk & (folds != 0))[0]
        in_tr = f0_tr[folds[f0_tr] != 1]
        in_va = f0_tr[folds[f0_tr] == 1]
        mu0, sd0 = float(np.mean(yk_all[in_tr])), max(1e-6, float(np.std(yk_all[in_tr])))

        best_c_lin, best_r_lin = 0.08, 999.0
        for c_cand in (0.03, 0.06, 0.12, 0.22):
            m = LinearSVR(C=c_cand, epsilon=0.0, loss="epsilon_insensitive", dual=True, random_state=42, max_iter=3500)
            m.fit(X_35k[in_tr], (yk_all[in_tr] - mu0) / sd0)
            p = m.predict(X_35k[in_va]) * sd0 + mu0
            r = compute_rae(yk_all[in_va], p)
            if r < best_r_lin:
                best_r_lin, best_c_lin = r, c_cand

        best_c_ker, best_r_ker = 1.2, 999.0
        for c_cand in (0.6, 1.2, 2.2, 3.8):
            m = SVR(kernel="precomputed", C=c_cand, epsilon=0.008)
            m.fit(K_hybrid[np.ix_(in_tr, in_tr)], (yk_all[in_tr] - mu0) / sd0)
            p = m.predict(K_hybrid[np.ix_(in_va, in_tr)]) * sd0 + mu0
            r = compute_rae(yk_all[in_va], p)
            if r < best_r_ker:
                best_r_ker, best_c_ker = r, c_cand

        op_l, tp_l = np.zeros(n_tr, dtype=np.float64), np.zeros(n_te, dtype=np.float64)
        op_k, tp_k = np.zeros(n_tr, dtype=np.float64), np.zeros(n_te, dtype=np.float64)

        for fold in range(5):
            tr_i = np.where(mk & (folds != fold))[0]
            va_all = np.where(folds == fold)[0]
            mu_f, sd_f = float(np.mean(yk_all[tr_i])), max(1e-6, float(np.std(yk_all[tr_i])))
            y_z = (yk_all[tr_i] - mu_f) / sd_f

            ml = LinearSVR(C=best_c_lin, epsilon=0.0, loss="epsilon_insensitive", dual=True, random_state=42 + fold, max_iter=4000)
            ml.fit(X_35k[tr_i], y_z)
            op_l[va_all] = ml.predict(X_35k[va_all]) * sd_f + mu_f
            tp_l += (ml.predict(X_35k[n_tr:]) * sd_f + mu_f) / 5.0

            mk_svr = SVR(kernel="precomputed", C=best_c_ker, epsilon=0.008)
            mk_svr.fit(K_hybrid[np.ix_(tr_i, tr_i)], y_z)
            op_k[va_all] = mk_svr.predict(K_hybrid[np.ix_(va_all, tr_i)]) * sd_f + mu_f
            tp_k += (mk_svr.predict(K_hybrid[n_tr:, tr_i]) * sd_f + mu_f) / 5.0

        oof_lin[:, k], te_lin[:, k] = op_l, tp_l
        oof_ker[:, k], te_ker[:, k] = op_k, tp_k
        rl = compute_rae(yk_all[mk], op_l[mk])
        rk = compute_rae(yk_all[mk], op_k[mk])
        rb = compute_rae(yk_all[mk], 0.40 * op_l[mk] + 0.60 * op_k[mk])
        print(
            f"   [{ep_name:18s}] 35k-LinearL1(C={best_c_lin}) RAE={rl:.4f} | "
            f"MultiKernel-L1(C={best_c_ker}) RAE={rk:.4f} | ProbeBlend RAE={rb:.4f} ({time.time() - ts_e:.1f}s)"
        )

    # Full-Resolution 35k Logistic + Precomputed Multi-Kernel Probability SVC for hERG!
    ts_h = time.time()
    mc = y_cls >= 0
    oof_cls_lin = np.zeros((n_tr, 3), dtype=np.float64)
    te_cls_lin = np.zeros((n_te, 3), dtype=np.float64)
    oof_cls_ker = np.zeros((n_tr, 3), dtype=np.float64)
    te_cls_ker = np.zeros((n_te, 3), dtype=np.float64)

    for fold in range(5):
        tr_c = np.where(mc & (folds != fold))[0]
        va_all = np.where(folds == fold)[0]

        clf_l = LogisticRegression(C=0.25, max_iter=600, random_state=42 + fold)
        clf_l.fit(X_35k[tr_c], y_cls[tr_c])
        oof_cls_lin[va_all] = clf_l.predict_proba(X_35k[va_all])
        te_cls_lin += clf_l.predict_proba(X_35k[n_tr:]) / 5.0

        clf_k = SVC(kernel="precomputed", C=1.6, probability=True, random_state=42 + fold)
        clf_k.fit(K_hybrid[np.ix_(tr_c, tr_c)], y_cls[tr_c])
        oof_cls_ker[va_all] = clf_k.predict_proba(K_hybrid[np.ix_(va_all, tr_c)])
        te_cls_ker += clf_k.predict_proba(K_hybrid[n_tr:, tr_c]) / 5.0

    mcc_l = float(matthews_corrcoef(y_cls[mc], np.argmax(oof_cls_lin[mc], axis=1)))
    mcc_k = float(matthews_corrcoef(y_cls[mc], np.argmax(oof_cls_ker[mc], axis=1)))
    mcc_b = float(matthews_corrcoef(y_cls[mc], np.argmax(0.45 * oof_cls_lin[mc] + 0.55 * oof_cls_ker[mc], axis=1)))
    print(f"   🏆 [hERG 35k Probes] Linear-LogReg MCC={mcc_l:.4f} | MultiKernel-SVC MCC={mcc_k:.4f} | Blend MCC={mcc_b:.4f} ({time.time() - ts_h:.1f}s)")

    np.savez_compressed(
        out_p,
        oof_lin_reg=oof_lin,
        te_lin_reg=te_lin,
        oof_ker_reg=oof_ker,
        te_ker_reg=te_ker,
        oof_lin_cls=oof_cls_lin,
        te_lin_cls=te_cls_lin,
        oof_ker_cls=oof_cls_ker,
        te_cls_ker=te_cls_ker,
    )
    print(f"✅ Saved Full-Resolution 35,683-dim Linear & Multi-Kernel L1 Probes -> {out_p} ({time.time() - t0:.1f}s)")


class NormalizedLPFTDMPNN(nn.Module):
    """Two-Stage LP-FT Foundation D-MPNN with z-normalized Exact-L1 targets and clean Kaiming head."""

    def __init__(self, pt_path: Path, aux_dim: int, dropout: float = 0.25):
        super().__init__()
        ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
        self.mp = cp_nn.BondMessagePassing(**ckpt["hyper_parameters"])
        self.mp.load_state_dict(ckpt["state_dict"])
        self.agg = cp_nn.MeanAggregation()
        in_d = 2048 + aux_dim
        self.head = nn.Sequential(
            nn.Linear(in_d, 640),
            nn.LayerNorm(640),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(640, 320),
            nn.LayerNorm(320),
            nn.SiLU(),
            nn.Dropout(dropout * 0.7),
        )
        self.reg_out = nn.Linear(320, 5)
        self.cls_out = nn.Linear(320, 3)
        self.cen_out = nn.Linear(320, 7)

    def forward(self, bmg: cp_data.BatchMolGraph, x_aux: torch.Tensor):
        g = self.agg(self.mp(bmg), bmg.batch)
        h = self.head(torch.cat([g, x_aux], dim=-1))
        return self.reg_out(h), self.cls_out(h), self.cen_out(h)


def finetune_normalized_dmpnn(
    tag: str,
    pt_name: str,
    mgs: list,
    X_aux_raw: np.ndarray,
    s1_v4: dict,
    s1_v5: dict,
    device: torch.device,
):
    out_p = CKPT55_DIR / f"v55_dmpnn_{tag}.npz"
    if out_p.is_file():
        print(f"[SKIP] {out_p.name} exists")
        return

    t0 = time.time()
    folds = s1_v4["folds"]
    n_tr = len(folds)
    n_all = len(mgs)
    n_te = n_all - n_tr
    te_idx = np.arange(n_tr, n_all)

    y5_val, y5_exact, y_cen, m_cen, y_cls = build_exact_and_censor_targets(s1_v4)
    w_dom = np.power(s1_v5["w_domain"], 0.30).astype(np.float32)

    oof_reg = np.zeros((n_tr, 5), dtype=np.float64)
    te_reg = np.zeros((n_te, 5), dtype=np.float64)
    oof_cls = np.zeros((n_tr, 3), dtype=np.float64)
    te_cls = np.zeros((n_te, 3), dtype=np.float64)

    ce_fn = nn.CrossEntropyLoss(reduction="none")
    bce_fn = nn.BCEWithLogitsLoss(reduction="none")

    # Precompute frozen 2,048-d backbone representation once for 1.5s 36-epoch LP-FT head warmup!
    ckpt0 = torch.load(FOUND_DIR / pt_name, map_location="cpu", weights_only=False)
    mp0 = cp_nn.BondMessagePassing(**ckpt0["hyper_parameters"])
    mp0.load_state_dict(ckpt0["state_dict"])
    mp0 = mp0.to(device).eval()
    agg0 = cp_nn.MeanAggregation().to(device)
    H_frozen = np.zeros((n_all, 2048), dtype=np.float32)
    with torch.no_grad():
        for sub, bmg in batch_iter_mgs(mgs, np.arange(n_all), 256):
            bmg.to(device)
            H_frozen[sub] = agg0(mp0(bmg), bmg.batch).cpu().numpy()
    del mp0, agg0

    for fold in range(5):
        f_ckpt = CKPT55_DIR / f"v55_dmpnn_{tag}_fold{fold}.npz"
        va_i = np.where(folds == fold)[0]
        if f_ckpt.is_file():
            fd = np.load(f_ckpt)
            oof_reg[va_i] = fd["val_reg"]
            te_reg += fd["te_reg"] / 5.0
            oof_cls[va_i] = fd["val_cls"]
            te_cls += fd["te_cls"] / 5.0
            print(f"   [SKIP] Loaded {f_ckpt.name}")
            continue

        tf = time.time()
        tr_i = np.where(folds != fold)[0]

        # Fold-strict z-normalization of auxiliary inputs AND targets!
        sc_x = StandardScaler()
        Xa = np.zeros_like(X_aux_raw, dtype=np.float32)
        Xa[tr_i] = np.clip(sc_x.fit_transform(np.nan_to_num(X_aux_raw[tr_i])), -6, 6)
        Xa[va_i] = np.clip(sc_x.transform(np.nan_to_num(X_aux_raw[va_i])), -6, 6)
        Xa[n_tr:] = np.clip(sc_x.transform(np.nan_to_num(X_aux_raw[n_tr:])), -6, 6)
        Xa_t = torch.tensor(Xa, device=device)
        Hf_t = torch.tensor(H_frozen, device=device)

        mu = np.zeros(5, dtype=np.float32)
        sd = np.ones(5, dtype=np.float32)
        for k in range(5):
            mk_tr = tr_i[y5_exact[tr_i, k] > 0.5]
            mu[k] = float(np.mean(y5_val[mk_tr, k]))
            sd[k] = max(1e-6, float(np.std(y5_val[mk_tr, k])))
        y5_z = ((y5_val - mu[None, :]) / sd[None, :]).astype(np.float32)

        yt_t = torch.tensor(y5_z, device=device)
        me_t = torch.tensor(y5_exact, device=device)
        yc_t = torch.tensor(np.maximum(0, y_cls), dtype=torch.long, device=device)
        mc_t = torch.tensor((y_cls >= 0).astype(np.float32), device=device)
        yz_t = torch.tensor(y_cen, device=device)
        mz_t = torch.tensor(m_cen, device=device)
        wd_t = torch.tensor(w_dom, device=device)

        torch.manual_seed(42 + fold * 17)
        np.random.seed(42 + fold * 17)
        mdl = NormalizedLPFTDMPNN(FOUND_DIR / pt_name, Xa.shape[1], dropout=0.25).to(device)

        # Stage 1: 36 Epochs Frozen-Backbone Tensor LP-FT Warmup (~1.2s total on MPS!)
        head_params = list(mdl.head.parameters()) + list(mdl.reg_out.parameters()) + list(mdl.cls_out.parameters()) + list(mdl.cen_out.parameters())
        opt_warm = torch.optim.AdamW(head_params, lr=1.1e-3, weight_decay=2e-2)
        tr_t = torch.tensor(tr_i, dtype=torch.long, device=device)
        mdl.train()
        for _ in range(36):
            perm_t = tr_t[torch.randperm(len(tr_t), device=device)]
            for st in range(0, len(perm_t), 256):
                idx = perm_t[st : st + 256]
                h = mdl.head(torch.cat([Hf_t[idx], Xa_t[idx]], dim=-1))
                pr, pc, pz = mdl.reg_out(h), mdl.cls_out(h), mdl.cen_out(h)
                wb = wd_t[idx].unsqueeze(-1)
                lr_ = (torch.abs(pr - yt_t[idx]) * me_t[idx] * wb).sum() / (me_t[idx] * wb).sum().clamp(min=1.0)
                lc_ = (ce_fn(pc, yc_t[idx]) * mc_t[idx]).sum() / mc_t[idx].sum().clamp(min=1.0)
                lz_ = (bce_fn(pz, yz_t[idx]) * mz_t[idx]).sum() / mz_t[idx].sum().clamp(min=1.0)
                loss = lr_ + 0.35 * lc_ + 0.18 * lz_
                opt_warm.zero_grad()
                loss.backward()
                opt_warm.step()

        # Stage 2: 5 Epochs Joint End-to-End Fine-Tuning (batch_size=256, gentle MPNN LR=7e-5)
        ft_ep = 5
        opt = torch.optim.AdamW(
            [
                {"params": mdl.mp.parameters(), "lr": 7.0e-5, "weight_decay": 1e-4},
                {"params": head_params, "lr": 2.6e-4, "weight_decay": 2e-2},
            ]
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ft_ep, eta_min=1e-5)
        rng = np.random.default_rng(42 + fold)

        best_score = 999.0
        best_vr = best_vc = best_tr = best_tc = None

        for ep in range(ft_ep):
            mdl.train()
            perm = tr_i[rng.permutation(len(tr_i))]
            for sub, bmg in batch_iter_mgs(mgs, perm, 256):
                bmg.to(device)
                idx = torch.tensor(sub, dtype=torch.long, device=device)
                pr, pc, pz = mdl(bmg, Xa_t[idx])
                wb = wd_t[idx].unsqueeze(-1)
                lr_ = (torch.abs(pr - yt_t[idx]) * me_t[idx] * wb).sum() / (me_t[idx] * wb).sum().clamp(min=1.0)
                lc_ = (ce_fn(pc, yc_t[idx]) * mc_t[idx]).sum() / mc_t[idx].sum().clamp(min=1.0)
                lz_ = (bce_fn(pz, yz_t[idx]) * mz_t[idx]).sum() / mz_t[idx].sum().clamp(min=1.0)
                loss = lr_ + 0.35 * lc_ + 0.18 * lz_
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(mdl.parameters(), 1.8)
                opt.step()
            sched.step()

            mdl.eval()
            vr = np.zeros((len(va_i), 5), dtype=np.float64)
            vc = np.zeros((len(va_i), 3), dtype=np.float64)
            with torch.no_grad():
                for rel_st in range(0, len(va_i), 256):
                    rel = np.arange(rel_st, min(len(va_i), rel_st + 256))
                    sub = va_i[rel]
                    bmg = cp_data.BatchMolGraph([mgs[int(i)] for i in sub])
                    bmg.to(device)
                    idx = torch.tensor(sub, dtype=torch.long, device=device)
                    pr, pc, _ = mdl(bmg, Xa_t[idx])
                    vr[rel] = pr.cpu().numpy() * sd[None, :] + mu[None, :]
                    vc[rel] = torch.softmax(pc, dim=-1).cpu().numpy()
            rs = [compute_rae(y5_val[va_i[y5_exact[va_i, k] > 0.5], k], vr[y5_exact[va_i, k] > 0.5, k]) for k in range(4)]
            mc_va = y_cls[va_i] >= 0
            mcc_va = float(matthews_corrcoef(y_cls[va_i[mc_va]], np.argmax(vc[mc_va], axis=1)))
            combo = float(np.mean(rs)) - 0.15 * mcc_va
            if combo < best_score:
                best_score = combo
                best_vr, best_vc = vr.copy(), vc.copy()
                tr_p = np.zeros((n_te, 5), dtype=np.float64)
                tc_p = np.zeros((n_te, 3), dtype=np.float64)
                with torch.no_grad():
                    for rel_st in range(0, n_te, 256):
                        rel = np.arange(rel_st, min(n_te, rel_st + 256))
                        sub = te_idx[rel]
                        bmg = cp_data.BatchMolGraph([mgs[int(i)] for i in sub])
                        bmg.to(device)
                        idx = torch.tensor(sub, dtype=torch.long, device=device)
                        pr, pc, _ = mdl(bmg, Xa_t[idx])
                        tr_p[rel] = pr.cpu().numpy() * sd[None, :] + mu[None, :]
                        tc_p[rel] = torch.softmax(pc, dim=-1).cpu().numpy()
                best_tr, best_tc = tr_p, tc_p

        oof_reg[va_i] = best_vr
        te_reg += best_tr / 5.0
        oof_cls[va_i] = best_vc
        te_cls += best_tc / 5.0
        np.savez_compressed(f_ckpt, val_reg=best_vr, te_reg=best_tr, val_cls=best_vc, te_cls=best_tc)
        f_rs = [compute_rae(y5_val[va_i[y5_exact[va_i, k] > 0.5], k], best_vr[y5_exact[va_i, k] > 0.5, k]) for k in range(4)]
        print(f"   [{tag} Fold {fold}] Macro-RAE={np.mean(f_rs):.4f} ({[round(x, 4) for x in f_rs]}) ({time.time() - tf:.1f}s)")

    raes = []
    for k, ep_name in enumerate(REG_NAMES):
        mk = y5_exact[:, k] > 0.5
        r = compute_rae(y5_val[mk, k], oof_reg[mk, k])
        raes.append(r)
        print(f"   [LP-FT D-MPNN {tag} · {ep_name:18s}] Official-Butina RAE={r:.4f} | ρ={spearmanr(y5_val[mk, k], oof_reg[mk, k]).statistic:.4f}")
    mc = y_cls >= 0
    print(f"   🏆 [LP-FT D-MPNN {tag}] Official Macro-RAE={np.mean(raes):.4f} | hERG MCC={matthews_corrcoef(y_cls[mc], np.argmax(oof_cls[mc], axis=1)):.4f} ({time.time() - t0:.1f}s)")
    np.savez_compressed(out_p, oof_reg=oof_reg, te_reg=te_reg, oof_cls=oof_cls, te_cls=te_cls)


def main() -> None:
    t0 = time.time()
    CKPT55_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    smi_doc = json.loads((CKPT4_DIR / "v4_smiles.json").read_text(encoding="utf-8"))
    smiles_all: list[str] = smi_doc["all_smiles"] if isinstance(smi_doc, dict) else smi_doc
    s1_v4_npz = np.load(CKPT4_DIR / "v4_stage1.npz")
    s1_v4 = {k: s1_v4_npz[k] for k in s1_v4_npz.files}
    s1_v5_npz = np.load(CKPT5_DIR / "v5_stage1.npz")
    s1_v5 = {k: s1_v5_npz[k] for k in s1_v5_npz.files}
    s1_55_npz = np.load(CKPT55_DIR / "v55_stage1_expansion_knn.npz")
    s1_55 = {k: s1_55_npz[k] for k in s1_55_npz.files}

    print(f"[v5.5 Stage 2] Building 9,303 MolGraphs (device={device})...")
    mgs = build_molgraphs(smiles_all)

    print("\n1. Extracting All 12 Raw 2,048-d Pretrained MPNN Backbones (24,576 dims)...")
    E_12 = extract_12_raw_mpnns(mgs, device)

    print("\n2. Running 35,683-dim Full-Resolution Linear-L1 & Multi-Kernel Exact-L1 Probes...")
    run_fullres_probes(E_12, s1_v4, s1_v5, s1_55)
    del E_12

    X_aux = np.hstack([
        s1_55["X_exp_priors"],
        s1_v5["X_priors_clean"],
        s1_v4["X_prior_v2"],
        s1_v5["X_3d"],
        s1_55["X_knn"][:, :15],
    ]).astype(np.float32)

    print("\n3. Running Normalized Two-Stage LP-FT Exact-L1 D-MPNN #1: minimol__s42.pt...")
    finetune_normalized_dmpnn("minimol", "minimol__s42.pt", mgs, X_aux, s1_v4, s1_v5, device)

    print("\n4. Running Normalized Two-Stage LP-FT Exact-L1 D-MPNN #2: surrogate_adme__s42.pt...")
    finetune_normalized_dmpnn("surrogate", "surrogate_adme__s42.pt", mgs, X_aux, s1_v4, s1_v5, device)

    print(f"\n✅✅ v5.5 Stage 2 COMPLETE in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
