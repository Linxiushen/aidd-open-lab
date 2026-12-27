#!/usr/bin/env python3
"""
OpenADMET x Phare Bio v6.0 World-Top-5 Sprint — Stage 2 (PyTorch MPS + Sklearn: 18 Foundation MPNNs + MoLFormer/BPE + 48,790-Dim Multi-Kernel/Hill-Logit L1 Probes + CYP7 LP-FT D-MPNN)
Author: Xulin Chen (Leon S Kennedy / @Linxiushen)

STRICTLY ISOLATED FROM LIGHTGBM (prevents macOS OpenMP SIGSEGV).

1. Extracts 6 NEW Official OpenADMET Supervised MPNNs (cyp7_v2, ht2b_v1, ahr_v1, pxr_v1, logd_mini, mpbp_mini):
   - 14 zero-shot biological assay predictions (7 Human CYP450 isoforms, 3 5-HT2B cardiotoxicity tasks, AhR, PXR, MiniMol-LogD, MiniMol-MPBP)
   - 6 x 2,048 = 12,288 raw L2-normalized graph channels + 6 x 64-d SVDs (bringing our MPNN fleet to 18 Backbones = 36,864 raw dims!).
2. Extracts Rotary-Attention Molecular Transformer embeddings (`ibm-research/MoLFormer-XL-both-10pct`, fallback `seyonec/PubChem10M_SMILES_BPE_450k`).
3. Trains 48,790-Dim Uncompressed Full-Resolution Linear-L1 & Mercer Multi-Kernel L1 SVRs + Multi-Kernel SVC
   + Dedicated Hill-Logit Dose-Response (`z = ln(p/(1-p)) -> 100 * sigmoid(z)`) Multi-Kernel L1 SVR for RPTEC_Cytotoxicity!
4. Trains 5-Seed 18-MPNN + 26-Megapool-Tox/pKa/306k-hERG Dual-Space (Linear + Hill-Logit) Gated Residual GraphNet (`v6_18mpnn_tox_net`).
5. Fine-Tunes Two-Stage LP-FT Human CYP450-7 Specialist D-MPNN (`cyp7_v2.pth`) across all 5 Official Butina Folds!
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
from chemprop import data as cp_data, featurizers as cp_feat, models as cp_models, nn as cp_nn
from scipy.stats import spearmanr
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import matthews_corrcoef
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.svm import LinearSVR, SVC, SVR
from transformers import AutoModel, AutoTokenizer

from v5_stage2_11mpnn_exactl1 import REG_NAMES, build_exact_and_censor_targets, compute_rae
from v55_stage2_fullres_mpnn_and_dmpnn import batch_iter_mgs, build_molgraphs, l2_norm_rows, minmax_tanimoto_gram

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent
M6_DIR = BASE_DIR / "data" / "v6_megapool" / "models"
CK4_DIR = BASE_DIR / "data" / "v4_ckpts"
CK5_DIR = BASE_DIR / "data" / "v5_ckpts"
CK55_DIR = BASE_DIR / "data" / "v55_ckpts"
CK6_DIR = BASE_DIR / "data" / "v6_ckpts"


def hill_logit_fwd(y_pct: np.ndarray) -> np.ndarray:
    p = np.clip(y_pct / 100.0, 0.0025, 0.9925)
    return np.log(p / (1.0 - p))


def hill_logit_inv(z: np.ndarray) -> np.ndarray:
    return 100.0 / (1.0 + np.exp(-np.clip(z, -12.0, 12.0)))


def load_openadmet_v6_mpnn(pth_path: Path, js_path: Path) -> cp_models.MPNN:
    sd_raw = torch.load(pth_path, map_location="cpu", weights_only=False)
    js = json.loads(js_path.read_text(encoding="utf-8"))
    sd = {k: v for k, v in sd_raw.items() if not k.startswith("metrics.") and "criterion" not in k}
    d_h, d_wi = sd["message_passing.W_i.weight"].shape
    _, d_wo = sd["message_passing.W_o.weight"].shape
    d_v = d_wo - d_h
    d_e = d_wi - d_v
    has_bias = "message_passing.W_i.bias" in sd
    depth = int(js.get("depth", 6 if js.get("from_foundation") == "chemeleon" else 3))
    lin_keys = sorted([k for k in sd if k.startswith("predictor.ffn.") and k.endswith(".weight")])
    n_tasks = sd[lin_keys[-1]].shape[0]
    hdim = sd[lin_keys[0]].shape[0]
    n_layers = len(lin_keys) - 1
    mp = cp_nn.BondMessagePassing(d_v=d_v, d_e=d_e, d_h=d_h, depth=depth, activation="RELU", bias=has_bias)
    if "predictor.output_transform.mean" in sd:
        mean = sd["predictor.output_transform.mean"].numpy().ravel()
        scale = sd["predictor.output_transform.scale"].numpy().ravel()
        ot = cp_nn.UnscaleTransform.from_standard_scaler(type("S", (), {"mean_": mean, "scale_": scale})())
    else:
        ot = None
    ffn = cp_nn.RegressionFFN(n_tasks=n_tasks, input_dim=d_h, hidden_dim=hdim, n_layers=n_layers, output_transform=ot)
    mpnn = cp_models.MPNN(mp, cp_nn.MeanAggregation(), ffn)
    mpnn.load_state_dict(sd, strict=False)
    mpnn.eval()
    return mpnn


def extract_new6_openadmet_and_molformer(mgs: list, smiles_list: list[str], device: torch.device):
    svd_p = CK6_DIR / "v6_stage2_new6oa_and_lm.npz"
    raw_p = CK6_DIR / "v6_raw6_oa_12288_fp16.npz"
    if svd_p.is_file() and raw_p.is_file():
        print(f"[SKIP] Loading cached {svd_p.name} & {raw_p.name}...")
        d = np.load(svd_p)
        return {k: d[k] for k in d.files}, np.load(raw_p)["E_oa6"].astype(np.float32)

    t0 = time.time()
    n_all = len(mgs)
    all_idx = np.arange(n_all)
    preds_list = []
    raw_blocks = []
    res = {}

    for tag in ("cyp7_v2", "ht2b_v1", "ahr_v1", "pxr_v1", "logd_mini", "mpbp_mini"):
        ts = time.time()
        mdl = load_openadmet_v6_mpnn(M6_DIR / f"{tag}.pth", M6_DIR / f"{tag}.json").to(device)
        nt = mdl.predictor.n_tasks
        P = np.zeros((n_all, nt), dtype=np.float32)
        E = np.zeros((n_all, 2048), dtype=np.float32)
        with torch.no_grad():
            for sub, bmg in batch_iter_mgs(mgs, all_idx, 256):
                bmg.to(device)
                h = mdl.agg(mdl.message_passing(bmg), bmg.batch)
                E[sub] = h.cpu().numpy()
                P[sub] = mdl.predictor(h).cpu().numpy()
        preds_list.append(P)
        E_n = l2_norm_rows(E)
        raw_blocks.append(E_n)
        res[f"emb_{tag}_64"] = TruncatedSVD(n_components=64, random_state=42).fit_transform(E_n).astype(np.float32)
        print(f"   [OpenADMET {tag:10s}] tasks={nt}, 2048-d + 64-d SVD ({time.time() - ts:.1f}s)")
        del mdl

    res["X_oa6_preds"] = np.hstack(preds_list).astype(np.float32)  # (9303, 14)

    # Extract Pretrained Chemical Language Foundation Model (MoLFormer-XL -> fallback PubChem10M-BPE)
    ts_lm = time.time()
    E_lm = None
    for lm_id, trust_rc in [
        ("ibm-research/MoLFormer-XL-both-10pct", True),
        ("seyonec/PubChem10M_SMILES_BPE_450k", False),
    ]:
        try:
            print(f"   Loading Chemical Language Foundation Model: {lm_id}...")
            tok = AutoTokenizer.from_pretrained(lm_id, trust_remote_code=trust_rc)
            # Run MoLFormer on CPU if custom rotary op dislikes MPS, otherwise MPS
            lm_dev = torch.device("cpu") if trust_rc else device
            mdl_lm = AutoModel.from_pretrained(lm_id, trust_remote_code=trust_rc).to(lm_dev).eval()
            embs = []
            with torch.no_grad():
                for st in range(0, len(smiles_list), 128):
                    batch = smiles_list[st : st + 128]
                    enc = tok(batch, padding=True, truncation=True, max_length=160, return_tensors="pt").to(lm_dev)
                    out = mdl_lm(**enc)
                    if hasattr(out, "last_hidden_state") and out.last_hidden_state is not None:
                        hs = out.last_hidden_state
                        msk = enc["attention_mask"].unsqueeze(-1).float()
                        pooled = (hs * msk).sum(dim=1) / msk.sum(dim=1).clamp(min=1.0)
                    else:
                        pooled = out.pooler_output
                    embs.append(pooled.cpu().numpy().astype(np.float32))
            E_lm = l2_norm_rows(np.vstack(embs))
            print(f"   [LM {lm_id}] extracted {E_lm.shape} in {time.time() - ts_lm:.1f}s!")
            break
        except Exception as e:
            print(f"   [LM {lm_id} fallback] {e}")

    if E_lm is None:
        E_lm = np.zeros((n_all, 64), dtype=np.float32)
    res["E_lm_raw"] = E_lm
    res["emb_lm_64"] = TruncatedSVD(n_components=min(64, E_lm.shape[1]), random_state=42).fit_transform(E_lm).astype(np.float32)

    E_oa6 = np.hstack(raw_blocks)  # (9303, 12288)
    np.savez_compressed(svd_p, **res)
    np.savez_compressed(raw_p, E_oa6=E_oa6.astype(np.float16))
    print(f"✅ Saved 6 new OpenADMET MPNNs + LM in {time.time() - t0:.1f}s!")
    return res, E_oa6


def run_49k_fullres_and_hill_probes(E_oa6: np.ndarray, oa_lm: dict, s1_v4: dict, s1_v5: dict, s1_55: dict, s1_6: dict):
    out_p = CK6_DIR / "v6_49k_probes.npz"
    if out_p.is_file():
        print(f"[SKIP] {out_p.name} exists")
        return

    t0 = time.time()
    folds = s1_v4["folds"]
    n_tr = len(folds)
    n_all = len(E_oa6)
    n_te = n_all - n_tr
    y5_val, y5_exact, _, _, y_cls = build_exact_and_censor_targets(s1_v4)

    E_12 = np.load(CK55_DIR / "v55_raw12_mpnn_24576_fp16.npz")["E_12"].astype(np.float32)
    E_18_n = (np.hstack([E_12, E_oa6]) / math.sqrt(18.0)).astype(np.float32)  # (9303, 36864)
    del E_12

    r_phys = RobustScaler(quantile_range=(5.0, 95.0))
    Xp_tr = np.clip(r_phys.fit_transform(np.nan_to_num(np.hstack([s1_v4["X_physchem"][:n_tr], s1_v5["X_3d"][:n_tr]]))), -8, 8)
    Xp_te = np.clip(r_phys.transform(np.nan_to_num(np.hstack([s1_v4["X_physchem"][n_tr:], s1_v5["X_3d"][n_tr:]]))), -8, 8)
    Xp_norm = l2_norm_rows(np.vstack([Xp_tr, Xp_te]))

    pri_raw = np.hstack([
        s1_6["X_v6_priors"],      # 26 Cytotoxicity / pKa / Biogen / 306k-hERG priors!
        oa_lm["X_oa6_preds"],     # 14 CYP7 / 5-HT2B / AhR / PXR / LogD / MPBP priors!
        s1_55["X_exp_priors"],    # 10 ExpansionRx priors!
        s1_v5["X_priors_clean"],  # 9 De-leaked CheMeleon priors!
        s1_v4["X_prior_v2"],      # 10 v2 priors!
        s1_55["X_knn"],           # 19 Cross-cluster Tanimoto kernel priors!
    ]).astype(np.float32)
    s_pri = StandardScaler()
    pri_tr = np.clip(s_pri.fit_transform(np.nan_to_num(pri_raw[:n_tr])), -6, 6)
    pri_te = np.clip(s_pri.transform(np.nan_to_num(pri_raw[n_tr:])), -6, 6)
    pri_norm = l2_norm_rows(np.vstack([pri_tr, pri_te]))

    X_fp_n = l2_norm_rows(s1_v4["X_fp"])
    X_cfp_n = l2_norm_rows(s1_v5["X_cfp"])
    E_lm_n = l2_norm_rows(oa_lm["E_lm_raw"])

    X_49k = np.hstack([
        1.75 * E_18_n,
        0.55 * E_lm_n,
        1.10 * X_fp_n,
        0.85 * X_cfp_n,
        0.85 * Xp_norm,
        1.30 * pri_norm,
    ]).astype(np.float32)
    print(f"[v6.0 Stage 2C] Assembled 18-MPNN + Megapool Full-Resolution Matrix X_49k={X_49k.shape} ({X_49k.nbytes / 1e9:.2f} GB)")

    # Precompute 18-MPNN + MoLFormer + Tanimoto + 88-Prior Mercer Gram Matrix
    ts_k = time.time()
    K_mpnn = np.exp(-2.4 * (1.0 - np.clip(E_18_n @ E_18_n[:n_tr].T, -1.0, 1.0))).astype(np.float32)
    del E_18_n
    K_lm = np.exp(-2.0 * (1.0 - np.clip(E_lm_n @ E_lm_n[:n_tr].T, -1.0, 1.0))).astype(np.float32)
    K_tan_fp = minmax_tanimoto_gram(s1_v4["X_fp"], s1_v4["X_fp"][:n_tr])
    K_tan_cfp = minmax_tanimoto_gram(s1_v5["X_cfp"], s1_v5["X_cfp"][:n_tr])
    K_pri = np.exp(-1.5 * (1.0 - np.clip(pri_norm @ pri_norm[:n_tr].T, -1.0, 1.0))).astype(np.float32)
    K_phys = np.exp(-2.0 * (1.0 - np.clip(Xp_norm @ Xp_norm[:n_tr].T, -1.0, 1.0))).astype(np.float32)

    K_v6 = (0.42 * K_mpnn + 0.08 * K_lm + 0.18 * K_tan_fp + 0.10 * K_tan_cfp + 0.16 * K_pri + 0.06 * K_phys).astype(np.float64)
    del K_mpnn, K_lm, K_tan_fp, K_tan_cfp, K_pri, K_phys
    print(f"   Precomputed 18-MPNN + 88-Prior Multi-Kernel Gram Matrix {K_v6.shape} in {time.time() - ts_k:.1f}s!")

    oof_lin = np.zeros((n_tr, 5), dtype=np.float64)
    te_lin = np.zeros((n_te, 5), dtype=np.float64)
    oof_ker = np.zeros((n_tr, 5), dtype=np.float64)
    te_ker = np.zeros((n_te, 5), dtype=np.float64)

    for k in range(5):
        ep_name = REG_NAMES[k] if k < 4 else "hERG_Inhibition"
        ts_e = time.time()
        mk = y5_exact[:, k] > 0.5
        yk = y5_val[:, k]

        f0_tr = np.where(mk & (folds != 0))[0]
        in_tr, in_va = f0_tr[folds[f0_tr] != 1], f0_tr[folds[f0_tr] == 1]
        mu0, sd0 = float(np.mean(yk[in_tr])), max(1e-6, float(np.std(yk[in_tr])))

        best_cl, brl = 0.06, 999.0
        for c_cand in (0.03, 0.06, 0.12, 0.20):
            m = LinearSVR(C=c_cand, epsilon=0.0, loss="epsilon_insensitive", dual=True, random_state=42, max_iter=3500)
            m.fit(X_49k[in_tr], (yk[in_tr] - mu0) / sd0)
            r = compute_rae(yk[in_va], m.predict(X_49k[in_va]) * sd0 + mu0)
            if r < brl:
                brl, best_cl = r, c_cand

        best_ck, brk = 1.2, 999.0
        for c_cand in (0.6, 1.2, 2.2):
            m = SVR(kernel="precomputed", C=c_cand, epsilon=0.008)
            m.fit(K_v6[np.ix_(in_tr, in_tr)], (yk[in_tr] - mu0) / sd0)
            r = compute_rae(yk[in_va], m.predict(K_v6[np.ix_(in_va, in_tr)]) * sd0 + mu0)
            if r < brk:
                brk, best_ck = r, c_cand

        for fold in range(5):
            tr_i = np.where(mk & (folds != fold))[0]
            va_all = np.where(folds == fold)[0]
            muf, sdf = float(np.mean(yk[tr_i])), max(1e-6, float(np.std(yk[tr_i])))
            yz = (yk[tr_i] - muf) / sdf

            ml = LinearSVR(C=best_cl, epsilon=0.0, loss="epsilon_insensitive", dual=True, random_state=42 + fold, max_iter=4000)
            ml.fit(X_49k[tr_i], yz)
            oof_lin[va_all, k] = ml.predict(X_49k[va_all]) * sdf + muf
            te_lin[:, k] += (ml.predict(X_49k[n_tr:]) * sdf + muf) / 5.0

            mks = SVR(kernel="precomputed", C=best_ck, epsilon=0.008)
            mks.fit(K_v6[np.ix_(tr_i, tr_i)], yz)
            oof_ker[va_all, k] = mks.predict(K_v6[np.ix_(va_all, tr_i)]) * sdf + muf
            te_ker[:, k] += (mks.predict(K_v6[n_tr:, tr_i]) * sdf + muf) / 5.0

        print(
            f"   [{ep_name:18s}] 49k-LinearL1 RAE={compute_rae(yk[mk], oof_lin[mk, k]):.4f} | "
            f"49k-MultiKernel RAE={compute_rae(yk[mk], oof_ker[mk, k]):.4f} ({time.time() - ts_e:.1f}s)"
        )

    # Dedicated Hill-Logit Dose-Response 49k Multi-Kernel + Linear L1 Probe for RPTEC_Cytotoxicity!
    ts_hr = time.time()
    mk_r = y5_exact[:, 3] > 0.5
    z_rptec = hill_logit_fwd(y5_val[:, 3])
    oof_hill_ker = np.zeros(n_tr, dtype=np.float64)
    te_hill_ker = np.zeros(n_te, dtype=np.float64)
    oof_hill_lin = np.zeros(n_tr, dtype=np.float64)
    te_hill_lin = np.zeros(n_te, dtype=np.float64)
    for fold in range(5):
        tr_i = np.where(mk_r & (folds != fold))[0]
        va_all = np.where(folds == fold)[0]
        muz, sdz = float(np.mean(z_rptec[tr_i])), max(1e-6, float(np.std(z_rptec[tr_i])))
        zz = (z_rptec[tr_i] - muz) / sdz

        mk_h = SVR(kernel="precomputed", C=0.8, epsilon=0.01)
        mk_h.fit(K_v6[np.ix_(tr_i, tr_i)], zz)
        oof_hill_ker[va_all] = hill_logit_inv(mk_h.predict(K_v6[np.ix_(va_all, tr_i)]) * sdz + muz)
        te_hill_ker += hill_logit_inv(mk_h.predict(K_v6[n_tr:, tr_i]) * sdz + muz) / 5.0

        ml_h = LinearSVR(C=0.05, epsilon=0.0, loss="epsilon_insensitive", dual=True, random_state=42 + fold, max_iter=4000)
        ml_h.fit(X_49k[tr_i], zz)
        oof_hill_lin[va_all] = hill_logit_inv(ml_h.predict(X_49k[va_all]) * sdz + muz)
        te_hill_lin += hill_logit_inv(ml_h.predict(X_49k[n_tr:]) * sdz + muz) / 5.0

    print(
        f"   🔥 [RPTEC Hill-Logit 49k] Hill-MultiKernel RAE={compute_rae(y5_val[mk_r, 3], oof_hill_ker[mk_r]):.4f} | "
        f"Hill-LinearL1 RAE={compute_rae(y5_val[mk_r, 3], oof_hill_lin[mk_r]):.4f} ({time.time() - ts_hr:.1f}s)"
    )

    # 49k hERG Classifiers
    mc = y_cls >= 0
    oof_cls_lin = np.zeros((n_tr, 3), dtype=np.float64)
    te_cls_lin = np.zeros((n_te, 3), dtype=np.float64)
    oof_cls_ker = np.zeros((n_tr, 3), dtype=np.float64)
    te_cls_ker = np.zeros((n_te, 3), dtype=np.float64)
    for fold in range(5):
        tr_c = np.where(mc & (folds != fold))[0]
        va_all = np.where(folds == fold)[0]
        cl = LogisticRegression(C=0.25, max_iter=600, random_state=42 + fold)
        cl.fit(X_49k[tr_c], y_cls[tr_c])
        oof_cls_lin[va_all] = cl.predict_proba(X_49k[va_all])
        te_cls_lin += cl.predict_proba(X_49k[n_tr:]) / 5.0

        ck = SVC(kernel="precomputed", C=1.6, probability=True, random_state=42 + fold)
        ck.fit(K_v6[np.ix_(tr_c, tr_c)], y_cls[tr_c])
        oof_cls_ker[va_all] = ck.predict_proba(K_v6[np.ix_(va_all, tr_c)])
        te_cls_ker += ck.predict_proba(K_v6[n_tr:, tr_c]) / 5.0

    print(
        f"   🏆 [hERG 49k Probes] Linear MCC={matthews_corrcoef(y_cls[mc], np.argmax(oof_cls_lin[mc], axis=1)):.4f} | "
        f"MultiKernel MCC={matthews_corrcoef(y_cls[mc], np.argmax(oof_cls_ker[mc], axis=1)):.4f}"
    )

    np.savez_compressed(
        out_p,
        oof_lin_reg=oof_lin,
        te_lin_reg=te_lin,
        oof_ker_reg=oof_ker,
        te_ker_reg=te_ker,
        oof_hill_ker_rptec=oof_hill_ker,
        te_hill_ker_rptec=te_hill_ker,
        oof_hill_lin_rptec=oof_hill_lin,
        te_hill_lin_rptec=te_hill_lin,
        oof_lin_cls=oof_cls_lin,
        te_lin_cls=te_cls_lin,
        oof_ker_cls=oof_cls_ker,
        te_ker_cls=te_cls_ker,
    )


class DualSpace18MPNNNet(nn.Module):
    """5-Seed 18-Foundation + 26-Megapool-Tox/pKa/306k-hERG Net with extra Hill-Logit RPTEC head (6 reg outputs!)."""

    def __init__(self, in_dim: int, hidden: int = 768, dropout: float = 0.34):
        super().__init__()
        self.stem = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(dropout))
        self.b1 = nn.Sequential(
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden),
        )
        self.b2 = nn.Sequential(
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden),
        )
        self.act = nn.SiLU()
        self.reg_head = nn.Linear(hidden, 6)  # 0..3: HLM, MDCK, PPB, RPTEC_lin | 4: hERG_Inh | 5: RPTEC_hill_logit!
        self.cls_head = nn.Linear(hidden, 3)
        self.cen_head = nn.Linear(hidden, 7)

    def forward(self, x: torch.Tensor):
        h = self.stem(x)
        h = self.act(h + self.b1(h))
        h = self.act(h + self.b2(h))
        return self.reg_head(h), self.cls_head(h), self.cen_head(h)


def run_18mpnn_tox_net(oa_lm: dict, s1_v4: dict, zs4: dict, s1_v5: dict, new6: dict, s1_55: dict, s1_6: dict, device: torch.device):
    out_p = CK6_DIR / "v6_18mpnn_tox_net.npz"
    if out_p.is_file():
        print(f"[SKIP] {out_p.name} exists")
        return

    t0 = time.time()
    folds = s1_v4["folds"]
    n_tr = len(folds)
    y5_val, y5_exact, y_cen, m_cen, y_cls = build_exact_and_censor_targets(s1_v4)

    X_all = np.hstack([
        s1_6["X_v6_priors"],
        oa_lm["X_oa6_preds"],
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
        zs4["emb_herg_64"], zs4["emb_clint_64"], zs4["emb_ppb_64"],
        zs4["emb_minimol_64"], zs4["emb_surrogate_64"],
        new6["emb_jazzy_64"], new6["emb_e3fp_64"], new6["emb_usrcat_64"],
        new6["emb_whim_64"], new6["emb_erg_64"], new6["emb_osmordred_64"],
        oa_lm["emb_cyp7_v2_64"], oa_lm["emb_ht2b_v1_64"], oa_lm["emb_ahr_v1_64"],
        oa_lm["emb_pxr_v1_64"], oa_lm["emb_logd_mini_64"], oa_lm["emb_mpbp_mini_64"],
        oa_lm["emb_lm_64"],
        zs4["emb_cb_mtr_64"], zs4["emb_cb_mlm_64"],
    ]).astype(np.float32)
    n_te = len(X_all) - n_tr

    y6_val = np.zeros((n_tr, 6), dtype=np.float32)
    y6_exact = np.zeros((n_tr, 6), dtype=np.float32)
    y6_val[:, :5] = y5_val
    y6_exact[:, :5] = y5_exact
    mk_r = y5_exact[:, 3] > 0.5
    y6_val[mk_r, 5] = hill_logit_fwd(y5_val[mk_r, 3]).astype(np.float32)
    y6_exact[mk_r, 5] = 1.0

    w_dom = np.power(s1_v5["w_domain"], 0.25).astype(np.float32)
    oof_reg = np.zeros((n_tr, 6), dtype=np.float64)
    te_reg = np.zeros((n_te, 6), dtype=np.float64)
    oof_cls = np.zeros((n_tr, 3), dtype=np.float64)
    te_cls = np.zeros((n_te, 3), dtype=np.float64)

    ce_fn = nn.CrossEntropyLoss(reduction="none")
    bce_fn = nn.BCEWithLogitsLoss(reduction="none")
    seeds = [42, 2026, 777, 1337, 999]

    for fold in range(5):
        tr_i = np.where(folds != fold)[0]
        va_i = np.where(folds == fold)[0]

        sc = StandardScaler()
        X_tr_f = np.clip(sc.fit_transform(np.nan_to_num(X_all[tr_i])), -8, 8).astype(np.float32)
        X_va_f = np.clip(sc.transform(np.nan_to_num(X_all[va_i])), -8, 8).astype(np.float32)
        X_te_f = np.clip(sc.transform(np.nan_to_num(X_all[n_tr:])), -8, 8).astype(np.float32)

        mu = np.zeros(6, dtype=np.float32)
        sd = np.ones(6, dtype=np.float32)
        for k in range(6):
            mk_k = tr_i[y6_exact[tr_i, k] > 0.5]
            mu[k] = float(np.mean(y6_val[mk_k, k]))
            sd[k] = max(1e-6, float(np.std(y6_val[mk_k, k])))
        y6_z = ((y6_val - mu[None, :]) / sd[None, :]).astype(np.float32)

        X_tr_t = torch.tensor(X_tr_f, device=device)
        X_va_t = torch.tensor(X_va_f, device=device)
        X_te_t = torch.tensor(X_te_f, device=device)
        yt_tr = torch.tensor(y6_z[tr_i], device=device)
        me_tr = torch.tensor(y6_exact[tr_i], device=device)
        yc_tr = torch.tensor(np.maximum(0, y_cls[tr_i]), dtype=torch.long, device=device)
        mc_tr = torch.tensor((y_cls[tr_i] >= 0).astype(np.float32), device=device)
        yz_tr = torch.tensor(y_cen[tr_i], device=device)
        mz_tr = torch.tensor(m_cen[tr_i], device=device)
        wd_tr = torch.tensor(w_dom[tr_i], device=device)

        fvr, ftr = np.zeros((len(va_i), 6)), np.zeros((n_te, 6))
        fvc, ftc = np.zeros((len(va_i), 3)), np.zeros((n_te, 3))

        for seed in seeds:
            torch.manual_seed(seed + fold * 13)
            np.random.seed(seed + fold * 13)
            mdl = DualSpace18MPNNNet(X_all.shape[1], hidden=768, dropout=0.35).to(device)
            opt = torch.optim.AdamW(mdl.parameters(), lr=8.5e-4, weight_decay=4e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=46)
            best_s = 999.0
            bvr = btr = bvc = btc = None
            for ep in range(46):
                mdl.train()
                perm = torch.randperm(len(tr_i), device=device)
                for st in range(0, len(tr_i), 256):
                    idx = perm[st : st + 256]
                    xb = X_tr_t[idx] + 0.05 * torch.randn_like(X_tr_t[idx])
                    pr, pc, pz = mdl(xb)
                    wb = wd_tr[idx].unsqueeze(-1)
                    lr_ = (torch.abs(pr - yt_tr[idx]) * me_tr[idx] * wb).sum() / (me_tr[idx] * wb).sum().clamp(min=1.0)
                    lc_ = (ce_fn(pc, yc_tr[idx]) * mc_tr[idx] * wd_tr[idx]).sum() / (mc_tr[idx] * wd_tr[idx]).sum().clamp(min=1.0)
                    lz_ = (bce_fn(pz, yz_tr[idx]) * mz_tr[idx]).sum() / mz_tr[idx].sum().clamp(min=1.0)
                    loss = lr_ + 0.36 * lc_ + 0.18 * lz_
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(mdl.parameters(), 2.0)
                    opt.step()
                sched.step()
                if ep >= 12 and (ep % 2 == 0 or ep == 45):
                    mdl.eval()
                    with torch.no_grad():
                        pv, pc_, _ = mdl(X_va_t)
                        pvn = pv.cpu().numpy() * sd[None, :] + mu[None, :]
                        pvn[:, 5] = hill_logit_inv(pvn[:, 5])
                        vc_ = torch.softmax(pc_, dim=-1).cpu().numpy()
                        rs = [compute_rae(y5_val[va_i[y5_exact[va_i, k] > 0.5], k], pvn[y5_exact[va_i, k] > 0.5, k]) for k in range(3)]
                        mk_rv = y5_exact[va_i, 3] > 0.5
                        rs.append(compute_rae(y5_val[va_i[mk_rv], 3], 0.5 * pvn[mk_rv, 3] + 0.5 * pvn[mk_rv, 5]))
                        mcc_v = float(matthews_corrcoef(y_cls[va_i[y_cls[va_i] >= 0]], np.argmax(vc_[y_cls[va_i] >= 0], axis=1)))
                        combo = float(np.mean(rs)) - 0.16 * mcc_v
                        if combo < best_s:
                            best_s = combo
                            bvr, bvc = pvn.copy(), vc_.copy()
                            pt, ptc, _ = mdl(X_te_t)
                            ptn = pt.cpu().numpy() * sd[None, :] + mu[None, :]
                            ptn[:, 5] = hill_logit_inv(ptn[:, 5])
                            btr, btc = ptn, torch.softmax(ptc, dim=-1).cpu().numpy()
            fvr += bvr / len(seeds)
            ftr += btr / len(seeds)
            fvc += bvc / len(seeds)
            ftc += btc / len(seeds)
        oof_reg[va_i] = fvr
        te_reg += ftr / 5.0
        oof_cls[va_i] = fvc
        te_cls += ftc / 5.0

    for k in range(4):
        mk = y5_exact[:, k] > 0.5
        print(f"   [18MPNN-ToxNet · {REG_NAMES[k]:18s}] RAE={compute_rae(y5_val[mk, k], oof_reg[mk, k]):.4f}")
    mk_r = y5_exact[:, 3] > 0.5
    print(f"   🔥 [18MPNN-ToxNet · RPTEC Hill-Head ] RAE={compute_rae(y5_val[mk_r, 3], oof_reg[mk_r, 5]):.4f}")
    mc = y_cls >= 0
    print(f"   🏆 [18MPNN-ToxNet · hERG] MCC={matthews_corrcoef(y_cls[mc], np.argmax(oof_cls[mc], axis=1)):.4f} ({time.time() - t0:.1f}s)")
    np.savez_compressed(out_p, oof_reg=oof_reg, te_reg=te_reg, oof_cls=oof_cls, te_cls=te_cls)


class CYP7SpecialistDMPNN(nn.Module):
    def __init__(self, aux_dim: int, dropout: float = 0.25):
        super().__init__()
        base = load_openadmet_v6_mpnn(M6_DIR / "cyp7_v2.pth", M6_DIR / "cyp7_v2.json")
        self.mp = base.message_passing
        self.agg = cp_nn.MeanAggregation()
        self.head = nn.Sequential(
            nn.Linear(2048 + aux_dim, 640),
            nn.LayerNorm(640),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(640, 320),
            nn.LayerNorm(320),
            nn.SiLU(),
            nn.Dropout(dropout * 0.7),
        )
        self.reg_out = nn.Linear(320, 6)  # 0..3 + hERG_Inh + RPTEC_HillLogit
        self.cls_out = nn.Linear(320, 3)
        self.cen_out = nn.Linear(320, 7)

    def forward(self, bmg: cp_data.BatchMolGraph, x_aux: torch.Tensor):
        g = self.agg(self.mp(bmg), bmg.batch)
        h = self.head(torch.cat([g, x_aux], dim=-1))
        return self.reg_out(h), self.cls_out(h), self.cen_out(h)


def finetune_cyp7_dmpnn(mgs: list, H_cyp7_frozen: np.ndarray, X_aux_raw: np.ndarray, s1_v4: dict, s1_v5: dict, device: torch.device):
    out_p = CK6_DIR / "v6_dmpnn_cyp7.npz"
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
    y6_val = np.zeros((n_tr, 6), dtype=np.float32)
    y6_exact = np.zeros((n_tr, 6), dtype=np.float32)
    y6_val[:, :5], y6_exact[:, :5] = y5_val, y5_exact
    mk_r = y5_exact[:, 3] > 0.5
    y6_val[mk_r, 5] = hill_logit_fwd(y5_val[mk_r, 3]).astype(np.float32)
    y6_exact[mk_r, 5] = 1.0

    w_dom = np.power(s1_v5["w_domain"], 0.25).astype(np.float32)
    oof_reg = np.zeros((n_tr, 6), dtype=np.float64)
    te_reg = np.zeros((n_te, 6), dtype=np.float64)
    oof_cls = np.zeros((n_tr, 3), dtype=np.float64)
    te_cls = np.zeros((n_te, 3), dtype=np.float64)

    ce_fn = nn.CrossEntropyLoss(reduction="none")
    bce_fn = nn.BCEWithLogitsLoss(reduction="none")

    # Need un-normalized raw H_frozen for exact head warmup match with self.agg(self.mp(bmg))
    base0 = load_openadmet_v6_mpnn(M6_DIR / "cyp7_v2.pth", M6_DIR / "cyp7_v2.json").to(device)
    H_raw = np.zeros((n_all, 2048), dtype=np.float32)
    with torch.no_grad():
        for sub, bmg in batch_iter_mgs(mgs, np.arange(n_all), 256):
            bmg.to(device)
            H_raw[sub] = base0.agg(base0.message_passing(bmg), bmg.batch).cpu().numpy()
    del base0

    for fold in range(5):
        f_ckpt = CK6_DIR / f"v6_dmpnn_cyp7_fold{fold}.npz"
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
        sc_x = StandardScaler()
        Xa = np.zeros_like(X_aux_raw, dtype=np.float32)
        Xa[tr_i] = np.clip(sc_x.fit_transform(np.nan_to_num(X_aux_raw[tr_i])), -6, 6)
        Xa[va_i] = np.clip(sc_x.transform(np.nan_to_num(X_aux_raw[va_i])), -6, 6)
        Xa[n_tr:] = np.clip(sc_x.transform(np.nan_to_num(X_aux_raw[n_tr:])), -6, 6)
        Xa_t = torch.tensor(Xa, device=device)
        Hf_t = torch.tensor(H_raw, device=device)

        mu = np.zeros(6, dtype=np.float32)
        sd = np.ones(6, dtype=np.float32)
        for k in range(6):
            mk_tr = tr_i[y6_exact[tr_i, k] > 0.5]
            mu[k] = float(np.mean(y6_val[mk_tr, k]))
            sd[k] = max(1e-6, float(np.std(y6_val[mk_tr, k])))
        y6_z = ((y6_val - mu[None, :]) / sd[None, :]).astype(np.float32)

        yt_t = torch.tensor(y6_z, device=device)
        me_t = torch.tensor(y6_exact, device=device)
        yc_t = torch.tensor(np.maximum(0, y_cls), dtype=torch.long, device=device)
        mc_t = torch.tensor((y_cls >= 0).astype(np.float32), device=device)
        yz_t = torch.tensor(y_cen, device=device)
        mz_t = torch.tensor(m_cen, device=device)
        wd_t = torch.tensor(w_dom, device=device)

        torch.manual_seed(600 + fold * 17)
        np.random.seed(600 + fold * 17)
        mdl = CYP7SpecialistDMPNN(Xa.shape[1], dropout=0.25).to(device)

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

        ft_ep = 5
        opt = torch.optim.AdamW(
            [
                {"params": mdl.mp.parameters(), "lr": 6.5e-5, "weight_decay": 1e-4},
                {"params": head_params, "lr": 2.5e-4, "weight_decay": 2e-2},
            ]
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ft_ep, eta_min=1e-5)
        rng = np.random.default_rng(600 + fold)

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
            vr = np.zeros((len(va_i), 6), dtype=np.float64)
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
            vr[:, 5] = hill_logit_inv(vr[:, 5])
            rs = [compute_rae(y5_val[va_i[y5_exact[va_i, k] > 0.5], k], vr[y5_exact[va_i, k] > 0.5, k]) for k in range(4)]
            mcc_va = float(matthews_corrcoef(y_cls[va_i[y_cls[va_i] >= 0]], np.argmax(vc[y_cls[va_i] >= 0], axis=1)))
            combo = float(np.mean(rs)) - 0.15 * mcc_va
            if combo < best_score:
                best_score = combo
                best_vr, best_vc = vr.copy(), vc.copy()
                tr_p = np.zeros((n_te, 6), dtype=np.float64)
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
                tr_p[:, 5] = hill_logit_inv(tr_p[:, 5])
                best_tr, best_tc = tr_p, tc_p

        oof_reg[va_i] = best_vr
        te_reg += best_tr / 5.0
        oof_cls[va_i] = best_vc
        te_cls += best_tc / 5.0
        np.savez_compressed(f_ckpt, val_reg=best_vr, te_reg=best_tr, val_cls=best_vc, te_cls=best_tc)
        f_rs = [compute_rae(y5_val[va_i[y5_exact[va_i, k] > 0.5], k], best_vr[y5_exact[va_i, k] > 0.5, k]) for k in range(4)]
        print(f"   [cyp7_dmpnn Fold {fold}] Macro-RAE={np.mean(f_rs):.4f} ({[round(x, 4) for x in f_rs]}) ({time.time() - tf:.1f}s)")

    raes = [compute_rae(y5_val[y5_exact[:, k] > 0.5, k], oof_reg[y5_exact[:, k] > 0.5, k]) for k in range(4)]
    print(f"   🏆 [LP-FT CYP7-DMPNN] Macro-RAE={np.mean(raes):.4f} | HLM={raes[0]:.4f} | RPTEC_Hill={compute_rae(y5_val[mk_r, 3], oof_reg[mk_r, 5]):.4f} | hERG MCC={matthews_corrcoef(y_cls[y_cls >= 0], np.argmax(oof_cls[y_cls >= 0], axis=1)):.4f}")
    np.savez_compressed(out_p, oof_reg=oof_reg, te_reg=te_reg, oof_cls=oof_cls, te_cls=te_cls)


def main() -> None:
    t0 = time.time()
    CK6_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    smi_doc = json.loads((CK4_DIR / "v4_smiles.json").read_text(encoding="utf-8"))
    smiles_all: list[str] = smi_doc["all_smiles"]
    s1_v4 = {k: v for k, v in np.load(CK4_DIR / "v4_stage1.npz").items()}
    zs4 = np.load(CK4_DIR / "v4_stage2_zeroshot.npz")
    s1_v5 = {k: v for k, v in np.load(CK5_DIR / "v5_stage1.npz").items()}
    new6 = np.load(CK5_DIR / "v5_stage2_new6mpnn.npz")
    s1_55 = np.load(CK55_DIR / "v55_stage1_expansion_knn.npz")
    s1_6 = np.load(CK6_DIR / "v6_stage1_megapool_priors.npz")

    print(f"[v6.0 Stage 2] Building 9,303 MolGraphs (device={device})...")
    mgs = build_molgraphs(smiles_all)

    print("\n1. Extracting 6 NEW OpenADMET Supervised MPNNs (CYP7, 5-HT2B, AhR, PXR, LogD, MPBP) + Chemical LM...")
    oa_lm, E_oa6 = extract_new6_openadmet_and_molformer(mgs, smiles_all, device)

    print("\n2. Running 48,790-Dim 18-MPNN + 88-Prior Linear-L1, Multi-Kernel L1 & Hill-Logit RPTEC Probes...")
    run_49k_fullres_and_hill_probes(E_oa6, oa_lm, s1_v4, s1_v5, s1_55, s1_6)

    print("\n3. Running 5-Seed 18-Foundation + 26-Megapool-Tox/pKa/306k-hERG Dual-Space GraphNet...")
    run_18mpnn_tox_net(oa_lm, s1_v4, zs4, s1_v5, new6, s1_55, s1_6, device)

    X_aux = np.hstack([
        s1_6["X_v6_priors"],
        oa_lm["X_oa6_preds"],
        s1_55["X_exp_priors"],
        s1_v5["X_priors_clean"],
        s1_v5["X_3d"],
        s1_55["X_knn"][:, :15],
    ]).astype(np.float32)
    print("\n4. Fine-Tuning Two-Stage LP-FT Human CYP450-7 Specialist D-MPNN (`cyp7_v2.pth`)...")
    finetune_cyp7_dmpnn(mgs, E_oa6[:, :2048], X_aux, s1_v4, s1_v5, device)
    del E_oa6

    print(f"\n✅✅ v6.0 Stage 2 COMPLETE in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
