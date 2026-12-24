#!/usr/bin/env python3
"""
OpenADMET x Phare Bio v5.0 World-#1 Engine — Stage 3 (PyTorch MPS: ExactL1-ResMLP + 3 Orthogonal TabICLv2 Views)
Author: Xulin Chen (Leon S Kennedy / @Linxiushen)

STRICTLY ISOLATED FROM LIGHTGBM (prevents macOS OpenMP SIGSEGV).

Models trained on Official Tanimoto>=0.35 5-Fold Butina CV:
  1. v5_exactl1_resmlp: 5-Seed Full-Matrix Exact-Conditional-L1 + Aux-Censor ResMLP
     (11 Foundation MPNNs + 3D Conformer + Chiral SVD + Mordred/RDKit + De-Leaked Priors + 7 Censor Probs)
  2. tabicl_v5_11graph (n_estimators=8): All 11 Foundation Graph SVDs + De-Leaked Priors + 7 Censor Probs + 3D
  3. tabicl_v5_3d_chiral (n_estimators=8): 3D Conformer + Chiral Pharmacophore SVD + Jazzy/E3FP/ERG + Top Mordred
  4. tabicl_v5_superstack (n_estimators=8): Fold-aligned OOF predictions from 5 diverse Neural/D-MPNN families +
     3D + Censor Probs + De-Leaked Priors + Top Mordred!
"""

from __future__ import annotations

import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import spearmanr
from sklearn.metrics import matthews_corrcoef
from sklearn.preprocessing import StandardScaler
from tabicl import TabICLClassifier, TabICLRegressor

from v5_stage2_11mpnn_exactl1 import (
    ExactL1AuxCensorNet,
    REG_NAMES,
    build_exact_and_censor_targets,
    compute_rae,
)

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent
CKPT4_DIR = BASE_DIR / "data" / "v4_ckpts"
CKPT5_DIR = BASE_DIR / "data" / "v5_ckpts"


def select_top_iqr_cols(X: np.ndarray, n_tr: int, k: int) -> np.ndarray:
    iqr = np.percentile(X[:n_tr], 85, axis=0) - np.percentile(X[:n_tr], 15, axis=0)
    idx = np.argsort(iqr)[::-1][: min(k, X.shape[1])]
    return X[:, np.sort(idx)]


def run_exactl1_resmlp(X_all: np.ndarray, s1_v4: dict, s1_v5: dict, device: torch.device):
    out_p = CKPT5_DIR / "v5_exactl1_resmlp.npz"
    if out_p.is_file():
        print(f"[SKIP] {out_p.name} exists")
        return

    t0 = time.time()
    folds = s1_v4["folds"]
    n_tr = len(folds)
    n_te = len(X_all) - n_tr
    w_dom = np.power(s1_v5["w_domain"], 0.35).astype(np.float32)
    y5_val, y5_exact, y_cen, m_cen, y_cls = build_exact_and_censor_targets(s1_v4)

    scaler = StandardScaler()
    X_tr = np.clip(scaler.fit_transform(np.nan_to_num(X_all[:n_tr])), -10, 10).astype(np.float32)
    X_te = np.clip(scaler.transform(np.nan_to_num(X_all[n_tr:])), -10, 10).astype(np.float32)

    mu = np.zeros(5, dtype=np.float32)
    sd = np.ones(5, dtype=np.float32)
    for k in range(5):
        mk = y5_exact[:, k] > 0.5
        mu[k] = float(np.mean(y5_val[mk, k]))
        sd[k] = max(1e-6, float(np.std(y5_val[mk, k])))
    y5_norm = ((y5_val - mu[None, :]) / sd[None, :]).astype(np.float32)

    oof_reg = np.zeros((n_tr, 5), dtype=np.float64)
    te_reg = np.zeros((n_te, 5), dtype=np.float64)
    oof_cls = np.zeros((n_tr, 3), dtype=np.float64)
    te_cls = np.zeros((n_te, 3), dtype=np.float64)

    X_te_t = torch.tensor(X_te, device=device)
    ce_fn = nn.CrossEntropyLoss(reduction="none")
    bce_fn = nn.BCEWithLogitsLoss(reduction="none")
    seeds = [42, 2026, 777, 1337]

    for fold in range(5):
        tr_i = np.where(folds != fold)[0]
        va_i = np.where(folds == fold)[0]
        X_tr_t = torch.tensor(X_tr[tr_i], device=device)
        X_va_t = torch.tensor(X_tr[va_i], device=device)
        yt_tr = torch.tensor(y5_norm[tr_i], device=device)
        me_tr = torch.tensor(y5_exact[tr_i], device=device)
        yc_tr = torch.tensor(np.maximum(0, y_cls[tr_i]), dtype=torch.long, device=device)
        mc_tr = torch.tensor((y_cls[tr_i] >= 0).astype(np.float32), device=device)
        yz_tr = torch.tensor(y_cen[tr_i], device=device)
        mz_tr = torch.tensor(m_cen[tr_i], device=device)
        wd_tr = torch.tensor(w_dom[tr_i], device=device)

        fvr, ftr = np.zeros((len(va_i), 5)), np.zeros((n_te, 5))
        fvc, ftc = np.zeros((len(va_i), 3)), np.zeros((n_te, 3))

        for seed in seeds:
            torch.manual_seed(seed + fold)
            np.random.seed(seed + fold)
            mdl = ExactL1AuxCensorNet(X_tr.shape[1], hidden=768, dropout=0.35).to(device)
            opt = torch.optim.AdamW(mdl.parameters(), lr=9e-4, weight_decay=4e-2)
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
                    loss = lr_ + 0.38 * lc_ + 0.20 * lz_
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
                        vc_ = torch.softmax(pc_, dim=-1).cpu().numpy()
                        rs = [
                            compute_rae(y5_val[va_i[y5_exact[va_i, k] > 0.5], k], pvn[y5_exact[va_i, k] > 0.5, k], s1_v5["w_domain"][va_i[y5_exact[va_i, k] > 0.5]])
                            for k in range(4)
                        ]
                        mcc_va = float(matthews_corrcoef(y_cls[va_i[y_cls[va_i] >= 0]], np.argmax(vc_[y_cls[va_i] >= 0], axis=1)))
                        combo = float(np.mean(rs)) - 0.16 * mcc_va
                        if combo < best_s:
                            best_s = combo
                            bvr, bvc = pvn, vc_
                            pt, ptc, _ = mdl(X_te_t)
                            btr = pt.cpu().numpy() * sd[None, :] + mu[None, :]
                            btc = torch.softmax(ptc, dim=-1).cpu().numpy()
            fvr += bvr / len(seeds)
            ftr += btr / len(seeds)
            fvc += bvc / len(seeds)
            ftc += btc / len(seeds)

        oof_reg[va_i] = fvr
        te_reg += ftr / 5.0
        oof_cls[va_i] = fvc
        te_cls += ftc / 5.0

    raes = []
    for k, ep_name in enumerate(REG_NAMES):
        mk = y5_exact[:, k] > 0.5
        r = compute_rae(y5_val[mk, k], oof_reg[mk, k])
        raes.append(r)
        print(f"   [ExactL1-ResMLP · {ep_name:18s}] Official-Butina RAE={r:.4f} | ρ={spearmanr(y5_val[mk, k], oof_reg[mk, k]).statistic:.4f}")
    mc = y_cls >= 0
    print(f"   🏆 [ExactL1-ResMLP] Macro-RAE={np.mean(raes):.4f} | hERG MCC={matthews_corrcoef(y_cls[mc], np.argmax(oof_cls[mc], axis=1)):.4f} ({time.time() - t0:.1f}s)")
    np.savez_compressed(out_p, oof_reg=oof_reg, te_reg=te_reg, oof_cls=oof_cls, te_cls=te_cls)


def run_tabicl_view(vname: str, X_tr: np.ndarray, X_te: np.ndarray, y5_val: np.ndarray, y5_exact: np.ndarray, y_cls: np.ndarray, folds: np.ndarray, w_dom: np.ndarray, dev_str: str, n_estimators: int = 8):
    n_tr, n_te = len(X_tr), len(X_te)
    for k, ep_name in enumerate(REG_NAMES):
        ck = CKPT5_DIR / f"v5_{vname}_{ep_name}.npz"
        if ck.is_file():
            print(f"[SKIP] {ck.name}")
            continue
        ts = time.time()
        mk = y5_exact[:, k] > 0.5
        op = np.full(n_tr, np.nan, dtype=np.float64)
        tp = np.zeros(n_te, dtype=np.float64)
        for fold in range(5):
            tr_i = np.where(mk & (folds != fold))[0]
            va_i = np.where(folds == fold)[0]
            reg = TabICLRegressor(n_estimators=n_estimators, device=dev_str, random_state=142 + fold)
            reg.fit(X_tr[tr_i], y5_val[tr_i, k])
            op[va_i] = reg.predict(X_tr[va_i])
            tp += reg.predict(X_te) / 5.0
        ru = compute_rae(y5_val[mk, k], op[mk])
        rw = compute_rae(y5_val[mk, k], op[mk], w_dom[mk])
        rho = float(spearmanr(y5_val[mk, k], op[mk]).statistic)
        print(f"   [{vname} (n={n_estimators}) · {ep_name:18s}] Official-RAE={ru:.4f} | TestDomain-RAE={rw:.4f} | ρ={rho:.4f} ({time.time() - ts:.1f}s)")
        np.savez_compressed(ck, oof=op, te=tp)

    ck_h = CKPT5_DIR / f"v5_{vname}_hERG.npz"
    if not ck_h.is_file():
        ts = time.time()
        mc = y_cls >= 0
        mi = y5_exact[:, 4] > 0.5
        oc = np.zeros((n_tr, 3), dtype=np.float64)
        tc = np.zeros((n_te, 3), dtype=np.float64)
        oi = np.full(n_tr, np.nan, dtype=np.float64)
        ti = np.zeros(n_te, dtype=np.float64)
        for fold in range(5):
            tr_c = np.where(mc & (folds != fold))[0]
            va_i = np.where(folds == fold)[0]
            clf = TabICLClassifier(n_estimators=n_estimators, device=dev_str, random_state=142 + fold)
            clf.fit(X_tr[tr_c], y_cls[tr_c])
            oc[va_i] = clf.predict_proba(X_tr[va_i])
            tc += clf.predict_proba(X_te) / 5.0

            tr_r = np.where(mi & (folds != fold))[0]
            reg_i = TabICLRegressor(n_estimators=n_estimators, device=dev_str, random_state=142 + fold)
            reg_i.fit(X_tr[tr_r], y5_val[tr_r, 4])
            oi[va_i] = reg_i.predict(X_tr[va_i])
            ti += reg_i.predict(X_te) / 5.0
        mcc = float(matthews_corrcoef(y_cls[mc], np.argmax(oc[mc], axis=1)))
        print(f"   🏆 [{vname} (n={n_estimators}) · hERG] Official-Butina Argmax MCC={mcc:.4f} ({time.time() - ts:.1f}s)")
        np.savez_compressed(ck_h, oof_cls=oc, te_cls=tc, oof_inh=oi, te_inh=ti)


def main() -> None:
    t0 = time.time()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    dev_str = "mps" if torch.backends.mps.is_available() else "cpu"

    s1_v4_npz = np.load(CKPT4_DIR / "v4_stage1.npz")
    s1_v4 = {k: s1_v4_npz[k] for k in s1_v4_npz.files}
    zs4 = np.load(CKPT4_DIR / "v4_stage2_zeroshot.npz")
    mp4_chem = np.load(CKPT4_DIR / "v4_mpnn_chemeleon.npz")
    mp4_mini = np.load(CKPT4_DIR / "v4_mpnn_minimol.npz")

    s1_v5_npz = np.load(CKPT5_DIR / "v5_stage1.npz")
    s1_v5 = {k: s1_v5_npz[k] for k in s1_v5_npz.files}
    new6 = np.load(CKPT5_DIR / "v5_stage2_new6mpnn.npz")
    net11 = np.load(CKPT5_DIR / "v5_11mpnn_exactl1.npz")
    jazzy_mp = np.load(CKPT5_DIR / "v5_dmpnn_jazzy_exactl1.npz")

    folds = s1_v4["folds"]
    n_tr = len(folds)
    y5_val, y5_exact, _, _, y_cls = build_exact_and_censor_targets(s1_v4)

    X_resmlp = np.hstack([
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
    print(f"1. Running 4-Seed ExactL1-ResMLP on X_resmlp={X_resmlp.shape}...")
    run_exactl1_resmlp(X_resmlp, s1_v4, s1_v5, device)
    rmlp5 = np.load(CKPT5_DIR / "v5_exactl1_resmlp.npz")

    # TabICLv2 View 1: All 11 Foundation Graph SVDs + De-Leaked Priors + Censor Probs + 3D (~219 cols)
    X_v1 = np.hstack([
        s1_v5["X_priors_clean"],
        s1_v4["X_prior_v2"],
        s1_v5["X_cen_feats"],
        s1_v5["X_3d"],
        zs4["emb_herg_64"][:, :16],
        zs4["emb_clint_64"][:, :16],
        zs4["emb_ppb_64"][:, :16],
        zs4["emb_minimol_64"][:, :16],
        zs4["emb_surrogate_64"][:, :16],
        new6["emb_jazzy_64"][:, :16],
        new6["emb_e3fp_64"][:, :16],
        new6["emb_usrcat_64"][:, :16],
        new6["emb_whim_64"][:, :16],
        new6["emb_erg_64"][:, :16],
        new6["emb_osmordred_64"][:, :16],
    ]).astype(np.float32)
    print(f"\n2. Running TabICLv2 (n=8) View 1: tabicl_v5_11graph {X_v1.shape}...")
    run_tabicl_view("tabicl_11graph", X_v1[:n_tr], X_v1[n_tr:], y5_val, y5_exact, y_cls, folds, s1_v5["w_domain"], dev_str, n_estimators=8)

    # TabICLv2 View 2: 3D Conformer + Chiral Pharmacophore + Jazzy/E3FP/ERG + Top 72 Mordred (~215 cols)
    X_mord72 = select_top_iqr_cols(s1_v4["X_physchem"], n_tr, 72)
    X_v2 = np.hstack([
        s1_v5["X_priors_clean"],
        s1_v5["X_cen_feats"],
        s1_v5["X_3d"],
        X_mord72,
        s1_v5["X_cfp_svd"][:, :44],
        new6["emb_jazzy_64"][:, :24],
        new6["emb_e3fp_64"][:, :22],
        new6["emb_erg_64"][:, :20],
    ]).astype(np.float32)
    print(f"\n3. Running TabICLv2 (n=8) View 2: tabicl_v5_3d_chiral {X_v2.shape}...")
    run_tabicl_view("tabicl_3d_chiral", X_v2[:n_tr], X_v2[n_tr:], y5_val, y5_exact, y_cls, folds, s1_v5["w_domain"], dev_str, n_estimators=8)

    # TabICLv2 View 3: Super-Stacker fusing 5 OOF Neural/D-MPNN families + 3D + Censor + Chiral + Mordred (~210 cols)
    oof_stack = np.hstack([
        net11["oof_reg"], net11["oof_cls"],
        jazzy_mp["oof_reg"], jazzy_mp["oof_cls"],
        rmlp5["oof_reg"], rmlp5["oof_cls"],
        mp4_chem["oof_reg"], mp4_chem["oof_cls"],
        mp4_mini["oof_reg"], mp4_mini["oof_cls"],
    ]).astype(np.float32)
    te_stack = np.hstack([
        net11["te_reg"], net11["te_cls"],
        jazzy_mp["te_reg"], jazzy_mp["te_cls"],
        rmlp5["te_reg"], rmlp5["te_cls"],
        mp4_chem["te_reg"], mp4_chem["te_cls"],
        mp4_mini["te_reg"], mp4_mini["te_cls"],
    ]).astype(np.float32)
    X_mord56 = select_top_iqr_cols(s1_v4["X_physchem"], n_tr, 56)

    X_v3_tr = np.hstack([
        oof_stack,
        s1_v5["X_priors_clean"][:n_tr],
        s1_v5["X_cen_feats"][:n_tr],
        s1_v5["X_3d"][:n_tr],
        X_mord56[:n_tr],
        s1_v5["X_cfp_svd"][:n_tr, :36],
        new6["emb_jazzy_64"][:n_tr, :20],
        new6["emb_e3fp_64"][:n_tr, :20],
    ]).astype(np.float32)
    X_v3_te = np.hstack([
        te_stack,
        s1_v5["X_priors_clean"][n_tr:],
        s1_v5["X_cen_feats"][n_tr:],
        s1_v5["X_3d"][n_tr:],
        X_mord56[n_tr:],
        s1_v5["X_cfp_svd"][n_tr:, :36],
        new6["emb_jazzy_64"][n_tr:, :20],
        new6["emb_e3fp_64"][n_tr:, :20],
    ]).astype(np.float32)
    print(f"\n4. Running TabICLv2 (n=8) View 3: tabicl_v5_superstack {X_v3_tr.shape}...")
    run_tabicl_view("tabicl_superstack", X_v3_tr, X_v3_te, y5_val, y5_exact, y_cls, folds, s1_v5["w_domain"], dev_str, n_estimators=8)

    print(f"\n✅✅ v5.0 Stage 3 COMPLETE in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
