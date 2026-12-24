#!/usr/bin/env python3
"""
OpenADMET x Phare Bio v5.0 World-#1 Engine — Stage 2 (PyTorch MPS: 11 Foundation MPNNs + Exact-L1 D-MPNN)
Author: Xulin Chen (Leon S Kennedy / @Linxiushen)

STRICTLY ISOLATED FROM LIGHTGBM (prevents macOS OpenMP SIGSEGV).

Part A: Extracts the 6 NEW 3D / Quantum H-Bond / Pharmacophore Pretrained Foundation MPNNs
        across all 9,303 molecules:
  - jazzy__s42.pt     (Quantum H-bond donor/acceptor & hydration free energy MPNN)
  - e3fp__s42.pt      (3D Extended Conformer Fingerprint MPNN)
  - usrcat__s42.pt    (3D Ultrafast Shape + CREDO Atom Recognition MPNN)
  - whim__s42.pt      (3D Directional Shape/Electrostatic WHIM MPNN)
  - erg__s42.pt       (2D Extended Reduced Pharmacophore Graph MPNN)
  - osmordred__s42.pt (1,800-descriptor Mordred MPNN)

Part B: Trains 5-Seed 11-Foundation Exact-Conditional-L1 + Aux-Censor Gated GraphNet
        (regression heads trained 100% on exact '=' rows with domain-weighted L1 so ZERO
         Tobit downward bias; 7 censor heads + hERG 3-class head trained jointly on all 6,514 rows!).

Part C: End-to-End LP-FT Fine-Tuning of Jazzy-ExactL1-DMPNN (jazzy__s42.pt) across all 5
        Official Tanimoto>=0.35 Butina folds (checkpointed per fold!).
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from chemprop import data as cp_data, featurizers as cp_feat, nn as cp_nn
from scipy.stats import spearmanr
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import matthews_corrcoef
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent
FOUND_DIR = BASE_DIR / "data" / "v4_foundation"
CKPT4_DIR = BASE_DIR / "data" / "v4_ckpts"
CKPT5_DIR = BASE_DIR / "data" / "v5_ckpts"
REG_NAMES = ["HLM_CLint", "MDCK-MDR1_Papp", "PPB_fu", "RPTEC_Cytotoxicity"]


def compute_rae(y_true: np.ndarray, y_pred: np.ndarray, w: np.ndarray | None = None) -> float:
    if w is None:
        denom = float(np.sum(np.abs(y_true - np.mean(y_true))))
        return float(np.sum(np.abs(y_true - y_pred)) / denom) if denom > 1e-12 else 0.0
    mu = float(np.sum(w * y_true) / np.sum(w))
    denom = float(np.sum(w * np.abs(y_true - mu)))
    return float(np.sum(w * np.abs(y_true - y_pred)) / denom) if denom > 1e-12 else 0.0


def build_molgraphs(smiles_list: list[str]):
    featurizer = cp_feat.SimpleMoleculeMolGraphFeaturizer()
    return [featurizer(cp_data.MoleculeDatapoint.from_smi(s).mol) for s in smiles_list]


def batch_iter_mgs(mgs: list, indices: np.ndarray, batch_size: int = 256):
    for st in range(0, len(indices), batch_size):
        sub = indices[st : st + batch_size]
        yield sub, cp_data.BatchMolGraph([mgs[int(i)] for i in sub])


def extract_new6_foundations(mgs: list, device: torch.device) -> dict:
    out_p = CKPT5_DIR / "v5_stage2_new6mpnn.npz"
    if out_p.is_file():
        print(f"[SKIP] Loaded existing {out_p.name}")
        d = np.load(out_p)
        return {k: d[k] for k in d.files}

    t0 = time.time()
    n_all = len(mgs)
    all_idx = np.arange(n_all)
    agg = cp_nn.MeanAggregation().to(device)
    res = {}

    for tag, fn in [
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
        res[f"emb_{tag}_64"] = TruncatedSVD(n_components=64, random_state=42).fit_transform(E).astype(np.float32)
        print(f"   [Foundation {tag:9s}] 2048-d -> 64-d SVD ({time.time() - ts:.1f}s)")

    np.savez_compressed(out_p, **res)
    print(f"✅ Extracted all 6 new 3D/Quantum/Pharmacophore MPNNs in {time.time() - t0:.1f}s!")
    return res


class ExactL1AuxCensorNet(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 640, dropout: float = 0.30):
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
        self.reg_head = nn.Linear(hidden, 5)  # Pure exact '=' conditional L1!
        self.cls_head = nn.Linear(hidden, 3)  # hERG_Tier
        self.cen_head = nn.Linear(hidden, 7)  # Auxiliary '<' and '>' censor indicators!

    def forward(self, x: torch.Tensor):
        h = self.stem(x)
        h = self.act(h + self.b1(h))
        h = self.act(h + self.b2(h))
        return self.reg_head(h), self.cls_head(h), self.cen_head(h)


def build_exact_and_censor_targets(s1_v4: dict):
    y_val, y_mod = s1_v4["y_val"], s1_v4["y_mod"]
    h_inh, y_cls = s1_v4["y_herg_inh"], s1_v4["y_herg_cls"]
    n_tr = len(y_val)

    y5_val = np.zeros((n_tr, 5), dtype=np.float32)
    y5_exact = np.zeros((n_tr, 5), dtype=np.float32)
    for k in range(4):
        mk = y_mod[:, k] == 0
        y5_val[mk, k] = y_val[mk, k].astype(np.float32)
        y5_exact[mk, k] = 1.0
    hm = ~np.isnan(h_inh)
    y5_val[hm, 4] = h_inh[hm].astype(np.float32)
    y5_exact[hm, 4] = 1.0

    cen_specs = [(0, -1), (0, 1), (1, -1), (2, -1), (2, 1), (3, -1), (3, 1)]
    y_cen = np.zeros((n_tr, 7), dtype=np.float32)
    m_cen = np.zeros((n_tr, 7), dtype=np.float32)
    for ci, (ep_i, mcode) in enumerate(cen_specs):
        ms = y_mod[:, ep_i] != -9
        m_cen[ms, ci] = 1.0
        y_cen[ms, ci] = (y_mod[ms, ep_i] == mcode).astype(np.float32)

    return y5_val, y5_exact, y_cen, m_cen, y_cls


def run_11mpnn_exactl1_net(s1_v4: dict, zs4: dict, s1_v5: dict, new6: dict, device: torch.device):
    out_p = CKPT5_DIR / "v5_11mpnn_exactl1.npz"
    if out_p.is_file():
        print(f"[SKIP] {out_p.name} exists")
        return

    t0 = time.time()
    X_11 = np.hstack([
        s1_v5["X_priors_clean"],
        s1_v4["X_prior_v2"],
        s1_v5["X_cen_feats"],
        s1_v5["X_3d"],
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
        s1_v5["X_cfp_svd"][:, :64],
    ]).astype(np.float32)

    folds = s1_v4["folds"]
    n_tr = len(folds)
    n_te = len(X_11) - n_tr
    w_dom = np.power(s1_v5["w_domain"], 0.35).astype(np.float32)  # gentle covariate-shift focus

    y5_val, y5_exact, y_cen, m_cen, y_cls = build_exact_and_censor_targets(s1_v4)

    scaler = StandardScaler()
    X_tr = np.clip(scaler.fit_transform(np.nan_to_num(X_11[:n_tr])), -8, 8).astype(np.float32)
    X_te = np.clip(scaler.transform(np.nan_to_num(X_11[n_tr:])), -8, 8).astype(np.float32)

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
    seeds = [42, 2026, 777, 1337, 999]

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
            mdl = ExactL1AuxCensorNet(X_tr.shape[1], hidden=640, dropout=0.32).to(device)
            opt = torch.optim.AdamW(mdl.parameters(), lr=1.0e-3, weight_decay=3.5e-2)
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
                    # Pure exact '=' L1 on regression head -> zero Tobit downward bias!
                    lr_ = (torch.abs(pr - yt_tr[idx]) * me_tr[idx] * wb).sum() / (me_tr[idx] * wb).sum().clamp(min=1.0)
                    lc_ = (ce_fn(pc, yc_tr[idx]) * mc_tr[idx] * wd_tr[idx]).sum() / (mc_tr[idx] * wd_tr[idx]).sum().clamp(min=1.0)
                    lz_ = (bce_fn(pz, yz_tr[idx]) * mz_tr[idx]).sum() / mz_tr[idx].sum().clamp(min=1.0)
                    loss = lr_ + 0.40 * lc_ + 0.22 * lz_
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
                        mc_va = y_cls[va_i] >= 0
                        mcc_va = float(matthews_corrcoef(y_cls[va_i[mc_va]], np.argmax(vc_[mc_va], axis=1)))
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

    raes_u, raes_w = [], []
    for k, ep_name in enumerate(REG_NAMES):
        mk = y5_exact[:, k] > 0.5
        ru = compute_rae(y5_val[mk, k], oof_reg[mk, k])
        rw = compute_rae(y5_val[mk, k], oof_reg[mk, k], s1_v5["w_domain"][mk])
        raes_u.append(ru)
        raes_w.append(rw)
        print(f"   [11-MPNN-ExactL1 · {ep_name:18s}] Official-Butina RAE={ru:.4f} | TestDomain-RAE={rw:.4f} | ρ={spearmanr(y5_val[mk, k], oof_reg[mk, k]).statistic:.4f}")
    mc = y_cls >= 0
    print(f"   🏆 [11-MPNN-ExactL1] Macro-RAE={np.mean(raes_u):.4f} (TestDomain={np.mean(raes_w):.4f}) | hERG MCC={matthews_corrcoef(y_cls[mc], np.argmax(oof_cls[mc], axis=1)):.4f} ({time.time() - t0:.1f}s)")
    np.savez_compressed(out_p, oof_reg=oof_reg, te_reg=te_reg, oof_cls=oof_cls, te_cls=te_cls)


class HybridExactL1DMPNN(nn.Module):
    def __init__(self, pt_path: Path, global_dim: int, hidden: int = 768, dropout: float = 0.25):
        super().__init__()
        ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
        self.mp = cp_nn.BondMessagePassing(**ckpt["hyper_parameters"])
        self.mp.load_state_dict(ckpt["state_dict"])
        self.agg = cp_nn.MeanAggregation()
        self.g_proj = nn.Sequential(nn.Linear(global_dim, 192), nn.LayerNorm(192), nn.SiLU(), nn.Dropout(dropout * 0.5))
        self.stem = nn.Sequential(nn.Linear(2048 + 192, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(dropout))
        self.res = nn.Sequential(
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden),
        )
        self.act = nn.SiLU()
        self.reg_head = nn.Linear(hidden, 5)
        self.cls_head = nn.Linear(hidden, 3)
        self.cen_head = nn.Linear(hidden, 7)

    def forward(self, bmg, x_glob: torch.Tensor):
        h_mol = self.agg(self.mp(bmg), bmg.batch)
        h = self.stem(torch.cat([h_mol, self.g_proj(x_glob)], dim=-1))
        h = self.act(h + self.res(h))
        return self.reg_head(h), self.cls_head(h), self.cen_head(h)


def finetune_jazzy_exactl1_dmpnn(mgs: list, s1_v4: dict, s1_v5: dict, device: torch.device):
    out_p = CKPT5_DIR / "v5_dmpnn_jazzy_exactl1.npz"
    if out_p.is_file():
        print(f"[SKIP] {out_p.name} exists")
        return

    folds = s1_v4["folds"]
    n_tr = len(folds)
    n_te = len(mgs) - n_tr
    te_idx = np.arange(n_tr, n_tr + n_te)

    X_glob_raw = np.hstack([
        s1_v5["X_priors_clean"],
        s1_v4["X_prior_v2"],
        s1_v5["X_cen_feats"],
        s1_v5["X_3d"],
    ]).astype(np.float32)
    scaler = StandardScaler()
    Xg_tr = np.clip(scaler.fit_transform(np.nan_to_num(X_glob_raw[:n_tr])), -8, 8).astype(np.float32)
    Xg_te = np.clip(scaler.transform(np.nan_to_num(X_glob_raw[n_tr:])), -8, 8).astype(np.float32)

    y5_val, y5_exact, y_cen, m_cen, y_cls = build_exact_and_censor_targets(s1_v4)
    w_dom = np.power(s1_v5["w_domain"], 0.35).astype(np.float32)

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
    ce_fn = nn.CrossEntropyLoss(reduction="none")
    bce_fn = nn.BCEWithLogitsLoss(reduction="none")

    # Precompute frozen Jazzy 2048-d embeddings once for 1.5s LP-FT warmup!
    ckpt_j = torch.load(FOUND_DIR / "jazzy__s42.pt", map_location="cpu", weights_only=False)
    mp0 = cp_nn.BondMessagePassing(**ckpt_j["hyper_parameters"])
    mp0.load_state_dict(ckpt_j["state_dict"])
    mp0 = mp0.to(device).eval()
    agg0 = cp_nn.MeanAggregation().to(device)
    H_frozen = np.zeros((len(mgs), 2048), dtype=np.float32)
    with torch.no_grad():
        for sub, bmg in batch_iter_mgs(mgs, np.arange(len(mgs)), 256):
            bmg.to(device)
            H_frozen[sub] = agg0(mp0(bmg), bmg.batch).cpu().numpy()
    del mp0, agg0

    for fold in range(5):
        f_ckpt = CKPT5_DIR / f"v5_dmpnn_jazzy_fold{fold}.npz"
        va_i = np.where(folds == fold)[0]
        if f_ckpt.is_file():
            fc = np.load(f_ckpt)
            oof_reg[va_i] = fc["val_reg"]
            oof_cls[va_i] = fc["val_cls"]
            te_reg += fc["te_reg"] / 5.0
            te_cls += fc["te_cls"] / 5.0
            print(f"   [jazzy_dmpnn fold {fold}] Loaded checkpoint")
            continue

        tf = time.time()
        tr_i = np.where(folds != fold)[0]
        torch.manual_seed(200 + fold)
        np.random.seed(200 + fold)

        mdl = HybridExactL1DMPNN(FOUND_DIR / "jazzy__s42.pt", Xg_tr.shape[1], hidden=768, dropout=0.25).to(device)
        head_params = [p for n, p in mdl.named_parameters() if not n.startswith("mp.")]
        opt_h = torch.optim.AdamW(head_params, lr=1.2e-3, weight_decay=3e-4)

        H_tr_t = torch.tensor(H_frozen[tr_i], device=device)
        Xg_tr_t = torch.tensor(Xg_tr[tr_i], device=device)
        yt_tr_t = torch.tensor(y5_norm[tr_i], device=device)
        me_tr_t = torch.tensor(y5_exact[tr_i], device=device)
        yc_tr_t = torch.tensor(np.maximum(0, y_cls[tr_i]), dtype=torch.long, device=device)
        mc_tr_t = torch.tensor((y_cls[tr_i] >= 0).astype(np.float32), device=device)
        yz_tr_t = torch.tensor(y_cen[tr_i], device=device)
        mz_tr_t = torch.tensor(m_cen[tr_i], device=device)
        wd_tr_t = torch.tensor(w_dom[tr_i], device=device)

        mdl.train()
        for _ in range(32):
            perm = torch.randperm(len(tr_i), device=device)
            for st in range(0, len(tr_i), 256):
                idx = perm[st : st + 256]
                h = mdl.stem(torch.cat([H_tr_t[idx], mdl.g_proj(Xg_tr_t[idx])], dim=-1))
                h = mdl.act(h + mdl.res(h))
                pr, pc, pz = mdl.reg_head(h), mdl.cls_head(h), mdl.cen_head(h)
                wb = wd_tr_t[idx].unsqueeze(-1)
                lr_ = (torch.abs(pr - yt_tr_t[idx]) * me_tr_t[idx] * wb).sum() / (me_tr_t[idx] * wb).sum().clamp(min=1.0)
                lc_ = (ce_fn(pc, yc_tr_t[idx]) * mc_tr_t[idx] * wd_tr_t[idx]).sum() / (mc_tr_t[idx] * wd_tr_t[idx]).sum().clamp(min=1.0)
                lz_ = (bce_fn(pz, yz_tr_t[idx]) * mz_tr_t[idx]).sum() / mz_tr_t[idx].sum().clamp(min=1.0)
                loss = lr_ + 0.38 * lc_ + 0.20 * lz_
                opt_h.zero_grad()
                loss.backward()
                opt_h.step()

        # 4 epochs joint end-to-end unfreeze
        ft_ep = 4
        opt = torch.optim.AdamW(
            [
                {"params": mdl.mp.parameters(), "lr": 7e-5, "weight_decay": 1e-5},
                {"params": head_params, "lr": 2.5e-4, "weight_decay": 2e-4},
            ]
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ft_ep, eta_min=1e-5)
        best_s = 999.0
        best_vr = best_vc = best_tr = best_tc = None

        for ep in range(ft_ep):
            mdl.train()
            perm_np = np.random.permutation(tr_i)
            for sub, bmg in batch_iter_mgs(mgs, perm_np, batch_size=256):
                bmg.to(device)
                xg = torch.tensor(Xg_tr[sub], device=device)
                yt = torch.tensor(y5_norm[sub], device=device)
                me = torch.tensor(y5_exact[sub], device=device)
                yc = torch.tensor(np.maximum(0, y_cls[sub]), dtype=torch.long, device=device)
                mc_ = torch.tensor((y_cls[sub] >= 0).astype(np.float32), device=device)
                yz = torch.tensor(y_cen[sub], device=device)
                mz = torch.tensor(m_cen[sub], device=device)
                wd = torch.tensor(w_dom[sub], device=device)

                pr, pc, pz = mdl(bmg, xg)
                wb = wd.unsqueeze(-1)
                lr_ = (torch.abs(pr - yt) * me * wb).sum() / (me * wb).sum().clamp(min=1.0)
                lc_ = (ce_fn(pc, yc) * mc_ * wd).sum() / (mc_ * wd).sum().clamp(min=1.0)
                lz_ = (bce_fn(pz, yz) * mz).sum() / mz.sum().clamp(min=1.0)
                loss = lr_ + 0.38 * lc_ + 0.20 * lz_
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(mdl.parameters(), 1.5)
                opt.step()
            sched.step()

            mdl.eval()
            vr = np.zeros((len(va_i), 5), dtype=np.float64)
            vc = np.zeros((len(va_i), 3), dtype=np.float64)
            with torch.no_grad():
                for st in range(0, len(va_i), 256):
                    sl = slice(st, min(st + 256, len(va_i)))
                    sub_va = va_i[sl]
                    bmg = cp_data.BatchMolGraph([mgs[int(idx)] for idx in sub_va])
                    bmg.to(device)
                    pr, pc, _ = mdl(bmg, torch.tensor(Xg_tr[sub_va], device=device))
                    vr[sl] = pr.cpu().numpy() * sd[None, :] + mu[None, :]
                    vc[sl] = torch.softmax(pc, dim=-1).cpu().numpy()
            raes = [compute_rae(y5_val[va_i[y5_exact[va_i, k] > 0.5], k], vr[y5_exact[va_i, k] > 0.5, k]) for k in range(4)]
            mcc_va = float(matthews_corrcoef(y_cls[va_i[y_cls[va_i] >= 0]], np.argmax(vc[y_cls[va_i] >= 0], axis=1)))
            combo = float(np.mean(raes)) - 0.16 * mcc_va
            if combo < best_s:
                best_s = combo
                best_vr, best_vc = vr, vc
                tr_p = np.zeros((n_te, 5), dtype=np.float64)
                tc_p = np.zeros((n_te, 3), dtype=np.float64)
                with torch.no_grad():
                    for st in range(0, n_te, 256):
                        sl = slice(st, min(st + 256, n_te))
                        sub_te = te_idx[sl]
                        bmg = cp_data.BatchMolGraph([mgs[int(idx)] for idx in sub_te])
                        bmg.to(device)
                        pr, pc, _ = mdl(bmg, torch.tensor(Xg_te[sl], device=device))
                        tr_p[sl] = pr.cpu().numpy() * sd[None, :] + mu[None, :]
                        tc_p[sl] = torch.softmax(pc, dim=-1).cpu().numpy()
                best_tr, best_tc = tr_p, tc_p

        fr = [compute_rae(y5_val[va_i[y5_exact[va_i, k] > 0.5], k], best_vr[y5_exact[va_i, k] > 0.5, k]) for k in range(4)]
        fm = float(matthews_corrcoef(y_cls[va_i[y_cls[va_i] >= 0]], np.argmax(best_vc[y_cls[va_i] >= 0], axis=1)))
        print(f"   [jazzy_dmpnn fold {fold}] Official-Butina ExactL1 Macro-RAE={np.mean(fr):.4f} | hERG MCC={fm:.4f} ({time.time() - tf:.1f}s)")
        np.savez_compressed(f_ckpt, val_reg=best_vr, val_cls=best_vc, te_reg=best_tr, te_cls=best_tc)
        oof_reg[va_i] = best_vr
        oof_cls[va_i] = best_vc
        te_reg += best_tr / 5.0
        te_cls += best_tc / 5.0

    raes = []
    for k, ep_name in enumerate(REG_NAMES):
        mk = y5_exact[:, k] > 0.5
        r = compute_rae(y5_val[mk, k], oof_reg[mk, k])
        raes.append(r)
        print(f"   🏆 [Jazzy-ExactL1-DMPNN · {ep_name:18s}] Official-Butina RAE={r:.4f} | ρ={spearmanr(y5_val[mk, k], oof_reg[mk, k]).statistic:.4f}")
    mc = y_cls >= 0
    print(f"   🏆 [Jazzy-ExactL1-DMPNN FULL] Macro-RAE={np.mean(raes):.4f} | hERG MCC={matthews_corrcoef(y_cls[mc], np.argmax(oof_cls[mc], axis=1)):.4f}")
    np.savez_compressed(out_p, oof_reg=oof_reg, te_reg=te_reg, oof_cls=oof_cls, te_cls=te_cls)


def main() -> None:
    t0 = time.time()
    CKPT5_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    s1_v4_npz = np.load(CKPT4_DIR / "v4_stage1.npz")
    s1_v4 = {k: s1_v4_npz[k] for k in s1_v4_npz.files}
    zs4_npz = np.load(CKPT4_DIR / "v4_stage2_zeroshot.npz")
    zs4 = {k: zs4_npz[k] for k in zs4_npz.files}
    s1_v5_npz = np.load(CKPT5_DIR / "v5_stage1.npz")
    s1_v5 = {k: s1_v5_npz[k] for k in s1_v5_npz.files}
    meta = json.loads((CKPT4_DIR / "v4_smiles.json").read_text(encoding="utf-8"))

    print("1. Pre-building 9,303 molecular graphs...")
    mgs = build_molgraphs(meta["all_smiles"])

    print("2. Part A — Extracting 6 NEW 3D / Jazzy / ERG / OSMordred Foundation MPNNs...")
    new6 = extract_new6_foundations(mgs, device)

    print("\n3. Part B — Training 5-Seed 11-Foundation Exact-Conditional-L1 + Aux-Censor GraphNet...")
    run_11mpnn_exactl1_net(s1_v4, zs4, s1_v5, new6, device)

    print("\n4. Part C — End-to-End LP-FT Fine-Tuning of Jazzy-ExactL1-DMPNN (5-Fold Official Butina)...")
    finetune_jazzy_exactl1_dmpnn(mgs, s1_v4, s1_v5, device)

    print(f"\n✅✅ v5.0 Stage 2 COMPLETE in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
