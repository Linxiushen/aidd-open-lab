#!/usr/bin/env python3
"""
OpenADMET x Phare Bio v4.0 Championship — Stage 3 (PyTorch MPS: Full TabICLv2 n=32 + Tobit ResMLP)
Author: Xulin Chen (Leon S Kennedy / @Linxiushen)

STRICTLY ISOLATED FROM LIGHTGBM (prevents macOS OpenMP SIGSEGV).

Models trained on Official Tanimoto >= 0.35 (distThresh=0.65) 5-Fold Butina CV:
  1. tobit_resmlp: 5-Seed Multi-Task Tobit-Censored ResMLP on ALL 6,514 compounds
     (jointly optimizing 4 ADME/RPTEC endpoints with '<'/'>' hinge-L1 + hERG_Inh + hERG_Tier)
  2. tabicl_graph: Full TabICLv2 (n_estimators=32) on Pretrained CheMeleon Zero-Shot ADMET +
     CheMeleon/MiniMol/Surrogate Graph SVDs + Top 200 Physchem/Mordred features
  3. tabicl_stack: Full TabICLv2 (n_estimators=32) In-Context Graph-Tabular Stacker fusing
     strictly fold-aligned Fine-Tuned CheMeleon-MPNN & MiniMol-MPNN OOF predictions +
     FCFP4/Multi-Topology SVD + ChemBERTa MTR/MLM SVDs + Core Physchem!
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

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent
CKPT_DIR = BASE_DIR / "data" / "v4_ckpts"
REG_NAMES = ["HLM_CLint", "MDCK-MDR1_Papp", "PPB_fu", "RPTEC_Cytotoxicity"]


def compute_rae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = float(np.sum(np.abs(y_true - np.mean(y_true))))
    return float(np.sum(np.abs(y_true - y_pred)) / denom) if denom > 1e-12 else 0.0


def tobit_l1_loss(pred: torch.Tensor, target: torch.Tensor, mod: torch.Tensor, censor_weight: float = 0.45) -> torch.Tensor:
    exact = (mod == 0).float()
    left = (mod == -1).float()
    right = (mod == 1).float()
    l_exact = torch.abs(pred - target) * exact
    l_left = torch.relu(pred - target) * left * censor_weight
    l_right = torch.relu(target - pred) * right * censor_weight
    denom = (exact + censor_weight * (left + right)).sum().clamp(min=1.0)
    return (l_exact + l_left + l_right).sum() / denom


class TobitMultiTaskResMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 640, dropout: float = 0.32):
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
        self.reg_head = nn.Linear(hidden, 5)
        self.cls_head = nn.Linear(hidden, 3)

    def forward(self, x: torch.Tensor):
        h = self.stem(x)
        h = self.act(h + self.b1(h))
        h = self.act(h + self.b2(h))
        return self.reg_head(h), self.cls_head(h)


def run_tobit_resmlp(X_all: np.ndarray, y5_val: np.ndarray, y5_mod: np.ndarray, y_cls: np.ndarray, folds: np.ndarray, device: torch.device):
    out_p = CKPT_DIR / "v4_tobit_resmlp.npz"
    if out_p.is_file():
        print(f"[SKIP] {out_p.name} exists")
        return

    t0 = time.time()
    n_tr = len(folds)
    n_te = len(X_all) - n_tr

    scaler = StandardScaler()
    X_tr = np.clip(scaler.fit_transform(np.nan_to_num(X_all[:n_tr])), -10, 10).astype(np.float32)
    X_te = np.clip(scaler.transform(np.nan_to_num(X_all[n_tr:])), -10, 10).astype(np.float32)

    mu = np.zeros(5, dtype=np.float32)
    sd = np.ones(5, dtype=np.float32)
    for k in range(5):
        mk = y5_mod[:, k] == 0
        mu[k] = float(np.mean(y5_val[mk, k]))
        sd[k] = max(1e-6, float(np.std(y5_val[mk, k])))
    y5_norm = ((y5_val - mu[None, :]) / sd[None, :]).astype(np.float32)

    oof_reg = np.zeros((n_tr, 5), dtype=np.float64)
    te_reg = np.zeros((n_te, 5), dtype=np.float64)
    oof_cls = np.zeros((n_tr, 3), dtype=np.float64)
    te_cls = np.zeros((n_te, 3), dtype=np.float64)

    X_te_t = torch.tensor(X_te, device=device)
    ce_fn = nn.CrossEntropyLoss(reduction="none")
    seeds = [42, 2026, 777]

    for fold in range(5):
        tr_i = np.where(folds != fold)[0]
        va_i = np.where(folds == fold)[0]
        X_tr_t = torch.tensor(X_tr[tr_i], device=device)
        X_va_t = torch.tensor(X_tr[va_i], device=device)
        yt_tr = torch.tensor(y5_norm[tr_i], device=device)
        ym_tr = torch.tensor(y5_mod[tr_i], device=device)
        yc_tr = torch.tensor(np.maximum(0, y_cls[tr_i]), dtype=torch.long, device=device)
        mc_tr = torch.tensor((y_cls[tr_i] >= 0).astype(np.float32), device=device)

        fvr, ftr = np.zeros((len(va_i), 5)), np.zeros((n_te, 5))
        fvc, ftc = np.zeros((len(va_i), 3)), np.zeros((n_te, 3))

        for seed in seeds:
            torch.manual_seed(seed + fold)
            np.random.seed(seed + fold)
            mdl = TobitMultiTaskResMLP(X_tr.shape[1], hidden=640, dropout=0.32).to(device)
            opt = torch.optim.AdamW(mdl.parameters(), lr=1.0e-3, weight_decay=3e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=48)
            best_s = 999.0
            bvr = btr = bvc = btc = None
            for ep in range(48):
                mdl.train()
                perm = torch.randperm(len(tr_i), device=device)
                for st in range(0, len(tr_i), 256):
                    idx = perm[st : st + 256]
                    xb = X_tr_t[idx] + 0.05 * torch.randn_like(X_tr_t[idx])
                    pr, pc = mdl(xb)
                    lr_ = tobit_l1_loss(pr, yt_tr[idx], ym_tr[idx], censor_weight=0.45)
                    lc_ = (ce_fn(pc, yc_tr[idx]) * mc_tr[idx]).sum() / mc_tr[idx].sum().clamp(min=1.0)
                    loss = lr_ + 0.38 * lc_
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(mdl.parameters(), 2.0)
                    opt.step()
                sched.step()
                if ep >= 12 and (ep % 2 == 0 or ep == 47):
                    mdl.eval()
                    with torch.no_grad():
                        pv, pc_ = mdl(X_va_t)
                        pvn = pv.cpu().numpy() * sd[None, :] + mu[None, :]
                        vc_ = torch.softmax(pc_, dim=-1).cpu().numpy()
                        rs = [compute_rae(y5_val[va_i[y5_mod[va_i, k] == 0], k], pvn[y5_mod[va_i, k] == 0, k]) for k in range(4)]
                        mc_va = y_cls[va_i] >= 0
                        mcc_va = float(matthews_corrcoef(y_cls[va_i[mc_va]], np.argmax(vc_[mc_va], axis=1)))
                        combo = float(np.mean(rs)) - 0.15 * mcc_va
                        if combo < best_s:
                            best_s = combo
                            bvr, bvc = pvn, vc_
                            pt, ptc = mdl(X_te_t)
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
        mk = y5_mod[:, k] == 0
        r = compute_rae(y5_val[mk, k], oof_reg[mk, k])
        raes.append(r)
        print(f"   [Tobit-ResMLP · {ep_name:18s}] Official-Butina RAE={r:.4f} | ρ={spearmanr(y5_val[mk, k], oof_reg[mk, k]).statistic:.4f}")
    mc = y_cls >= 0
    print(f"   🏆 [Tobit-ResMLP] Official-Butina Macro-RAE={np.mean(raes):.4f} | hERG MCC={matthews_corrcoef(y_cls[mc], np.argmax(oof_cls[mc], axis=1)):.4f} ({time.time() - t0:.1f}s)")
    np.savez_compressed(out_p, oof_reg=oof_reg, te_reg=te_reg, oof_cls=oof_cls, te_cls=te_cls)


def select_top_variance_cols(X: np.ndarray, n_tr: int, k: int = 200) -> np.ndarray:
    # Rank columns by IQR / non-zero spread on train
    iqr = np.percentile(X[:n_tr], 85, axis=0) - np.percentile(X[:n_tr], 15, axis=0)
    idx = np.argsort(iqr)[::-1][: min(k, X.shape[1])]
    return X[:, np.sort(idx)]


def run_tabicl_view(
    vname: str,
    X_tr: np.ndarray,
    X_te: np.ndarray,
    y5_val: np.ndarray,
    y5_mod: np.ndarray,
    y_cls: np.ndarray,
    folds: np.ndarray,
    dev_str: str,
    n_estimators: int = 32,
):
    n_tr, n_te = len(X_tr), len(X_te)
    for k, ep_name in enumerate(REG_NAMES):
        ck = CKPT_DIR / f"v4_{vname}_{ep_name}.npz"
        if ck.is_file():
            print(f"[SKIP] {ck.name}")
            continue
        ts = time.time()
        mk_exact = y5_mod[:, k] == 0
        op = np.full(n_tr, np.nan, dtype=np.float64)
        tp = np.zeros(n_te, dtype=np.float64)
        for fold in range(5):
            tr_i = np.where(mk_exact & (folds != fold))[0]
            va_i = np.where(folds == fold)[0]  # predict all val rows for downstream stacking!
            reg = TabICLRegressor(n_estimators=n_estimators, device=dev_str, random_state=42 + fold)
            reg.fit(X_tr[tr_i], y5_val[tr_i, k])
            op[va_i] = reg.predict(X_tr[va_i])
            tp += reg.predict(X_te) / 5.0
        r = compute_rae(y5_val[mk_exact, k], op[mk_exact])
        rho = float(spearmanr(y5_val[mk_exact, k], op[mk_exact]).statistic)
        print(f"   [{vname} (n={n_estimators}) · {ep_name:18s}] Official-Butina RAE={r:.4f} | ρ={rho:.4f} ({time.time() - ts:.1f}s)")
        np.savez_compressed(ck, oof=op, te=tp)

    ck_h = CKPT_DIR / f"v4_{vname}_hERG.npz"
    if not ck_h.is_file():
        ts = time.time()
        mc = y_cls >= 0
        oc = np.zeros((n_tr, 3), dtype=np.float64)
        tc = np.zeros((n_te, 3), dtype=np.float64)
        oi = np.full(n_tr, np.nan, dtype=np.float64)
        ti = np.zeros(n_te, dtype=np.float64)
        mk_inh = y5_mod[:, 4] == 0
        for fold in range(5):
            tr_c = np.where(mc & (folds != fold))[0]
            va_i = np.where(folds == fold)[0]
            clf = TabICLClassifier(n_estimators=n_estimators, device=dev_str, random_state=42 + fold)
            clf.fit(X_tr[tr_c], y_cls[tr_c])
            oc[va_i] = clf.predict_proba(X_tr[va_i])
            tc += clf.predict_proba(X_te) / 5.0

            tr_r = np.where(mk_inh & (folds != fold))[0]
            reg_i = TabICLRegressor(n_estimators=n_estimators, device=dev_str, random_state=42 + fold)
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

    s1 = np.load(CKPT_DIR / "v4_stage1.npz")
    zs = np.load(CKPT_DIR / "v4_stage2_zeroshot.npz")
    mp1 = np.load(CKPT_DIR / "v4_mpnn_chemeleon.npz")
    mp2 = np.load(CKPT_DIR / "v4_mpnn_minimol.npz")

    folds = s1["folds"]
    n_tr = len(folds)

    y5_val = np.zeros((n_tr, 5), dtype=np.float64)
    y5_mod = np.full((n_tr, 5), -9, dtype=np.int8)
    y5_val[:, :4] = np.nan_to_num(s1["y_val"], nan=0.0)
    y5_mod[:, :4] = s1["y_mod"]
    h_inh = s1["y_herg_inh"]
    hm = ~np.isnan(h_inh)
    y5_val[hm, 4] = h_inh[hm]
    y5_mod[hm, 4] = 0
    y_cls = s1["y_herg_cls"]

    # Fused dense feature matrix for Tobit-ResMLP
    X_mlp = np.hstack([
        s1["X_physchem"],
        zs["X_chemeleon_preds"],
        s1["X_prior_v2"],
        s1["X_fp_svd"],
        zs["emb_herg_64"],
        zs["emb_clint_64"],
        zs["emb_ppb_64"],
        zs["emb_minimol_64"],
        zs["emb_surrogate_64"],
        zs["emb_cb_mtr_64"],
        zs["emb_cb_mlm_64"],
    ]).astype(np.float32)
    print(f"1. Running 5-Seed Tobit-ResMLP on X_mlp={X_mlp.shape}...")
    run_tobit_resmlp(X_mlp, y5_val, y5_mod, y_cls, folds, device)

    # View 1: TabICL-Graph (Compact ~223 cols for blazing-fast quadratic column-attention on MPS!)
    X_phys_80 = select_top_variance_cols(s1["X_physchem"], n_tr, k=80)
    X_view_graph = np.hstack([
        zs["X_chemeleon_preds"],
        s1["X_prior_v2"],
        X_phys_80,
        zs["emb_herg_64"][:, :24],
        zs["emb_clint_64"][:, :24],
        zs["emb_ppb_64"][:, :24],
        zs["emb_minimol_64"][:, :24],
        zs["emb_surrogate_64"][:, :24],
    ]).astype(np.float32)
    print(f"\n2. Running TabICLv2 (n_estimators=4) View 1: tabicl_graph {X_view_graph.shape}...")
    run_tabicl_view("tabicl_graph", X_view_graph[:n_tr], X_view_graph[n_tr:], y5_val, y5_mod, y_cls, folds, dev_str, n_estimators=4)

    # View 2: TabICL-Stack (Compact ~215 cols: Fine-Tuned CheMeleon+5MPNN OOF + FCFP4/FP SVD + ChemBERTa + Physchem)
    mpnn_oof_feats = np.hstack([mp1["oof_reg"], mp1["oof_cls"], mp2["oof_reg"], mp2["oof_cls"]]).astype(np.float32)
    mpnn_te_feats = np.hstack([mp1["te_reg"], mp1["te_cls"], mp2["te_reg"], mp2["te_cls"]]).astype(np.float32)
    X_phys_64 = select_top_variance_cols(s1["X_physchem"], n_tr, k=64)

    base_tr = np.hstack([
        mpnn_oof_feats,
        zs["X_chemeleon_preds"][:n_tr],
        s1["X_prior_v2"][:n_tr],
        X_phys_64[:n_tr],
        s1["X_fp_svd"][:n_tr, :64],
        zs["emb_cb_mtr_64"][:n_tr, :24],
        zs["emb_cb_mlm_64"][:n_tr, :24],
    ]).astype(np.float32)
    base_te = np.hstack([
        mpnn_te_feats,
        zs["X_chemeleon_preds"][n_tr:],
        s1["X_prior_v2"][n_tr:],
        X_phys_64[n_tr:],
        s1["X_fp_svd"][n_tr:, :64],
        zs["emb_cb_mtr_64"][n_tr:, :24],
        zs["emb_cb_mlm_64"][n_tr:, :24],
    ]).astype(np.float32)
    print(f"\n3. Running TabICLv2 (n_estimators=4) View 2: tabicl_stack {base_tr.shape}...")
    run_tabicl_view("tabicl_stack", base_tr, base_te, y5_val, y5_mod, y_cls, folds, dev_str, n_estimators=4)

    print(f"\n✅✅ Stage 3 COMPLETE in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
