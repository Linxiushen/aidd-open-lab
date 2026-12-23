#!/usr/bin/env python3
"""
OpenADMET x Phare Bio v4.0 — Stage 2B: Fast 5-Foundation Graph-Tobit Network (~25s on M5 MPS!)
Author: Xulin Chen (Leon S Kennedy / @Linxiushen)

Reads ALREADY-EXTRACTED v4_stage2_zeroshot.npz (CheMeleon-hERG + CheMeleon-CLint + CheMeleon-PPB +
MiniMol + Surrogate-ADME graph embeddings + 9 zero-shot ChEMBL predictions + 10 v2 priors) in 0.1s!
Trains a 3-Seed Pure-Graph Multi-Task Tobit-Censored Residual Network across Official Tanimoto>=0.35
5-Fold Butina CV, saving data/v4_ckpts/v4_mpnn_minimol.npz!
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

from v4_stage2_mpnn_foundation import (
    REG_NAMES,
    build_complete_censor_targets,
    compute_rae,
    tobit_l1_loss,
)

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent
CKPT_DIR = BASE_DIR / "data" / "v4_ckpts"


class PureGraphTobitNet(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 512, dropout: float = 0.30):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.b1 = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
        )
        self.b2 = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
        )
        self.act = nn.SiLU()
        self.reg_head = nn.Linear(hidden, 5)
        self.cls_head = nn.Linear(hidden, 3)

    def forward(self, x: torch.Tensor):
        h = self.stem(x)
        h = self.act(h + self.b1(h))
        h = self.act(h + self.b2(h))
        return self.reg_head(h), self.cls_head(h)


def main() -> None:
    out_p = CKPT_DIR / "v4_mpnn_minimol.npz"
    if out_p.is_file():
        print(f"[SKIP] {out_p.name} exists")
        return

    t0 = time.time()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    s1_npz = np.load(CKPT_DIR / "v4_stage1.npz")
    s1 = {k: s1_npz[k] for k in s1_npz.files}
    zs = np.load(CKPT_DIR / "v4_stage2_zeroshot.npz")

    X_graph = np.hstack([
        zs["X_chemeleon_preds"],
        s1["X_prior_v2"],
        zs["emb_herg_64"],
        zs["emb_clint_64"],
        zs["emb_ppb_64"],
        zs["emb_minimol_64"],
        zs["emb_surrogate_64"],
        zs["emb_cb_mtr_64"],
        zs["emb_cb_mlm_64"],
    ]).astype(np.float32)
    print(f"[Stage 2B] Loaded Pure-Graph+LM Foundation Matrix {X_graph.shape} in {time.time() - t0:.2f}s (device={device})")

    folds = s1["folds"]
    n_tr = len(folds)
    n_te = len(X_graph) - n_tr
    y5_val, y5_mod = build_complete_censor_targets(s1)
    y_cls = s1["y_herg_cls"]

    scaler = StandardScaler()
    X_tr = np.clip(scaler.fit_transform(np.nan_to_num(X_graph[:n_tr])), -8, 8).astype(np.float32)
    X_te = np.clip(scaler.transform(np.nan_to_num(X_graph[n_tr:])), -8, 8).astype(np.float32)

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
            mdl = PureGraphTobitNet(X_tr.shape[1], hidden=512, dropout=0.30).to(device)
            opt = torch.optim.AdamW(mdl.parameters(), lr=1.1e-3, weight_decay=3e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=44)
            best_s = 999.0
            bvr = btr = bvc = btc = None
            for ep in range(44):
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
                if ep >= 10 and (ep % 2 == 0 or ep == 43):
                    mdl.eval()
                    with torch.no_grad():
                        pv, pc_ = mdl(X_va_t)
                        pvn = pv.cpu().numpy() * sd[None, :] + mu[None, :]
                        vc_ = torch.softmax(pc_, dim=-1).cpu().numpy()
                        rs = [compute_rae(y5_val[va_i[y5_mod[va_i, k] == 0], k], pvn[y5_mod[va_i, k] == 0, k]) for k in range(4)]
                        mc_va = y_cls[va_i] >= 0
                        mcc_va = float(matthews_corrcoef(y_cls[va_i[mc_va]], np.argmax(vc_[mc_va], axis=1)))
                        combo = float(np.mean(rs)) - 0.16 * mcc_va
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
        print(f"   [5-MPNN-Tobit · {ep_name:18s}] Official-Butina RAE={r:.4f} | ρ={spearmanr(y5_val[mk, k], oof_reg[mk, k]).statistic:.4f}")
    mc = y_cls >= 0
    print(f"   🏆 [5-MPNN-Tobit FULL OOF] Official-Butina Macro-RAE={np.mean(raes):.4f} | hERG MCC={matthews_corrcoef(y_cls[mc], np.argmax(oof_cls[mc], axis=1)):.4f} ({time.time() - t0:.1f}s)")
    np.savez_compressed(out_p, oof_reg=oof_reg, te_reg=te_reg, oof_cls=oof_cls, te_cls=te_cls)


if __name__ == "__main__":
    main()
