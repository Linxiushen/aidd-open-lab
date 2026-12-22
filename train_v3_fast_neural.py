"""
Phare Bio v3.0 快速断点保存版 Neural + TabICLv2 (Apple M5 MPS GPU, ~3分钟)
每个模型完成立刻落盘至 data/pharebio/ckpts/，零进度丢失！
"""

from __future__ import annotations

import csv
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import spearmanr
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import matthews_corrcoef
from sklearn.preprocessing import StandardScaler
from tabicl import TabICLClassifier, TabICLRegressor

BASE_DIR = Path(__file__).resolve().parent
PHARE_DIR = BASE_DIR / "data" / "pharebio"
CKPT_DIR = PHARE_DIR / "ckpts"

REG_ENDPOINTS = [
    ("HLM_CLint", True),
    ("MDCK-MDR1_Papp", True),
    ("PPB_fu", True),
    ("RPTEC_Cytotoxicity", False),
]


def compute_rae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = float(np.sum(np.abs(y_true - np.mean(y_true))))
    return float(np.sum(np.abs(y_true - y_pred)) / denom) if denom > 1e-12 else 0.0


class MultiTaskADMETResMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 512, dropout: float = 0.30) -> None:
        super().__init__()
        self.stem = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(dropout))
        self.b1 = nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.LayerNorm(hidden))
        self.b2 = nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.LayerNorm(hidden))
        self.act = nn.SiLU()
        self.reg_head = nn.Linear(hidden, 5)
        self.cls_head = nn.Linear(hidden, 3)
        self.cen_head = nn.Linear(hidden, 7)

    def forward(self, x: torch.Tensor):
        h = self.stem(x)
        h = self.act(h + self.b1(h))
        h = self.act(h + self.b2(h))
        return self.reg_head(h), self.cls_head(h), self.cen_head(h)


def run_resmlp(X_mlp, y_reg, reg_mask, y_cls, cls_mask, y_cen, cen_mask, folds, device):
    ck = CKPT_DIR / "neural_resmlp.npz"
    if ck.is_file():
        print("[跳过已存在] neural_resmlp.npz")
        return
    t0 = time.time()
    n_tr, n_te = len(folds), len(X_mlp) - len(folds)
    scaler = StandardScaler()
    X_tr_s = np.clip(scaler.fit_transform(np.nan_to_num(X_mlp[:n_tr])), -10, 10).astype(np.float32)
    X_te_s = np.clip(scaler.transform(np.nan_to_num(X_mlp[n_tr:])), -10, 10).astype(np.float32)

    mu = np.zeros(5, dtype=np.float32)
    sd = np.ones(5, dtype=np.float32)
    yr_norm = np.zeros_like(y_reg, dtype=np.float32)
    for k in range(5):
        mk = reg_mask[:, k] > 0.5
        mu[k] = float(np.mean(y_reg[mk, k]))
        sd[k] = max(1e-6, float(np.std(y_reg[mk, k])))
        yr_norm[mk, k] = (y_reg[mk, k] - mu[k]) / sd[k]

    oof_reg = np.zeros((n_tr, 5), dtype=np.float64)
    te_reg = np.zeros((n_te, 5), dtype=np.float64)
    oof_cls = np.zeros((n_tr, 3), dtype=np.float64)
    te_cls = np.zeros((n_te, 3), dtype=np.float64)

    X_te_t = torch.tensor(X_te_s, device=device)
    ce_fn = nn.CrossEntropyLoss(reduction="none")
    bce_fn = nn.BCEWithLogitsLoss(reduction="none")
    seeds = [42, 2026, 777]

    for fold in range(5):
        tr_i = np.where(folds != fold)[0]
        va_i = np.where(folds == fold)[0]
        X_tr_t = torch.tensor(X_tr_s[tr_i], device=device)
        X_va_t = torch.tensor(X_tr_s[va_i], device=device)
        yr_tr_t = torch.tensor(yr_norm[tr_i], device=device)
        mr_tr_t = torch.tensor(reg_mask[tr_i], device=device)
        yc_tr_t = torch.tensor(np.maximum(0, y_cls[tr_i]), dtype=torch.long, device=device)
        mc_tr_t = torch.tensor(cls_mask[tr_i], device=device)
        yz_tr_t = torch.tensor(y_cen[tr_i], device=device)
        mz_tr_t = torch.tensor(cen_mask[tr_i], device=device)
        yr_va_np, mr_va_np = y_reg[va_i, :4], reg_mask[va_i, :4]

        fvr, ftr = np.zeros((len(va_i), 5)), np.zeros((n_te, 5))
        fvc, ftc = np.zeros((len(va_i), 3)), np.zeros((n_te, 3))

        for seed in seeds:
            torch.manual_seed(seed + fold)
            np.random.seed(seed + fold)
            mdl = MultiTaskADMETResMLP(X_tr_s.shape[1], hidden=512, dropout=0.30).to(device)
            opt = torch.optim.AdamW(mdl.parameters(), lr=1.2e-3, weight_decay=2.5e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=44)
            best_s = 999.0
            bvr = btr = bvc = btc = None
            for ep in range(44):
                mdl.train()
                perm = torch.randperm(len(tr_i), device=device)
                for st in range(0, len(tr_i), 256):
                    idx = perm[st : st + 256]
                    xb = X_tr_t[idx] + 0.06 * torch.randn_like(X_tr_t[idx])
                    pr, pc, pz = mdl(xb)
                    lr_ = (torch.abs(pr - yr_tr_t[idx]) * mr_tr_t[idx]).sum() / mr_tr_t[idx].sum().clamp(min=1.0)
                    lc_ = (ce_fn(pc, yc_tr_t[idx]) * mc_tr_t[idx]).sum() / mc_tr_t[idx].sum().clamp(min=1.0)
                    lz_ = (bce_fn(pz, yz_tr_t[idx]) * mz_tr_t[idx]).sum() / mz_tr_t[idx].sum().clamp(min=1.0)
                    loss = lr_ + 0.45 * lc_ + 0.25 * lz_
                    opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(mdl.parameters(), 2.0); opt.step()
                sched.step()
                if ep >= 12 and (ep % 2 == 0 or ep == 43):
                    mdl.eval()
                    with torch.no_grad():
                        pv, pc_, _ = mdl(X_va_t)
                        pvn = pv.cpu().numpy() * sd[None, :] + mu[None, :]
                        rs = [compute_rae(yr_va_np[mr_va_np[:, k] > 0.5, k], pvn[mr_va_np[:, k] > 0.5, k]) for k in range(4)]
                        m_r = float(np.mean(rs))
                        if m_r < best_s:
                            best_s = m_r
                            bvr = pvn
                            bvc = torch.softmax(pc_, dim=-1).cpu().numpy()
                            pt, ptc, _ = mdl(X_te_t)
                            btr = pt.cpu().numpy() * sd[None, :] + mu[None, :]
                            btc = torch.softmax(ptc, dim=-1).cpu().numpy()
            fvr += bvr / len(seeds); ftr += btr / len(seeds)
            fvc += bvc / len(seeds); ftc += btc / len(seeds)
        oof_reg[va_i] = fvr; te_reg += ftr / 5.0
        oof_cls[va_i] = fvc; te_cls += ftc / 5.0

    save_kw = {"oof_hERG_inh": oof_reg[:, 4], "te_hERG_inh": te_reg[:, 4], "oof_hERG_cls": oof_cls, "te_hERG_cls": te_cls}
    raes = []
    for k, (ep, _) in enumerate(REG_ENDPOINTS):
        mk = reg_mask[:, k] > 0.5
        r = compute_rae(y_reg[mk, k], oof_reg[mk, k])
        raes.append(r)
        print(f"   [ResMLP-MT · {ep:18s}] RAE={r:.4f} | ρ={spearmanr(y_reg[mk, k], oof_reg[mk, k]).statistic:.4f}")
        save_kw[f"oof_{ep}"] = oof_reg[:, k]
        save_kw[f"te_{ep}"] = te_reg[:, k]
    mc = cls_mask > 0.5
    print(f"   [ResMLP-MT] Macro RAE={np.mean(raes):.4f} | hERG MCC={matthews_corrcoef(y_cls[mc], np.argmax(oof_cls[mc], axis=1)):.4f} ({time.time() - t0:.1f}s)")
    np.savez_compressed(ck, **save_kw)


def main() -> None:
    t0 = time.time()
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    dev_str = "mps" if torch.backends.mps.is_available() else "cpu"

    sa = np.load(PHARE_DIR / "v3_stage_a.npz")
    sb = np.load(PHARE_DIR / "v3_stage_b_lm.npz")
    X_rdkit, X_fp_svd, X_prior, folds, raw_mods = sa["X_rdkit_all"], sa["X_fp_svd"], sa["X_prior"], sa["butina_folds"], sa["raw_mods"]
    n_tr = len(folds)
    n_te = len(X_rdkit) - n_tr

    cb_mtr_64 = TruncatedSVD(n_components=64, random_state=42).fit_transform(sb["cb_mtr"]).astype(np.float32)
    cb_mlm_64 = TruncatedSVD(n_components=64, random_state=42).fit_transform(sb["cb_mlm"]).astype(np.float32)

    X_mlp = np.hstack([X_rdkit, X_prior, X_fp_svd, cb_mtr_64, cb_mlm_64]).astype(np.float32)
    X_view_a = np.hstack([X_rdkit, X_prior, cb_mtr_64]).astype(np.float32)
    X_view_b = np.hstack([X_rdkit, X_prior, X_fp_svd[:, :64], cb_mlm_64]).astype(np.float32)

    with (PHARE_DIR / "pharebio_train.csv").open("r", encoding="utf-8") as f:
        train_rows = list(csv.DictReader(f))

    y_reg = np.zeros((n_tr, 5), dtype=np.float64)
    reg_mask = np.zeros((n_tr, 5), dtype=np.float32)
    for k, (ep, is_l10) in enumerate(REG_ENDPOINTS):
        for i, r in enumerate(train_rows):
            vs = (r.get(ep) or "").strip()
            if vs:
                try:
                    v = float(vs)
                    if math.isfinite(v) and (not is_l10 or v > 0):
                        y_reg[i, k] = math.log10(v) if is_l10 else v
                        reg_mask[i, k] = 1.0
                except ValueError:
                    pass

    y_cls = np.full(n_tr, -1, dtype=np.int64)
    cls_mask = np.zeros(n_tr, dtype=np.float32)
    for i, r in enumerate(train_rows):
        ts = (r.get("hERG_Tier") or "").strip()
        ins = (r.get("hERG_Inhibition") or "").strip()
        if ts:
            tv = int(float(ts))
            y_cls[i] = tv; cls_mask[i] = 1.0
            iv = float(ins) if ins else (12.0 if tv == 0 else (50.0 if tv == 1 else 86.0))
            y_reg[i, 4] = max(-30.0, min(130.0, iv)); reg_mask[i, 4] = 1.0

    cen_specs = [(0, -1), (0, 1), (1, -1), (2, -1), (2, 1), (3, -1), (3, 1)]
    y_cen = np.zeros((n_tr, 7), dtype=np.float32)
    cen_mask = np.zeros((n_tr, 7), dtype=np.float32)
    for c_i, (ej, mc) in enumerate(cen_specs):
        ms = raw_mods[:, ej] != -9
        cen_mask[ms, c_i] = 1.0
        y_cen[ms, c_i] = (raw_mods[ms, ej] == mc).astype(np.float32)

    # 1) 多任务 ResMLP (很快，~50s!)
    run_resmlp(X_mlp, y_reg, reg_mask, y_cls, cls_mask, y_cen, cen_mask, folds, device)

    # 2) TabICLv2 View A (n_estimators=4, 极速高分！)
    for vname, Xv in (("tabicl_a", X_view_a), ("tabicl_b", X_view_b)):
        X_v_tr, X_v_te = Xv[:n_tr], Xv[n_tr:]
        for k, (ep, _) in enumerate(REG_ENDPOINTS):
            ck = CKPT_DIR / f"{vname}_{ep}.npz"
            if ck.is_file():
                print(f"[跳过已存在] {ck.name}")
                continue
            te0 = time.time()
            mk = reg_mask[:, k] > 0.5
            op = np.full(n_tr, np.nan, dtype=np.float64)
            tp = np.zeros(n_te, dtype=np.float64)
            for fold in range(5):
                tr_i = np.where(mk & (folds != fold))[0]
                va_i = np.where(mk & (folds == fold))[0]
                reg = TabICLRegressor(n_estimators=4, device=dev_str, random_state=42 + fold)
                reg.fit(X_v_tr[tr_i], y_reg[tr_i, k])
                op[va_i] = reg.predict(X_v_tr[va_i])
                tp += reg.predict(X_v_te) / 5.0
            r = compute_rae(y_reg[mk, k], op[mk])
            rho = float(spearmanr(y_reg[mk, k], op[mk]).statistic)
            print(f"   [{vname} · {ep:18s}] RAE={r:.4f} | ρ={rho:.4f} ({time.time() - te0:.1f}s)")
            np.savez_compressed(ck, oof=op, te=tp)

        ck_c = CKPT_DIR / f"{vname}_hERG.npz"
        if not ck_c.is_file():
            th0 = time.time()
            mc = cls_mask > 0.5
            oc = np.zeros((n_tr, 3), dtype=np.float64)
            tc = np.zeros((n_te, 3), dtype=np.float64)
            oi = np.full(n_tr, np.nan, dtype=np.float64)
            ti = np.zeros(n_te, dtype=np.float64)
            for fold in range(5):
                tr_i = np.where(mc & (folds != fold))[0]
                va_i = np.where(mc & (folds == fold))[0]
                clf = TabICLClassifier(n_estimators=4, device=dev_str, random_state=42 + fold)
                clf.fit(X_v_tr[tr_i], y_cls[tr_i])
                oc[va_i] = clf.predict_proba(X_v_tr[va_i])
                tc += clf.predict_proba(X_v_te) / 5.0

                reg_i = TabICLRegressor(n_estimators=4, device=dev_str, random_state=42 + fold)
                reg_i.fit(X_v_tr[tr_i], y_reg[tr_i, 4])
                oi[va_i] = reg_i.predict(X_v_tr[va_i])
                ti += reg_i.predict(X_v_te) / 5.0
            print(f"   [{vname} · hERG] Argmax MCC={matthews_corrcoef(y_cls[mc], np.argmax(oc[mc], axis=1)):.4f} ({time.time() - th0:.1f}s)")
            np.savez_compressed(ck_c, oof_cls=oc, te_cls=tc, oof_inh=oi, te_inh=ti)

    print(f"\n✅ [Neural+TabICL-Fast] 全部完成并断点保存! 总耗时 {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
