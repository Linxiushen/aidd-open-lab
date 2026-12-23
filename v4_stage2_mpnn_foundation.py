#!/usr/bin/env python3
"""
OpenADMET x Phare Bio v4.0 Championship — Stage 2 (PyTorch + Chemprop v2 Foundation MPNNs)
Author: Xulin Chen (Leon S Kennedy / @Linxiushen)

STRICTLY ISOLATED FROM LIGHTGBM (prevents macOS OpenMP SIGSEGV).

Part A: Zero-shot extraction across all 9,303 molecules (6,514 train_raw + 2,789 test):
  1. openadmet/herg-chemeleon-baseline (7,977 ChEMBL37 hERG pIC50 + 2048-d MPNN encoding)
  2. openadmet/microsomal-clearance-chemeleon-v1 (HLM/RLM/MLM logCLint + 2048-d MPNN encoding)
  3. openadmet/permeability-logd-ppb-chemeleon-baseline (LogD, Caco2 A>B/B>A, MPPB, HPPB + 2048-d encoding)
  4. openadmet/chemprop-foundation minimol__s42.pt (2048-d MiniMol encoding)
  5. openadmet/chemprop-foundation surrogate_adme__s42.pt (2048-d Surrogate-ADME encoding)
  6. DeepChem/ChemBERTa-77M-MTR & ChemBERTa-77M-MLM embeddings

Part B: End-to-end 5-Fold (Official Tanimoto>=0.35 Butina) Fine-Tuning of TWO Multi-Task
        Tobit-Censored Hybrid Foundation D-MPNNs:
  - Model 1: CheMeleon-Hybrid-Tobit-MPNN (initialized from pubchem__s42.pt)
  - Model 2: MiniMol-Hybrid-Tobit-MPNN (initialized from minimol__s42.pt)
  Checkpointed per fold to data/v4_ckpts/!
"""

from __future__ import annotations

import csv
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
from sklearn.metrics import matthews_corrcoef
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel, AutoTokenizer

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent
FOUND_DIR = BASE_DIR / "data" / "v4_foundation"
CKPT_DIR = BASE_DIR / "data" / "v4_ckpts"

REG_NAMES = ["HLM_CLint", "MDCK-MDR1_Papp", "PPB_fu", "RPTEC_Cytotoxicity"]


def compute_rae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = float(np.sum(np.abs(y_true - np.mean(y_true))))
    return float(np.sum(np.abs(y_true - y_pred)) / denom) if denom > 1e-12 else 0.0


def build_molgraphs(smiles_list: list[str]):
    featurizer = cp_feat.SimpleMoleculeMolGraphFeaturizer()
    mgs = []
    for s in smiles_list:
        dp = cp_data.MoleculeDatapoint.from_smi(s)
        mgs.append(featurizer(dp.mol))
    return mgs


def batch_iter_mgs(mgs: list, indices: np.ndarray, batch_size: int = 128):
    for st in range(0, len(indices), batch_size):
        sub = indices[st : st + batch_size]
        bmg = cp_data.BatchMolGraph([mgs[int(i)] for i in sub])
        yield sub, bmg


def load_pretrained_chemeleon(pth_path: Path, n_tasks: int, hdim: int) -> cp_models.MPNN:
    sd_raw = torch.load(pth_path, map_location="cpu", weights_only=False)
    sd = {k: v for k, v in sd_raw.items() if not k.startswith("metrics.") and "criterion" not in k}
    mean = sd["predictor.output_transform.mean"].numpy().ravel()
    scale = sd["predictor.output_transform.scale"].numpy().ravel()
    mp = cp_nn.BondMessagePassing(d_v=72, d_e=14, d_h=2048, depth=6, activation="RELU", bias=False)
    ot = cp_nn.UnscaleTransform.from_standard_scaler(type("S", (), {"mean_": mean, "scale_": scale})())
    ffn = cp_nn.RegressionFFN(n_tasks=n_tasks, input_dim=2048, hidden_dim=hdim, n_layers=3, output_transform=ot)
    mpnn = cp_models.MPNN(mp, cp_nn.MeanAggregation(), ffn)
    mpnn.load_state_dict(sd, strict=False)
    mpnn.eval()
    return mpnn


def extract_chemberta(smiles_list: list[str], model_id: str, device: torch.device) -> np.ndarray:
    tok = AutoTokenizer.from_pretrained(model_id, use_safetensors=True)
    mdl = AutoModel.from_pretrained(model_id, use_safetensors=True).to(device)
    mdl.eval()
    embs = []
    with torch.no_grad():
        for st in range(0, len(smiles_list), 256):
            batch = smiles_list[st : st + 256]
            enc = tok(batch, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
            out = mdl(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            embs.append(pooled.cpu().numpy().astype(np.float32))
    return np.vstack(embs)


def run_part_a_zeroshot(mgs: list, can_smiles: list[str], s1: dict, device: torch.device) -> dict:
    zs_path = CKPT_DIR / "v4_stage2_zeroshot.npz"
    if zs_path.is_file():
        print(f"[SKIP] Loaded existing {zs_path.name}")
        d = np.load(zs_path)
        return {k: d[k] for k in d.files}

    t0 = time.time()
    n_all = len(mgs)
    all_idx = np.arange(n_all)

    # Note: BatchMolGraph index_select_ND runs cleanly & super fast on MPS or CPU; test MPS once
    mpnn_dev = device
    try:
        _, test_bmg = next(batch_iter_mgs(mgs, np.arange(4), 4))
        test_bmg.to(mpnn_dev)
        _m = load_pretrained_chemeleon(FOUND_DIR / "herg_model.pth", 1, 1024).to(mpnn_dev)
        with torch.no_grad():
            _ = _m(test_bmg)
        print(f"   Chemprop MPNN verified on device={mpnn_dev}!")
    except Exception as e:
        print(f"   MPNN fallback to CPU ({e})")
        mpnn_dev = torch.device("cpu")

    preds_list = []
    svd_embs = {}

    # 1) 3 Supervised Domain CheMeleon MPNNs
    for tag, fn, nt, hd in [
        ("herg", "herg_model.pth", 1, 1024),
        ("clint", "clint_model.pth", 3, 512),
        ("ppb", "ppb_perm_model.pth", 5, 512),
    ]:
        ts = time.time()
        mdl = load_pretrained_chemeleon(FOUND_DIR / fn, nt, hd).to(mpnn_dev)
        P = np.zeros((n_all, nt), dtype=np.float32)
        E = np.zeros((n_all, 2048), dtype=np.float32)
        with torch.no_grad():
            for sub, bmg in batch_iter_mgs(mgs, all_idx, 256):
                bmg.to(mpnn_dev)
                h = mdl.fingerprint(bmg)
                p = mdl.predictor(h)
                E[sub] = h.cpu().numpy()
                P[sub] = p.cpu().numpy()
        preds_list.append(P)
        svd_embs[f"emb_{tag}_64"] = TruncatedSVD(n_components=64, random_state=42).fit_transform(E).astype(np.float32)
        print(f"   [ZeroShot {tag:5s}] preds={P.shape} + 64-d SVD ({time.time() - ts:.1f}s)")

    X_chemeleon_preds = np.hstack(preds_list).astype(np.float32)  # 9 calibrated ADMET columns!

    # Print zero-shot sanity correlations on Phare Bio train_raw exact (=) labels!
    y_val, y_mod, y_hinh = s1["y_val"], s1["y_mod"], s1["y_herg_inh"]
    n_tr = len(y_val)
    mh = ~np.isnan(y_hinh)
    print(f"   🔥 Zero-Shot ChEMBL37 hERG pIC50 vs PhareBio hERG_Inh Spearman ρ = {spearmanr(y_hinh[mh], X_chemeleon_preds[:n_tr, 0][mh]).statistic:.4f}")
    m0 = y_mod[:, 0] == 0
    print(f"   🔥 Zero-Shot CheMeleon HLM vs PhareBio HLM_CLint     Spearman ρ = {spearmanr(y_val[m0, 0], X_chemeleon_preds[:n_tr, 1][m0]).statistic:.4f}")
    m1 = y_mod[:, 1] == 0
    print(f"   🔥 Zero-Shot CheMeleon Caco2 vs PhareBio MDCK_Papp   Spearman ρ = {spearmanr(y_val[m1, 1], X_chemeleon_preds[:n_tr, 5][m1]).statistic:.4f}")
    m2 = y_mod[:, 2] == 0
    print(f"   🔥 Zero-Shot CheMeleon HPPB vs PhareBio PPB_fu       Spearman ρ = {spearmanr(y_val[m2, 2], X_chemeleon_preds[:n_tr, 8][m2]).statistic:.4f}")

    # 2) Foundation Backbones: MiniMol & Surrogate-ADME
    for tag, fn in [("minimol", "minimol__s42.pt"), ("surrogate", "surrogate_adme__s42.pt")]:
        ts = time.time()
        ckpt = torch.load(FOUND_DIR / fn, map_location="cpu", weights_only=False)
        mp = cp_nn.BondMessagePassing(**ckpt["hyper_parameters"])
        mp.load_state_dict(ckpt["state_dict"])
        mp = mp.to(mpnn_dev).eval()
        agg = cp_nn.MeanAggregation().to(mpnn_dev)
        E = np.zeros((n_all, 2048), dtype=np.float32)
        with torch.no_grad():
            for sub, bmg in batch_iter_mgs(mgs, all_idx, 256):
                bmg.to(mpnn_dev)
                E[sub] = agg(mp(bmg), bmg.batch).cpu().numpy()
        svd_embs[f"emb_{tag}_64"] = TruncatedSVD(n_components=64, random_state=42).fit_transform(E).astype(np.float32)
        print(f"   [Foundation {tag:9s}] 2048-d -> 64-d SVD ({time.time() - ts:.1f}s)")

    # 3) ChemBERTa-77M MTR & MLM (cached locally!)
    for tag, mid in [("cb_mtr", "DeepChem/ChemBERTa-77M-MTR"), ("cb_mlm", "DeepChem/ChemBERTa-77M-MLM")]:
        ts = time.time()
        E = extract_chemberta(can_smiles, mid, device)
        svd_embs[f"emb_{tag}_64"] = TruncatedSVD(n_components=64, random_state=42).fit_transform(E).astype(np.float32)
        print(f"   [ChemBERTa {tag:8s}] {E.shape[1]}-d -> 64-d SVD ({time.time() - ts:.1f}s)")

    out = {"X_chemeleon_preds": X_chemeleon_preds, **svd_embs}
    np.savez_compressed(zs_path, **out)
    print(f"✅ Part A Zero-Shot Foundation Extraction complete in {time.time() - t0:.1f}s!")
    return out


class HybridTobitFoundationMPNN(nn.Module):
    def __init__(self, pt_path: Path, global_dim: int, hidden: int = 768, dropout: float = 0.25):
        super().__init__()
        ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
        self.mp = cp_nn.BondMessagePassing(**ckpt["hyper_parameters"])
        self.mp.load_state_dict(ckpt["state_dict"])
        self.agg = cp_nn.MeanAggregation()

        self.g_proj = nn.Sequential(
            nn.Linear(global_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(dropout * 0.5),
        )
        self.stem = nn.Sequential(
            nn.Linear(2048 + 256, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.res = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
        )
        self.act = nn.SiLU()
        self.reg_head = nn.Linear(hidden, 5)  # 4 reg + hERG_Inhibition
        self.cls_head = nn.Linear(hidden, 3)  # hERG_Tier logits

    def forward(self, bmg, x_glob: torch.Tensor):
        h_atom = self.mp(bmg)
        h_mol = self.agg(h_atom, bmg.batch)
        h_g = self.g_proj(x_glob)
        h = self.stem(torch.cat([h_mol, h_g], dim=-1))
        h = self.act(h + self.res(h))
        return self.reg_head(h), self.cls_head(h)


def tobit_l1_loss(pred: torch.Tensor, target: torch.Tensor, mod: torch.Tensor, censor_weight: float = 0.45) -> torch.Tensor:
    """
    mod ==  0: exact '=' -> |pred - target|
    mod == -1: left-censored '<' -> censor_weight * relu(pred - target)
    mod == +1: right-censored '>' -> censor_weight * relu(target - pred)
    mod == -9: missing -> 0
    """
    exact = (mod == 0).float()
    left = (mod == -1).float()
    right = (mod == 1).float()

    l_exact = torch.abs(pred - target) * exact
    l_left = torch.relu(pred - target) * left * censor_weight
    l_right = torch.relu(target - pred) * right * censor_weight

    denom = (exact + censor_weight * (left + right)).sum().clamp(min=1.0)
    return (l_exact + l_left + l_right).sum() / denom


def build_complete_censor_targets(s1: dict) -> tuple[np.ndarray, np.ndarray]:
    """Build 5-column regression target + modifier matrices including rescued MDCK '< 0' rows!"""
    y_val = s1["y_val"].copy()
    y_mod = s1["y_mod"].copy()
    n_tr = len(y_val)

    # Rescue MDCK-MDR1_Papp '<' rows (which had raw value 0 in raw CSV!)
    # Set left-censor threshold at 1st percentile of exact MDCK (~log10(0.05) = -1.30)
    exact_mdck = y_val[y_mod[:, 1] == 0, 1]
    mdck_low_bound = float(np.percentile(exact_mdck, 1.0))
    with (FOUND_DIR / "pharebio_train_raw_20261223.csv").open("r", encoding="utf-8") as f:
        for i, r in enumerate(csv.DictReader(f)):
            if (r.get("MDCK-MDR1_Papp_modifier") or "").strip() == "<":
                y_val[i, 1] = mdck_low_bound
                y_mod[i, 1] = -1

    # Add 5th column: hERG_Inhibition
    y5_val = np.zeros((n_tr, 5), dtype=np.float32)
    y5_mod = np.full((n_tr, 5), -9, dtype=np.int8)
    y5_val[:, :4] = np.nan_to_num(y_val, nan=0.0).astype(np.float32)
    y5_mod[:, :4] = y_mod
    h_inh = s1["y_herg_inh"]
    hm = ~np.isnan(h_inh)
    y5_val[hm, 4] = h_inh[hm].astype(np.float32)
    y5_mod[hm, 4] = 0
    return y5_val, y5_mod


def finetune_hybrid_mpnn(
    tag: str,
    pt_file: str,
    mgs: list,
    X_glob: np.ndarray,
    y5_val: np.ndarray,
    y5_mod: np.ndarray,
    y_cls: np.ndarray,
    folds: np.ndarray,
    device: torch.device,
    epochs: int = 24,
):
    final_path = CKPT_DIR / f"v4_mpnn_{tag}.npz"
    if final_path.is_file():
        print(f"[SKIP] {final_path.name} already complete!")
        return

    n_tr = len(folds)
    n_te = len(mgs) - n_tr
    te_idx = np.arange(n_tr, n_tr + n_te)

    # Compute target mean/std strictly on exact ('=') training rows
    mu = np.zeros(5, dtype=np.float32)
    sd = np.ones(5, dtype=np.float32)
    for k in range(5):
        mk = y5_mod[:, k] == 0
        mu[k] = float(np.mean(y5_val[mk, k]))
        sd[k] = max(1e-6, float(np.std(y5_val[mk, k])))
    y5_norm = (y5_val - mu[None, :]) / sd[None, :]

    scaler = StandardScaler()
    Xg_tr = np.clip(scaler.fit_transform(np.nan_to_num(X_glob[:n_tr])), -10, 10).astype(np.float32)
    Xg_te = np.clip(scaler.transform(np.nan_to_num(X_glob[n_tr:])), -10, 10).astype(np.float32)

    oof_reg = np.zeros((n_tr, 5), dtype=np.float64)
    te_reg = np.zeros((n_te, 5), dtype=np.float64)
    oof_cls = np.zeros((n_tr, 3), dtype=np.float64)
    te_cls = np.zeros((n_te, 3), dtype=np.float64)
    ce_fn = nn.CrossEntropyLoss(reduction="none")

    for fold in range(5):
        fold_ckpt = CKPT_DIR / f"v4_mpnn_{tag}_fold{fold}.npz"
        va_i = np.where(folds == fold)[0]
        if fold_ckpt.is_file():
            fc = np.load(fold_ckpt)
            oof_reg[va_i] = fc["val_reg"]
            oof_cls[va_i] = fc["val_cls"]
            te_reg += fc["te_reg"] / 5.0
            te_cls += fc["te_cls"] / 5.0
            print(f"   [{tag} fold {fold}] Loaded checkpoint")
            continue

        tf = time.time()
        tr_i = np.where(folds != fold)[0]
        torch.manual_seed(100 + fold)
        np.random.seed(100 + fold)

        mdl = HybridTobitFoundationMPNN(FOUND_DIR / pt_file, Xg_tr.shape[1], hidden=768, dropout=0.25).to(device)

        # LP-FT Stage 1 (ICLR 2022 OOD Best Practice): Precompute frozen 2048-d MPNN graph features once (~3s)
        # and warm up the multi-task head for 30 epochs (~2s) so random head gradients never corrupt pretrained MPNN!
        mdl.eval()
        H_frozen = np.zeros((len(mgs), 2048), dtype=np.float32)
        with torch.no_grad():
            for sub, bmg in batch_iter_mgs(mgs, np.arange(len(mgs)), batch_size=256):
                bmg.to(device)
                H_frozen[sub] = mdl.agg(mdl.mp(bmg), bmg.batch).cpu().numpy()

        head_params = [p for n, p in mdl.named_parameters() if not n.startswith("mp.")]
        opt_head = torch.optim.AdamW(head_params, lr=1.2e-3, weight_decay=3e-4)
        H_tr_t = torch.tensor(H_frozen[tr_i], device=device)
        Xg_tr_fold = torch.tensor(Xg_tr[tr_i], device=device)
        yt_tr_fold = torch.tensor(y5_norm[tr_i], device=device)
        ym_tr_fold = torch.tensor(y5_mod[tr_i], device=device)
        yc_tr_fold = torch.tensor(np.maximum(0, y_cls[tr_i]), dtype=torch.long, device=device)
        mc_tr_fold = torch.tensor((y_cls[tr_i] >= 0).astype(np.float32), device=device)

        mdl.train()
        for _ in range(30):
            perm_h = torch.randperm(len(tr_i), device=device)
            for st in range(0, len(tr_i), 256):
                idx = perm_h[st : st + 256]
                h_g = mdl.g_proj(Xg_tr_fold[idx])
                h = mdl.stem(torch.cat([H_tr_t[idx], h_g], dim=-1))
                h = mdl.act(h + mdl.res(h))
                pr, pc = mdl.reg_head(h), mdl.cls_head(h)
                loss = tobit_l1_loss(pr, yt_tr_fold[idx], ym_tr_fold[idx], 0.45) + 0.35 * (
                    (ce_fn(pc, yc_tr_fold[idx]) * mc_tr_fold[idx]).sum() / mc_tr_fold[idx].sum().clamp(min=1.0)
                )
                opt_head.zero_grad()
                loss.backward()
                opt_head.step()

        # LP-FT Stage 2: End-to-end joint fine-tuning of BondMessagePassing + Head (5 epochs, batch_size=224)
        ft_epochs = 5
        opt = torch.optim.AdamW(
            [
                {"params": mdl.mp.parameters(), "lr": 8e-5, "weight_decay": 1e-5},
                {"params": head_params, "lr": 3e-4, "weight_decay": 2e-4},
            ]
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ft_epochs, eta_min=1e-5)

        best_score = 999.0
        best_vr = best_vc = best_tr = best_tc = None

        for ep in range(ft_epochs):
            mdl.train()
            perm = np.random.permutation(tr_i)
            for sub, bmg in batch_iter_mgs(mgs, perm, batch_size=224):
                bmg.to(device)
                xg = torch.tensor(Xg_tr[sub], device=device)
                yt = torch.tensor(y5_norm[sub], device=device)
                ym = torch.tensor(y5_mod[sub], device=device)
                yc = torch.tensor(np.maximum(0, y_cls[sub]), dtype=torch.long, device=device)
                mc = torch.tensor((y_cls[sub] >= 0).astype(np.float32), device=device)

                pr, pc = mdl(bmg, xg)
                l_reg = tobit_l1_loss(pr, yt, ym, censor_weight=0.45)
                l_cls = (ce_fn(pc, yc) * mc).sum() / mc.sum().clamp(min=1.0)
                loss = l_reg + 0.35 * l_cls

                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(mdl.parameters(), 1.5)
                opt.step()
            sched.step()

            if ep >= 1:
                mdl.eval()
                vr = np.zeros((len(va_i), 5), dtype=np.float64)
                vc = np.zeros((len(va_i), 3), dtype=np.float64)
                with torch.no_grad():
                    for st in range(0, len(va_i), 192):
                        sl = slice(st, min(st + 192, len(va_i)))
                        sub_va = va_i[sl]
                        bmg = cp_data.BatchMolGraph([mgs[int(idx)] for idx in sub_va])
                        bmg.to(device)
                        xg = torch.tensor(Xg_tr[sub_va], device=device)
                        pr, pc = mdl(bmg, xg)
                        vr[sl] = pr.cpu().numpy() * sd[None, :] + mu[None, :]
                        vc[sl] = torch.softmax(pc, dim=-1).cpu().numpy()

                # Score strictly on uncensored '=' validation rows
                raes = []
                for k in range(4):
                    mk = y5_mod[va_i, k] == 0
                    raes.append(compute_rae(y5_val[va_i[mk], k], vr[mk, k]))
                mc_va = y_cls[va_i] >= 0
                mcc_va = float(matthews_corrcoef(y_cls[va_i[mc_va]], np.argmax(vc[mc_va], axis=1)))
                # Combined objective: lower Macro-RAE and higher MCC
                combo = float(np.mean(raes)) - 0.18 * mcc_va
                if combo < best_score:
                    best_score = combo
                    best_vr, best_vc = vr, vc
                    # Predict test at best validation checkpoint
                    tr_p = np.zeros((n_te, 5), dtype=np.float64)
                    tc_p = np.zeros((n_te, 3), dtype=np.float64)
                    with torch.no_grad():
                        for st in range(0, n_te, 192):
                            sl = slice(st, min(st + 192, n_te))
                            sub_te = te_idx[sl]
                            bmg = cp_data.BatchMolGraph([mgs[int(idx)] for idx in sub_te])
                            bmg.to(device)
                            xg = torch.tensor(Xg_te[sl], device=device)
                            pr, pc = mdl(bmg, xg)
                            tr_p[sl] = pr.cpu().numpy() * sd[None, :] + mu[None, :]
                            tc_p[sl] = torch.softmax(pc, dim=-1).cpu().numpy()
                    best_tr, best_tc = tr_p, tc_p

        fold_raes = [compute_rae(y5_val[va_i[y5_mod[va_i, k] == 0], k], best_vr[y5_mod[va_i, k] == 0, k]) for k in range(4)]
        fold_mcc = float(matthews_corrcoef(y_cls[va_i[y_cls[va_i] >= 0]], np.argmax(best_vc[y_cls[va_i] >= 0], axis=1)))
        print(f"   [{tag} fold {fold}] Official-Butina Macro-RAE={np.mean(fold_raes):.4f} | hERG MCC={fold_mcc:.4f} ({time.time() - tf:.1f}s)")
        np.savez_compressed(fold_ckpt, val_reg=best_vr, val_cls=best_vc, te_reg=best_tr, te_cls=best_tc)

        oof_reg[va_i] = best_vr
        oof_cls[va_i] = best_vc
        te_reg += best_tr / 5.0
        te_cls += best_tc / 5.0

    raes_all = []
    for k, ep_name in enumerate(REG_NAMES):
        mk = y5_mod[:, k] == 0
        r = compute_rae(y5_val[mk, k], oof_reg[mk, k])
        rho = float(spearmanr(y5_val[mk, k], oof_reg[mk, k]).statistic)
        raes_all.append(r)
        print(f"   🏆 [{tag} OOF · {ep_name:18s}] Official-Butina RAE={r:.4f} | ρ={rho:.4f}")
    mc_all = y_cls >= 0
    mcc_all = float(matthews_corrcoef(y_cls[mc_all], np.argmax(oof_cls[mc_all], axis=1)))
    print(f"   🏆 [{tag} FULL OOF] Official-Butina Macro-RAE={np.mean(raes_all):.4f} | hERG Argmax MCC={mcc_all:.4f}")

    np.savez_compressed(
        final_path,
        oof_reg=oof_reg,
        te_reg=te_reg,
        oof_cls=oof_cls,
        te_cls=te_cls,
    )


def main() -> None:
    t0 = time.time()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Running Stage 2 Foundation D-MPNN Engine on device={device}...")

    s1_npz = np.load(CKPT_DIR / "v4_stage1.npz")
    s1 = {k: s1_npz[k] for k in s1_npz.files}
    meta = json.loads((CKPT_DIR / "v4_smiles.json").read_text(encoding="utf-8"))
    all_smiles = meta["all_smiles"]
    can_smiles = meta["can_smiles"]

    print("1. Pre-building 9,303 Chemprop molecular graphs...")
    mgs = build_molgraphs(all_smiles)

    print("2. Part A — Zero-Shot Pretrained CheMeleon, MiniMol, Surrogate-ADME & ChemBERTa...")
    zs = run_part_a_zeroshot(mgs, can_smiles, s1, device)

    # Compact global conditioning vector for Hybrid Foundation MPNNs:
    # 9 CheMeleon zero-shot predictions + 10 v2 external priors + 64-d SVD of physchem+Mordred = 83 dims
    phys_svd64 = TruncatedSVD(n_components=64, random_state=42).fit_transform(s1["X_physchem"]).astype(np.float32)
    X_glob = np.hstack([zs["X_chemeleon_preds"], s1["X_prior_v2"], phys_svd64]).astype(np.float32)
    y5_val, y5_mod = build_complete_censor_targets(s1)

    print("\n3. Part B1 — Fine-Tuning CheMeleon-Hybrid-Tobit-MPNN (pubchem__s42.pt, 5-Fold Official Butina)...")
    finetune_hybrid_mpnn("chemeleon", "pubchem__s42.pt", mgs, X_glob, y5_val, y5_mod, s1["y_herg_cls"], s1["folds"], device, epochs=14)

    print("\n4. Part B2 — Fine-Tuning MiniMol-Hybrid-Tobit-MPNN (minimol__s42.pt, 5-Fold Official Butina)...")
    finetune_hybrid_mpnn("minimol", "minimol__s42.pt", mgs, X_glob, y5_val, y5_mod, s1["y_herg_cls"], s1["folds"], device, epochs=14)

    print(f"\n✅✅ Stage 2 Foundation D-MPNNs COMPLETE in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
