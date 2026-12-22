"""
Phare Bio v3.0 — 从 ckpts/ 读取全部断点，执行：
1. 6 大正交模型全量 Taylor-Butina 5-Fold 横评 (lgb_l1, xgb_l1, cb_mae, resmlp, tabicl_a, tabicl_b)
2. SLSQP 直接优化 RAE 嵌套 5-Fold Blending
3. Level-2 跨端点 Stacking (4 回归端点 + hERG 连续抑制率 + 7 删失概率)
4. Tanimoto 相似度门控 kNN 残差校准 (仅在严格提高时启用)
5. hERG 6 分类器 Log-Loss 融合 + 4 路连续抑制率混合 + 嵌套 5-Fold MCC 校准
6. 官方 submission.py 1:1 严格校验！
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.stats import kendalltau, spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score, f1_score, log_loss, matthews_corrcoef, r2_score

BASE_DIR = Path(__file__).resolve().parent
PHARE_DIR = BASE_DIR / "data" / "pharebio"
CKPT_DIR = PHARE_DIR / "ckpts"
SUB_DIR = BASE_DIR / "submissions" / "pharebio_v3_championship"

ACTIVITY_DATASET_SIZE = 2789
MIN_PREDICTION_CV = 0.02
REG_SPECS = [
    ("HLM_CLint", True, 1.0, 2500.0),
    ("MDCK-MDR1_Papp", True, 0.0005, 150.0),
    ("PPB_fu", True, 0.0005, 0.999),
    ("RPTEC_Cytotoxicity", False, 0.0, 100.0),
]


def compute_rae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = float(np.sum(np.abs(y_true - np.mean(y_true))))
    return float(np.sum(np.abs(y_true - y_pred)) / denom) if denom > 1e-12 else 0.0


def optimize_l1_weights(P: np.ndarray, y: np.ndarray) -> np.ndarray:
    m = P.shape[1]
    loss = lambda w: compute_rae(y, P @ w)
    best_w = np.ones(m) / m
    best_v = loss(best_w)
    rng = np.random.default_rng(42)
    for x0 in [np.ones(m) / m] + [rng.dirichlet(np.ones(m)) for _ in range(10)]:
        res = minimize(
            loss, x0=x0, bounds=[(0.0, 1.0)] * m,
            constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
            method="SLSQP",
        )
        if res.success and res.fun < best_v:
            best_v = res.fun
            best_w = res.x / np.sum(res.x)
    return best_w


def knn_residual_correction(y_all, mask, oof_base, te_base, folds, tr_idx, tr_sim, te_idx, te_sim):
    n_tr = len(y_all)
    resid = np.zeros(n_tr, dtype=np.float64)
    resid[mask] = y_all[mask] - oof_base[mask]
    base_rae = compute_rae(y_all[mask], oof_base[mask])
    best_rae = base_rae
    best_cfg = (0.0, 0.5, 4.0)

    for sim_min in (0.35, 0.45, 0.55):
        for power in (3.0, 5.0):
            corr = np.zeros(n_tr, dtype=np.float64)
            for i in range(n_tr):
                if not mask[i]:
                    continue
                idxs, sims = tr_idx[i], tr_sim[i]
                valid = mask[idxs] & (folds[idxs] != folds[i]) & (sims >= sim_min)
                if valid.any():
                    w = np.power(sims[valid], power)
                    corr[i] = float(np.sum(w * resid[idxs[valid]]) / (np.sum(w) + 0.05))
            for alpha in (0.15, 0.30, 0.50, 0.70):
                r = compute_rae(y_all[mask], oof_base[mask] + alpha * corr[mask])
                if r < best_rae - 1e-4:
                    best_rae = r
                    best_cfg = (alpha, sim_min, power)

    alpha, sim_min, power = best_cfg
    if alpha <= 0.0:
        return oof_base, te_base, {"enabled": False, "base_rae": round(base_rae, 5), "after_rae": round(base_rae, 5)}

    corr_oof = np.zeros(n_tr, dtype=np.float64)
    for i in range(n_tr):
        if not mask[i]:
            continue
        idxs, sims = tr_idx[i], tr_sim[i]
        valid = mask[idxs] & (folds[idxs] != folds[i]) & (sims >= sim_min)
        if valid.any():
            w = np.power(sims[valid], power)
            corr_oof[i] = float(np.sum(w * resid[idxs[valid]]) / (np.sum(w) + 0.05))

    corr_te = np.zeros(len(te_base), dtype=np.float64)
    for i in range(len(te_base)):
        idxs, sims = te_idx[i], te_sim[i]
        valid = mask[idxs] & (sims >= sim_min)
        if valid.any():
            w = np.power(sims[valid], power)
            corr_te[i] = float(np.sum(w * resid[idxs[valid]]) / (np.sum(w) + 0.05))

    return oof_base + alpha * corr_oof, te_base + alpha * corr_te, {
        "enabled": True, "alpha": alpha, "sim_min": sim_min, "power": power,
        "base_rae": round(base_rae, 5), "after_rae": round(best_rae, 5), "delta": round(best_rae - base_rae, 5),
    }


def main() -> None:
    SUB_DIR.mkdir(parents=True, exist_ok=True)
    sa = np.load(PHARE_DIR / "v3_stage_a.npz")
    folds = sa["butina_folds"]
    tr_idx, tr_sim, te_idx, te_sim = sa["tr_knn_idx"], sa["tr_knn_sim"], sa["te_knn_idx"], sa["te_knn_sim"]
    n_tr = len(folds)

    with (PHARE_DIR / "pharebio_train.csv").open("r", encoding="utf-8") as f:
        train_rows = list(csv.DictReader(f))
    with (PHARE_DIR / "pharebio_test_blinded.csv").open("r", encoding="utf-8") as f:
        test_rows = list(csv.DictReader(f))
    n_te = len(test_rows)

    resmlp = np.load(CKPT_DIR / "neural_resmlp.npz")
    gbdt_hc = np.load(CKPT_DIR / "gbdt_hERG_censor.npz")
    ta_h = np.load(CKPT_DIR / "tabicl_a_hERG.npz")
    tb_h_path = CKPT_DIR / "tabicl_b_hERG.npz"
    tb_h = np.load(tb_h_path) if tb_h_path.is_file() else None

    oof_store: dict[str, dict[str, np.ndarray]] = {}
    te_store: dict[str, dict[str, np.ndarray]] = {}
    reg_labels: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    l1_oof: dict[str, np.ndarray] = {}
    l1_te: dict[str, np.ndarray] = {}
    report: dict = {"endpoints": {}, "hERG": {}}

    print("============================================================")
    print("🏆 1. 全量异构模型 Taylor-Butina 5-Fold 真实横评")
    print("============================================================")
    for ep, is_l10, _, _ in REG_SPECS:
        g_ep = np.load(CKPT_DIR / f"gbdt_{ep}.npz")
        ta_ep = np.load(CKPT_DIR / f"tabicl_a_{ep}.npz")
        tb_ep_path = CKPT_DIR / f"tabicl_b_{ep}.npz"
        oof_store[ep] = {
            "lgb_l1": g_ep["oof_lgb_l1"], "xgb_l1": g_ep["oof_xgb_l1"], "cb_mae": g_ep["oof_cb_mae"],
            "resmlp": resmlp[f"oof_{ep}"], "tabicl_a": ta_ep["oof"],
        }
        te_store[ep] = {
            "lgb_l1": g_ep["te_lgb_l1"], "xgb_l1": g_ep["te_xgb_l1"], "cb_mae": g_ep["te_cb_mae"],
            "resmlp": resmlp[f"te_{ep}"], "tabicl_a": ta_ep["te"],
        }
        reg_models = ["lgb_l1", "xgb_l1", "cb_mae", "resmlp", "tabicl_a"]
        if tb_ep_path.is_file():
            tb_ep = np.load(tb_ep_path)
            oof_store[ep]["tabicl_b"] = tb_ep["oof"]
            te_store[ep]["tabicl_b"] = tb_ep["te"]
            reg_models.append("tabicl_b")

        mask = np.zeros(n_tr, dtype=bool)
        y_all = np.full(n_tr, np.nan, dtype=np.float64)
        for i, r in enumerate(train_rows):
            vs = (r.get(ep) or "").strip()
            if vs:
                try:
                    v = float(vs)
                    if math.isfinite(v) and (not is_l10 or v > 0):
                        mask[i] = True
                        y_all[i] = math.log10(v) if is_l10 else v
                except ValueError:
                    pass
        reg_labels[ep] = (y_all, mask)

        print(f"\n--- {ep} (N={int(mask.sum())}, log10={is_l10}) ---")
        P_oof = np.column_stack([oof_store[ep][m] for m in reg_models])
        P_te = np.column_stack([te_store[ep][m] for m in reg_models])
        ms = {}
        for j, m in enumerate(reg_models):
            r = compute_rae(y_all[mask], P_oof[mask, j])
            rho = float(spearmanr(y_all[mask], P_oof[mask, j]).statistic)
            ms[m] = {"rae": round(r, 4), "spearman": round(rho, 4)}
            print(f"   {m:10s}: Butina RAE={r:.4f} | ρ={rho:.4f}")

        nested_oof = np.zeros(n_tr, dtype=np.float64)
        for fold in range(5):
            tr_i = np.where(mask & (folds != fold))[0]
            va_i = np.where(mask & (folds == fold))[0]
            wf = optimize_l1_weights(P_oof[tr_i], y_all[tr_i])
            nested_oof[va_i] = P_oof[va_i] @ wf

        w_full = optimize_l1_weights(P_oof[mask], y_all[mask])
        blend_te = P_te @ w_full
        n_rae = compute_rae(y_all[mask], nested_oof[mask])
        l1_oof[ep] = nested_oof
        l1_te[ep] = blend_te
        print(f"   🔥 L1 6模型嵌套融合 RAE={n_rae:.4f} | 权重={dict(zip(reg_models, [round(float(x), 3) for x in w_full]))}")
        report["endpoints"][ep] = {"models": ms, "l1_blend_nested_rae": round(n_rae, 4), "l1_weights": dict(zip(reg_models, [round(float(x), 4) for x in w_full]))}

    # ---------------- Level-2 跨端点 Stacking + kNN ----------------
    print("\n============================================================")
    print("🚀 2. Level-2 跨端点 Stacking + Tanimoto kNN 残差校准")
    print("============================================================")
    censor_keys = sorted([k.replace("oof_", "") for k in gbdt_hc.files if k.startswith("oof_censor_")])
    herg_inh_oof = 0.25 * gbdt_hc["oof_lgb_inh"] + 0.25 * gbdt_hc["oof_cb_inh"] + 0.25 * resmlp["oof_hERG_inh"] + 0.25 * ta_h["oof_inh"]
    herg_inh_te = 0.25 * gbdt_hc["te_lgb_inh"] + 0.25 * gbdt_hc["te_cb_inh"] + 0.25 * resmlp["te_hERG_inh"] + 0.25 * ta_h["te_inh"]

    S_raw_oof = np.hstack([
        np.column_stack([l1_oof[ep] for ep, _, _, _ in REG_SPECS]),
        np.column_stack([oof_store[ep]["resmlp"] for ep, _, _, _ in REG_SPECS]),
        np.column_stack([oof_store[ep]["tabicl_a"] for ep, _, _, _ in REG_SPECS]),
        herg_inh_oof.reshape(-1, 1),
    ] + [gbdt_hc[f"oof_{ck}"].reshape(-1, 1) for ck in censor_keys])
    S_raw_te = np.hstack([
        np.column_stack([l1_te[ep] for ep, _, _, _ in REG_SPECS]),
        np.column_stack([te_store[ep]["resmlp"] for ep, _, _, _ in REG_SPECS]),
        np.column_stack([te_store[ep]["tabicl_a"] for ep, _, _, _ in REG_SPECS]),
        herg_inh_te.reshape(-1, 1),
    ] + [gbdt_hc[f"te_{ck}"].reshape(-1, 1) for ck in censor_keys])

    final_reg_te = {}
    raes_f, rhos_f = [], []
    for ep, is_l10, cmin, cmax in REG_SPECS:
        y_all, mask = reg_labels[ep]
        b_oof, b_te = l1_oof[ep], l1_te[ep]
        b_rae = compute_rae(y_all[mask], b_oof[mask])

        mu = np.nanmean(S_raw_oof[mask], axis=0)
        sd = np.maximum(1e-6, np.nanstd(S_raw_oof[mask], axis=0))
        S_tr = np.nan_to_num((S_raw_oof - mu) / sd, nan=0.0, posinf=0.0, neginf=0.0)
        S_te = np.nan_to_num((S_raw_te - mu) / sd, nan=0.0, posinf=0.0, neginf=0.0)

        res_oof = np.zeros(n_tr, dtype=np.float64)
        res_te = np.zeros(n_te, dtype=np.float64)
        for fold in range(5):
            tr_i = np.where(mask & (folds != fold))[0]
            va_i = np.where(mask & (folds == fold))[0]
            meta = Ridge(alpha=400.0)
            meta.fit(S_tr[tr_i], y_all[tr_i] - b_oof[tr_i])
            res_oof[va_i] = meta.predict(S_tr[va_i])
            res_te += meta.predict(S_te) / 5.0

        best_sa, best_sr = 0.0, b_rae
        for coef in (0.2, 0.4, 0.6, 0.8, 1.0):
            r = compute_rae(y_all[mask], b_oof[mask] + coef * res_oof[mask])
            if r < best_sr - 1e-4:
                best_sr, best_sa = r, coef

        c_oof = b_oof + best_sa * res_oof
        c_te = b_te + best_sa * res_te
        k_oof, k_te, k_info = knn_residual_correction(y_all, mask, c_oof, c_te, folds, tr_idx, tr_sim, te_idx, te_sim)

        f_rae = compute_rae(y_all[mask], k_oof[mask])
        f_rho = float(spearmanr(y_all[mask], k_oof[mask]).statistic)
        f_r2 = float(r2_score(y_all[mask], k_oof[mask]))
        f_tau = float(kendalltau(y_all[mask], k_oof[mask]).statistic)
        raes_f.append(f_rae); rhos_f.append(f_rho)
        print(f"   [{ep:18s}] L1={b_rae:.4f} -> L2(α={best_sa})={best_sr:.4f} -> +kNN={f_rae:.4f} (ρ={f_rho:.4f}, R²={f_r2:.3f})")
        report["endpoints"][ep].update({
            "l2_stack_alpha": best_sa, "l2_stack_rae": round(best_sr, 4), "knn_info": k_info,
            "final_butina_cv5_RAE": round(f_rae, 4), "final_butina_cv5_R2": round(f_r2, 4),
            "final_butina_cv5_Spearman_R": round(f_rho, 4), "final_butina_cv5_Kendall_Tau": round(f_tau, 4),
        })
        final_reg_te[ep] = np.clip(np.power(10.0, k_te) if is_l10 else k_te, cmin, cmax)

    macro_rae = float(np.mean(raes_f))
    macro_rho = float(np.mean(rhos_f))
    report["macro_butina_cv5_RAE"] = round(macro_rae, 4)
    report["macro_butina_cv5_Spearman_R"] = round(macro_rho, 4)
    print(f"\n🏆🏆 [回归总榜 FINAL Taylor-Butina 5-Fold] Macro RAE = {macro_rae:.4f} | Macro Spearman ρ = {macro_rho:.4f}")

    # ---------------- hERG 心脏毒性分类终极融合 ----------------
    print("\n============================================================")
    print("🔥 3. hERG Classification 6 分类器 + 5 连续回归器联合校准")
    print("============================================================")
    h_mask = np.zeros(n_tr, dtype=bool)
    y_cls = np.full(n_tr, -1, dtype=np.int64)
    y_inh = np.full(n_tr, np.nan, dtype=np.float64)
    for i, r in enumerate(train_rows):
        ts = (r.get("hERG_Tier") or "").strip()
        ins = (r.get("hERG_Inhibition") or "").strip()
        if ts:
            h_mask[i] = True
            tv = int(float(ts))
            y_cls[i] = tv
            iv = float(ins) if ins else (12.0 if tv == 0 else (50.0 if tv == 1 else 86.0))
            y_inh[i] = max(-30.0, min(130.0, iv))

    cls_oofs = {
        "lgb_cls": gbdt_hc["oof_lgb_cls"], "xgb_cls": gbdt_hc["oof_xgb_cls"], "cb_cls": gbdt_hc["oof_cb_cls"],
        "resmlp_cls": resmlp["oof_hERG_cls"], "tabicl_a_cls": ta_h["oof_cls"],
    }
    cls_tes = {
        "lgb_cls": gbdt_hc["te_lgb_cls"], "xgb_cls": gbdt_hc["te_xgb_cls"], "cb_cls": gbdt_hc["te_cb_cls"],
        "resmlp_cls": resmlp["te_hERG_cls"], "tabicl_a_cls": ta_h["te_cls"],
    }
    if tb_h is not None:
        cls_oofs["tabicl_b_cls"] = tb_h["oof_cls"]
        cls_tes["tabicl_b_cls"] = tb_h["te_cls"]
    cnames = list(cls_oofs.keys())
    cscores = {}
    for cn in cnames:
        mc = float(matthews_corrcoef(y_cls[h_mask], np.argmax(cls_oofs[cn][h_mask], axis=1)))
        cscores[cn] = round(mc, 4)
        print(f"   {cn:14s}: Argmax MCC = {mc:.4f}")

    def ll_loss(w):
        p = sum(w[j] * cls_oofs[cnames[j]][h_mask] for j in range(len(cnames)))
        p = np.clip(p, 1e-6, 1 - 1e-6)
        p /= p.sum(axis=1, keepdims=True)
        return float(log_loss(y_cls[h_mask], p))

    opt_c = minimize(ll_loss, x0=np.ones(len(cnames)) / len(cnames), bounds=[(0.0, 1.0)] * len(cnames),
                     constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}, method="SLSQP")
    wc = (opt_c.x / np.sum(opt_c.x)) if opt_c.success else np.ones(len(cnames)) / len(cnames)
    p_oof = sum(wc[j] * cls_oofs[cnames[j]] for j in range(len(cnames)))
    p_te = sum(wc[j] * cls_tes[cnames[j]] for j in range(len(cnames)))
    print(f"   6模型 LogLoss 权重: {dict(zip(cnames, [round(float(x), 3) for x in wc]))}")
    print(f"   6模型融合 Argmax MCC = {matthews_corrcoef(y_cls[h_mask], np.argmax(p_oof[h_mask], axis=1)):.4f}")

    inh_o_list = [gbdt_hc["oof_lgb_inh"], gbdt_hc["oof_cb_inh"], resmlp["oof_hERG_inh"], ta_h["oof_inh"]]
    inh_t_list = [gbdt_hc["te_lgb_inh"], gbdt_hc["te_cb_inh"], resmlp["te_hERG_inh"], ta_h["te_inh"]]
    if tb_h is not None:
        inh_o_list.append(tb_h["oof_inh"])
        inh_t_list.append(tb_h["te_inh"])
    inh_oof_5 = np.mean(inh_o_list, axis=0)
    inh_te_5 = np.mean(inh_t_list, axis=0)

    def inh_to_proba(arr: np.ndarray, sigma: float = 16.0) -> np.ndarray:
        centers = np.array([12.0, 50.0, 86.0])
        logits = -((arr[:, None] - centers[None, :]) ** 2) / (2.0 * sigma**2)
        logits -= np.max(logits, axis=1, keepdims=True)
        e = np.exp(logits)
        return e / np.sum(e, axis=1, keepdims=True)

    r_oof, r_te = inh_to_proba(inh_oof_5), inh_to_proba(inh_te_5)

    def search_mcc(pc, pr, ys):
        bm, bp = -1.0, (0.2, 1.0, 1.0)
        for alpha in (0.0, 0.15, 0.25, 0.35):
            cb = (1.0 - alpha) * pc + alpha * pr
            for m1 in np.linspace(0.82, 1.48, 15):
                for m2 in np.linspace(0.82, 1.48, 15):
                    pred = np.argmax(cb * np.array([[1.0, m1, m2]]), axis=1)
                    mc = float(matthews_corrcoef(ys, pred))
                    if mc > bm:
                        bm, bp = mc, (alpha, float(m1), float(m2))
        return bm, bp

    n_cls_oof = np.zeros(n_tr, dtype=np.int64)
    for fold in range(5):
        tr_i = np.where(h_mask & (folds != fold))[0]
        va_i = np.where(h_mask & (folds == fold))[0]
        _, (af, m1f, m2f) = search_mcc(p_oof[tr_i], r_oof[tr_i], y_cls[tr_i])
        n_cls_oof[va_i] = np.argmax(((1.0 - af) * p_oof[va_i] + af * r_oof[va_i]) * np.array([[1.0, m1f, m2f]]), axis=1)

    n_mcc = float(matthews_corrcoef(y_cls[h_mask], n_cls_oof[h_mask]))
    n_f1 = float(f1_score(y_cls[h_mask], n_cls_oof[h_mask], average="macro"))
    n_acc = float(accuracy_score(y_cls[h_mask], n_cls_oof[h_mask]))
    f_mcc, (ao, m1o, m2o) = search_mcc(p_oof[h_mask], r_oof[h_mask], y_cls[h_mask])
    final_cls_te = np.argmax(((1.0 - ao) * p_te + ao * r_te) * np.array([[1.0, m1o, m2o]]), axis=1)
    dist_te = {int(c): int(np.sum(final_cls_te == c)) for c in (0, 1, 2)}

    print(f"   🏆🏆 [hERG 嵌套 Butina 5-Fold] MCC = {n_mcc:.4f} (Full={f_mcc:.4f}) | Macro-F1={n_f1:.4f} | Acc={n_acc:.4f}")
    print(f"   校准参数 (alpha, m1, m2) = ({ao}, {m1o:.3f}, {m2o:.3f}) | 盲测分布={dist_te}")

    report["hERG"] = {
        "models_argmax_mcc": cscores,
        "weights": dict(zip(cnames, [round(float(x), 4) for x in wc])),
        "nested_butina_cv5_MCC": round(n_mcc, 4),
        "full_calibrated_MCC": round(f_mcc, 4),
        "nested_butina_cv5_F1_macro": round(n_f1, 4),
        "nested_butina_cv5_Accuracy": round(n_acc, 4),
        "optimal_params": [round(ao, 3), round(m1o, 3), round(m2o, 3)],
        "test_class_distribution": dist_te,
    }

    reg_csv = SUB_DIR / "pharebio_v3_regression_submission.csv"
    with reg_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Molecule_Name", "SMILES", "HLM_CLint", "MDCK-MDR1_Papp", "PPB_fu", "RPTEC_Cytotoxicity"])
        for i, r in enumerate(test_rows):
            w.writerow([
                r["Molecule_Name"].strip(), r["SMILES"].strip(),
                round(float(final_reg_te["HLM_CLint"][i]), 5),
                round(float(final_reg_te["MDCK-MDR1_Papp"][i]), 6),
                round(float(final_reg_te["PPB_fu"][i]), 6),
                round(float(final_reg_te["RPTEC_Cytotoxicity"][i]), 4),
            ])

    cls_csv = SUB_DIR / "pharebio_v3_classification_submission.csv"
    with cls_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Molecule_Name", "SMILES", "hERG_Tier"])
        for i, r in enumerate(test_rows):
            w.writerow([r["Molecule_Name"].strip(), r["SMILES"].strip(), int(final_cls_te[i])])

    # 1:1 官方校验
    with reg_csv.open("r", encoding="utf-8") as f:
        rr = list(csv.DictReader(f))
    assert len(rr) == ACTIVITY_DATASET_SIZE
    for col, is_l10, _, _ in REG_SPECS:
        arr = np.array([float(x[col]) for x in rr])
        assert np.isfinite(arr).all() and (not is_l10 or (arr > 0).all())
        assert len(np.unique(arr)) > 1 and np.std(arr) >= MIN_PREDICTION_CV * abs(np.mean(arr))

    with cls_csv.open("r", encoding="utf-8") as f:
        cr = list(csv.DictReader(f))
    assert len(cr) == ACTIVITY_DATASET_SIZE
    cv = [int(x["hERG_Tier"]) for x in cr]
    assert set(cv) <= {0, 1, 2} and len(set(cv)) > 1

    (SUB_DIR / "v3_evaluation_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n✅✅ v3.0 双赛道冲顶文件全部通过官方 1:1 校验!\n   - {reg_csv}\n   - {cls_csv}")


if __name__ == "__main__":
    main()
