"""
Phare Bio v3.0 快速断点保存版 GBDT 家族 (纯 CPU, ~2分钟)
每个端点训练完立刻写入 data/pharebio/ckpts/，绝不因重启丢失进度！
"""

from __future__ import annotations

import csv
import math
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import xgboost as xgb
from catboost import CatBoostClassifier, CatBoostRegressor
from scipy.stats import spearmanr
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import matthews_corrcoef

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


def main() -> None:
    t0 = time.time()
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    sa = np.load(PHARE_DIR / "v3_stage_a.npz")
    sb = np.load(PHARE_DIR / "v3_stage_b_lm.npz")

    X_rdkit = sa["X_rdkit_all"]
    X_fp = sa["X_fp_all"]
    X_fp_svd = sa["X_fp_svd"]
    X_prior = sa["X_prior"]
    folds = sa["butina_folds"]
    raw_mods = sa["raw_mods"]
    n_tr = len(folds)

    cb_mtr_svd = TruncatedSVD(n_components=64, random_state=42).fit_transform(sb["cb_mtr"]).astype(np.float32)
    cb_mlm_svd = TruncatedSVD(n_components=64, random_state=42).fit_transform(sb["cb_mlm"]).astype(np.float32)

    X_dense = np.hstack([X_rdkit, X_prior, X_fp_svd, cb_mtr_svd, cb_mlm_svd]).astype(np.float32)
    # LightGBM/XGBoost 使用稠密 + 核心 ECFP4/6/MACCS (前 3,239 维)，速度翻倍且减少低频噪点！
    X_full = np.hstack([X_rdkit, X_prior, cb_mtr_svd, cb_mlm_svd, X_fp[:, :3072], X_fp[:, -167:]]).astype(np.float32)

    X_dense_tr, X_dense_te = X_dense[:n_tr], X_dense[n_tr:]
    X_full_tr, X_full_te = X_full[:n_tr], X_full[n_tr:]
    n_te = len(X_dense_te)
    print(f"[GBDT-Fast] X_dense={X_dense.shape}, X_full={X_full.shape}")

    with (PHARE_DIR / "pharebio_train.csv").open("r", encoding="utf-8") as f:
        train_rows = list(csv.DictReader(f))

    # 1) 4 个回归端点
    for ep_name, is_log10 in REG_ENDPOINTS:
        ck_path = CKPT_DIR / f"gbdt_{ep_name}.npz"
        if ck_path.is_file():
            print(f"[跳过已存在] {ck_path.name}")
            continue
        t_ep = time.time()
        mask = np.zeros(n_tr, dtype=bool)
        y_all = np.full(n_tr, np.nan, dtype=np.float64)
        for i, r in enumerate(train_rows):
            vs = (r.get(ep_name) or "").strip()
            if vs:
                try:
                    v = float(vs)
                    if math.isfinite(v) and (not is_log10 or v > 0):
                        mask[i] = True
                        y_all[i] = math.log10(v) if is_log10 else v
                except ValueError:
                    pass

        res_oof = {m: np.full(n_tr, np.nan, dtype=np.float64) for m in ("lgb_l1", "xgb_l1", "cb_mae")}
        res_te = {m: np.zeros(n_te, dtype=np.float64) for m in ("lgb_l1", "xgb_l1", "cb_mae")}

        for fold in range(5):
            tr_i = np.where(mask & (folds != fold))[0]
            va_i = np.where(mask & (folds == fold))[0]
            y_tr, y_va = y_all[tr_i], y_all[va_i]

            m_l1 = lgb.LGBMRegressor(
                objective="regression_l1", n_estimators=800, learning_rate=0.032, num_leaves=31,
                min_child_samples=18, colsample_bytree=0.22, subsample=0.80, subsample_freq=1,
                reg_alpha=0.5, reg_lambda=2.0, random_state=42 + fold, n_jobs=6, verbose=-1,
            )
            m_l1.fit(X_full_tr[tr_i], y_tr, eval_set=[(X_full_tr[va_i], y_va)], callbacks=[lgb.early_stopping(50, verbose=False)])
            res_oof["lgb_l1"][va_i] = m_l1.predict(X_full_tr[va_i])
            res_te["lgb_l1"] += m_l1.predict(X_full_te) / 5.0

            m_xgb = xgb.XGBRegressor(
                objective="reg:absoluteerror", n_estimators=750, learning_rate=0.032, max_depth=6,
                min_child_weight=8, colsample_bytree=0.22, subsample=0.80, reg_alpha=0.5, reg_lambda=2.5,
                tree_method="hist", random_state=42 + fold, n_jobs=6, early_stopping_rounds=50,
            )
            m_xgb.fit(X_full_tr[tr_i], y_tr, eval_set=[(X_full_tr[va_i], y_va)], verbose=False)
            res_oof["xgb_l1"][va_i] = m_xgb.predict(X_full_tr[va_i])
            res_te["xgb_l1"] += m_xgb.predict(X_full_te) / 5.0

            m_cb = CatBoostRegressor(
                loss_function="MAE", iterations=1000, learning_rate=0.04, depth=6,
                l2_leaf_reg=5.0, random_seed=42 + fold, thread_count=6, verbose=0,
            )
            m_cb.fit(X_dense_tr[tr_i], y_tr, eval_set=(X_dense_tr[va_i], y_va), early_stopping_rounds=70, verbose=False)
            res_oof["cb_mae"][va_i] = m_cb.predict(X_dense_tr[va_i])
            res_te["cb_mae"] += m_cb.predict(X_dense_te) / 5.0

        save_kw = {}
        print(f"=== {ep_name} (耗时 {time.time() - t_ep:.1f}s) ===")
        for m in ("lgb_l1", "xgb_l1", "cb_mae"):
            r = compute_rae(y_all[mask], res_oof[m][mask])
            rho = float(spearmanr(y_all[mask], res_oof[m][mask]).statistic)
            print(f"   [{m:7s}] Butina 5-Fold RAE = {r:.4f} | ρ = {rho:.4f}")
            save_kw[f"oof_{m}"] = res_oof[m]
            save_kw[f"te_{m}"] = res_te[m]
        np.savez_compressed(ck_path, **save_kw)

    # 2) hERG 3 分类 + 连续抑制率 + 删失辅助概率
    ck_h = CKPT_DIR / "gbdt_hERG_censor.npz"
    if not ck_h.is_file():
        t_h = time.time()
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

        save_kw = {}
        for m in ("lgb_cls", "xgb_cls", "cb_cls"):
            save_kw[f"oof_{m}"] = np.zeros((n_tr, 3), dtype=np.float64)
            save_kw[f"te_{m}"] = np.zeros((n_te, 3), dtype=np.float64)
        for m in ("lgb_inh", "cb_inh"):
            save_kw[f"oof_{m}"] = np.full(n_tr, np.nan, dtype=np.float64)
            save_kw[f"te_{m}"] = np.zeros(n_te, dtype=np.float64)

        for fold in range(5):
            tr_i = np.where(h_mask & (folds != fold))[0]
            va_i = np.where(h_mask & (folds == fold))[0]

            cl = lgb.LGBMClassifier(
                objective="multiclass", num_class=3, n_estimators=700, learning_rate=0.032, num_leaves=31,
                min_child_samples=18, colsample_bytree=0.22, subsample=0.80, subsample_freq=1,
                reg_alpha=0.5, reg_lambda=2.0, random_state=42 + fold, n_jobs=6, verbose=-1,
            )
            cl.fit(X_full_tr[tr_i], y_cls[tr_i], eval_set=[(X_full_tr[va_i], y_cls[va_i])], callbacks=[lgb.early_stopping(50, verbose=False)])
            save_kw["oof_lgb_cls"][va_i] = cl.predict_proba(X_full_tr[va_i])
            save_kw["te_lgb_cls"] += cl.predict_proba(X_full_te) / 5.0

            cx = xgb.XGBClassifier(
                objective="multi:softprob", num_class=3, n_estimators=700, learning_rate=0.032, max_depth=6,
                min_child_weight=6, colsample_bytree=0.22, subsample=0.80, reg_alpha=0.5, reg_lambda=2.5,
                tree_method="hist", random_state=42 + fold, n_jobs=6, early_stopping_rounds=50,
            )
            cx.fit(X_full_tr[tr_i], y_cls[tr_i], eval_set=[(X_full_tr[va_i], y_cls[va_i])], verbose=False)
            save_kw["oof_xgb_cls"][va_i] = cx.predict_proba(X_full_tr[va_i])
            save_kw["te_xgb_cls"] += cx.predict_proba(X_full_te) / 5.0

            cc = CatBoostClassifier(
                loss_function="MultiClass", iterations=1000, learning_rate=0.04, depth=6,
                l2_leaf_reg=5.0, random_seed=42 + fold, thread_count=6, verbose=0,
            )
            cc.fit(X_dense_tr[tr_i], y_cls[tr_i], eval_set=(X_dense_tr[va_i], y_cls[va_i]), early_stopping_rounds=70, verbose=False)
            save_kw["oof_cb_cls"][va_i] = cc.predict_proba(X_dense_tr[va_i])
            save_kw["te_cb_cls"] += cc.predict_proba(X_dense_te) / 5.0

            rl = lgb.LGBMRegressor(
                objective="huber", n_estimators=700, learning_rate=0.032, num_leaves=31,
                min_child_samples=18, colsample_bytree=0.22, subsample=0.80, subsample_freq=1,
                reg_lambda=2.5, random_state=42 + fold, n_jobs=6, verbose=-1,
            )
            rl.fit(X_full_tr[tr_i], y_inh[tr_i], eval_set=[(X_full_tr[va_i], y_inh[va_i])], callbacks=[lgb.early_stopping(50, verbose=False)])
            save_kw["oof_lgb_inh"][va_i] = rl.predict(X_full_tr[va_i])
            save_kw["te_lgb_inh"] += rl.predict(X_full_te) / 5.0

            rc = CatBoostRegressor(
                loss_function="MAE", iterations=1000, learning_rate=0.04, depth=6,
                l2_leaf_reg=5.0, random_seed=42 + fold, thread_count=6, verbose=0,
            )
            rc.fit(X_dense_tr[tr_i], y_inh[tr_i], eval_set=(X_dense_tr[va_i], y_inh[va_i]), early_stopping_rounds=70, verbose=False)
            save_kw["oof_cb_inh"][va_i] = rc.predict(X_dense_tr[va_i])
            save_kw["te_cb_inh"] += rc.predict(X_dense_te) / 5.0

        print(f"=== hERG (耗时 {time.time() - t_h:.1f}s) ===")
        for m in ("lgb_cls", "xgb_cls", "cb_cls"):
            print(f"   [{m:8s}] Butina 5-Fold Argmax MCC = {matthews_corrcoef(y_cls[h_mask], np.argmax(save_kw[f'oof_{m}'][h_mask], axis=1)):.4f}")

        # 辅助删失分类概率
        censor_names = ["HLM_CLint", "MDCK-MDR1_Papp", "PPB_fu", "RPTEC_Cytotoxicity"]
        for j, ep_name in enumerate(censor_names):
            for tag, mod_code in (("low", -1), ("high", 1)):
                measured = raw_mods[:, j] != -9
                y_bin = (raw_mods[:, j] == mod_code).astype(np.int32)
                if y_bin[measured].sum() < 50:
                    continue
                op = np.zeros(n_tr, dtype=np.float32)
                tp = np.zeros(n_te, dtype=np.float32)
                for fold in range(5):
                    tr_i = np.where(measured & (folds != fold))[0]
                    va_i = np.where(folds == fold)[0]
                    clf = lgb.LGBMClassifier(
                        n_estimators=260, learning_rate=0.04, num_leaves=23, colsample_bytree=0.35,
                        subsample=0.8, subsample_freq=1, min_child_samples=20, reg_lambda=3.0,
                        random_state=42 + fold, n_jobs=6, verbose=-1,
                    )
                    clf.fit(X_dense_tr[tr_i], y_bin[tr_i])
                    op[va_i] = clf.predict_proba(X_dense_tr[va_i])[:, 1]
                    tp += clf.predict_proba(X_dense_te)[:, 1] / 5.0
                save_kw[f"oof_censor_{ep_name}_{tag}"] = op
                save_kw[f"te_censor_{ep_name}_{tag}"] = tp

        np.savez_compressed(ck_h, **save_kw)

    print(f"\n✅ [GBDT-Fast] 全部完成并断点保存! 总耗时 {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
