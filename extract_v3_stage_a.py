"""
Phare Bio v3.0 阶段 A：纯 RDKit + scikit-learn + LightGBM 先验特征提取（严格隔离 PyTorch 避免 macOS OpenMP 段错误）
产出：
- data/pharebio/v3_stage_a.npz (X_rdkit_all, X_fp_all, X_fp_svd, X_prior, butina_folds, tr_knn_idx, tr_knn_sim, te_knn_idx, te_knn_sim, raw_censor_targets)
- data/pharebio/v3_smiles.json (供阶段 B PyTorch MPS 提取 ChemBERTa/MoLFormer 分子大模型特征)
"""

from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path

import joblib
import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator, rdPartialCharges
from rdkit.ML.Cluster import Butina
from sklearn.decomposition import TruncatedSVD
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import RobustScaler

from aidd_engine import featurize_mol as featurize_v2_3259

BASE_DIR = Path(__file__).resolve().parent
PHARE_DIR = BASE_DIR / "data" / "pharebio"
PRIOR_BUNDLE_PATH = BASE_DIR / "models" / "championship_10ep_ensemble.joblib"

_SMARTS_PATTERNS = [
    Chem.MolFromSmarts("[$([NX3;H2,H1;!$(NC=O)]),$([NX3;H0;!$(NC=O);!$(N=*)])]"),  # 脂肪/碱性胺
    Chem.MolFromSmarts("[NX4+]"),  # 季铵/质子化铵正离子
    Chem.MolFromSmarts("[CX3](=O)[OX2H1,OX1-]"),  # 羧酸/羧酸根
    Chem.MolFromSmarts("[SX4](=O)(=O)[NX3,OX2H,OX1-]"),  # 磺酰胺/磺酸
    Chem.MolFromSmarts("c1nnnn1"),  # 四氮唑
    Chem.MolFromSmarts("[OX2H][cX3]:[c]"),  # 酚羟基
    Chem.MolFromSmarts("[F]"),
    Chem.MolFromSmarts("[Cl]"),
    Chem.MolFromSmarts("[Br]"),
    Chem.MolFromSmarts("[#7;a]"),  # 芳香氮
    Chem.MolFromSmarts("[#16]"),  # 硫原子
    Chem.MolFromSmarts("[CX3](=O)[NX3]"),  # 酰胺键
    Chem.MolFromSmarts("[CX3]=[OX1]"),  # 羰基
    Chem.MolFromSmarts("[NX3][CX3](=[OX1])[NX3]"),  # 脲基
    Chem.MolFromSmarts("[#6;R]1[#6;R][#7;R][#6;R][#6;R][#6;R]1"),  # 哌啶环 (hERG经典药效团!)
    Chem.MolFromSmarts("[#6;R]1[#6;R][#7;R][#6;R][#6;R][#7;R]1"),  # 哌嗪环 (hERG经典药效团!)
    Chem.MolFromSmarts("c1ccccc1"),  # 苯环
    Chem.MolFromSmarts("[OX2H]"),  # 羟基
]


def compute_all_rdkit_and_ion_features(mols: list[Chem.Mol]) -> np.ndarray:
    desc_funcs = [fn for _, fn in Descriptors.descList]
    n_desc = len(desc_funcs)
    n_extra = 6 + len(_SMARTS_PATTERNS)
    out = np.zeros((len(mols), n_desc + n_extra), dtype=np.float32)

    for i, mol in enumerate(mols):
        if mol is None:
            continue
        for j, fn in enumerate(desc_funcs):
            try:
                val = float(fn(mol))
                if not math.isfinite(val):
                    val = 0.0
                val = max(-1e6, min(1e6, val))
            except Exception:
                val = 0.0
            out[i, j] = val

        pos_atoms = sum(1 for a in mol.GetAtoms() if a.GetFormalCharge() > 0)
        neg_atoms = sum(1 for a in mol.GetAtoms() if a.GetFormalCharge() < 0)
        net_charge = Chem.GetFormalCharge(mol)
        is_zwitterion = 1.0 if (pos_atoms > 0 and neg_atoms > 0) else 0.0
        try:
            mol_g = Chem.Mol(mol)
            rdPartialCharges.ComputeGasteigerCharges(mol_g)
            g_charges = [
                float(a.GetProp("_GasteigerCharge"))
                for a in mol_g.GetAtoms()
                if a.HasProp("_GasteigerCharge") and math.isfinite(float(a.GetProp("_GasteigerCharge")))
            ]
            max_q = max(g_charges) if g_charges else 0.0
            min_q = min(g_charges) if g_charges else 0.0
        except Exception:
            max_q, min_q = 0.0, 0.0

        base = n_desc
        out[i, base + 0] = net_charge
        out[i, base + 1] = pos_atoms
        out[i, base + 2] = neg_atoms
        out[i, base + 3] = is_zwitterion
        out[i, base + 4] = max(-2.0, min(2.0, max_q))
        out[i, base + 5] = max(-2.0, min(2.0, min_q))
        for k, pat in enumerate(_SMARTS_PATTERNS):
            if pat is not None:
                out[i, base + 6 + k] = float(len(mol.GetSubstructMatches(pat)))

    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def compute_multi_topology_fingerprints(mols: list[Chem.Mol]) -> tuple[np.ndarray, list]:
    g_ecfp4 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    g_ecfp6 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=1024)
    g_ap = rdFingerprintGenerator.GetAtomPairGenerator(fpSize=1024)
    g_tt = rdFingerprintGenerator.GetTopologicalTorsionGenerator(fpSize=512)
    g_rdk = rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=1024)

    X_fp = np.zeros((len(mols), 2048 + 1024 + 1024 + 512 + 1024 + 167), dtype=np.float32)
    bvs_ecfp4 = []
    empty_bv = DataStructs.ExplicitBitVect(2048)

    for i, mol in enumerate(mols):
        if mol is None:
            bvs_ecfp4.append(empty_bv)
            continue
        bvs_ecfp4.append(g_ecfp4.GetFingerprint(mol))
        c4 = np.log1p(g_ecfp4.GetCountFingerprintAsNumPy(mol).astype(np.float32))
        c6 = np.log1p(g_ecfp6.GetCountFingerprintAsNumPy(mol).astype(np.float32))
        cap = np.log1p(g_ap.GetCountFingerprintAsNumPy(mol).astype(np.float32))
        ctt = np.log1p(g_tt.GetCountFingerprintAsNumPy(mol).astype(np.float32))
        crdk = g_rdk.GetFingerprintAsNumPy(mol).astype(np.float32)
        maccs_bv = MACCSkeys.GenMACCSKeys(mol)
        maccs_arr = np.zeros((167,), dtype=np.float32)
        DataStructs.ConvertToNumpyArray(maccs_bv, maccs_arr)
        X_fp[i] = np.concatenate([c4, c6, cap, ctt, crdk, maccs_arr])

    return X_fp, bvs_ecfp4


def compute_taylor_butina_folds(train_bvs: list, n_splits: int = 5, dist_thresh: float = 0.35) -> np.ndarray:
    nfps = len(train_bvs)
    dists = []
    for i in range(1, nfps):
        sims = DataStructs.BulkTanimotoSimilarity(train_bvs[i], train_bvs[:i])
        dists.extend([1.0 - x for x in sims])
    clusters = Butina.ClusterData(dists, nfps, dist_thresh, isDistData=True)

    cluster_ids = np.zeros(nfps, dtype=np.int64)
    for cid, members in enumerate(clusters):
        for m in members:
            cluster_ids[m] = cid

    gkf = GroupKFold(n_splits=n_splits)
    fold_assignments = np.zeros(nfps, dtype=np.int64)
    for fold_idx, (_, val_idx) in enumerate(gkf.split(np.zeros((nfps, 1)), groups=cluster_ids)):
        fold_assignments[val_idx] = fold_idx

    print(f"   Taylor-Butina 聚类完成: {nfps} 训练分子 -> {len(clusters)} 独立化学簇 -> {n_splits} 折")
    return fold_assignments


def compute_similarity_matrix(query_bvs: list, train_bvs: list, top_k: int = 16) -> tuple[np.ndarray, np.ndarray]:
    n_query = len(query_bvs)
    same = n_query == len(train_bvs)
    knn_idx = np.zeros((n_query, top_k), dtype=np.int32)
    knn_sim = np.zeros((n_query, top_k), dtype=np.float32)
    for i in range(n_query):
        sims = np.array(DataStructs.BulkTanimotoSimilarity(query_bvs[i], train_bvs), dtype=np.float32)
        if same:
            sims[i] = -1.0
        top_i = np.argpartition(sims, -top_k)[-top_k:]
        order = np.argsort(sims[top_i])[::-1]
        sorted_i = top_i[order]
        knn_idx[i] = sorted_i
        knn_sim[i] = sims[sorted_i]
    return knn_idx, knn_sim


def build_raw_censor_targets(train_rows: list[dict[str, str]]) -> tuple[np.ndarray, list[str]]:
    """从 pharebio_train_raw.csv 对齐每个训练分子的删失指示符与边界值 (用于辅助建模)"""
    raw_map: dict[str, dict[str, str]] = {}
    with (PHARE_DIR / "pharebio_train_raw.csv").open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            raw_map[r["Molecule_Name"].strip()] = r

    # 4 endpoints x (exact_or_censored_value, modifier: -1=<, 0==, 1=>, -9=missing)
    eps = ["HLM_CLint", "MDCK-MDR1_Papp", "PPB_fu", "RPTEC_Cytotoxicity"]
    vals = np.full((len(train_rows), len(eps)), np.nan, dtype=np.float32)
    mods = np.full((len(train_rows), len(eps)), -9, dtype=np.int8)

    for i, r in enumerate(train_rows):
        name = r["Molecule_Name"].strip()
        rr = raw_map.get(name)
        if not rr:
            continue
        for j, ep in enumerate(eps):
            m = (rr.get(f"{ep}_modifier") or "").strip()
            v = (rr.get(ep) or "").strip()
            if not m or not v:
                continue
            try:
                fv = float(v)
                if math.isfinite(fv):
                    vals[i, j] = fv
                    mods[i, j] = -1 if m == "<" else (1 if m == ">" else 0)
            except ValueError:
                pass
    return vals, mods, eps


def main() -> None:
    t0 = time.time()
    with (PHARE_DIR / "pharebio_train.csv").open("r", encoding="utf-8") as f:
        train_rows = list(csv.DictReader(f))
    with (PHARE_DIR / "pharebio_test_blinded.csv").open("r", encoding="utf-8") as f:
        test_rows = list(csv.DictReader(f))

    train_smiles = [r["SMILES"].strip() for r in train_rows]
    test_smiles = [r["SMILES"].strip() for r in test_rows]
    all_smiles = train_smiles + test_smiles
    n_tr = len(train_smiles)

    print(f"1. 解析 {len(all_smiles)} 分子 (Train={n_tr}, Test={len(test_smiles)})...")
    all_mols = [Chem.MolFromSmiles(s) for s in all_smiles]
    can_smiles = [Chem.MolToSmiles(m, canonical=True) if m is not None else s for m, s in zip(all_mols, all_smiles)]
    (PHARE_DIR / "v3_smiles.json").write_text(json.dumps({"n_train": n_tr, "can_smiles": can_smiles}), encoding="utf-8")

    print("2. 提取 RDKit 全量 217 维 2D 描述符 + 24 维抗菌药电荷/SMARTS 特征...")
    X_rdkit_raw = compute_all_rdkit_and_ion_features(all_mols)
    col_std = np.std(X_rdkit_raw[:n_tr], axis=0)
    keep_mask = col_std > 1e-6
    X_rdkit_clean = X_rdkit_raw[:, keep_mask]
    scaler = RobustScaler(quantile_range=(5.0, 95.0))
    X_rdkit_tr = np.clip(scaler.fit_transform(X_rdkit_clean[:n_tr]), -15.0, 15.0).astype(np.float32)
    X_rdkit_te = np.clip(scaler.transform(X_rdkit_clean[n_tr:]), -15.0, 15.0).astype(np.float32)
    X_rdkit_all = np.vstack([X_rdkit_tr, X_rdkit_te])
    print(f"   保留有效理化+电离特征: {X_rdkit_all.shape[1]} 维 ({time.time() - t0:.1f}s)")

    print("3. 提取 5,799 维多拓扑指纹 (ECFP4/6 + AtomPair + Torsion + RDKitFP + MACCS) + 128 维 SVD...")
    X_fp_all, all_bvs = compute_multi_topology_fingerprints(all_mols)
    svd_fp = TruncatedSVD(n_components=128, random_state=42)
    X_fp_svd = svd_fp.fit_transform(X_fp_all).astype(np.float32)
    print(f"   多拓扑指纹完成: {X_fp_all.shape[1]} 维 ({time.time() - t0:.1f}s)")

    print("4. 提取外部 10,231 分子 10 端点 ADMET 迁移先验 (纯 CPU 无 torch 安全进程)...")
    X_v2_base = np.vstack([featurize_v2_3259(m) if m is not None else np.zeros(3259, dtype=np.float32) for m in all_mols])
    prior_models = joblib.load(PRIOR_BUNDLE_PATH).get("models", {})
    prior_keys = ["CYP1A2", "CYP2C9", "CYP2D6", "CYP3A4", "LogD", "KSOL", "HLM_CLint", "MLM_CLint", "Caco2_Papp", "MPPB"]
    prior_cols = []
    for k in prior_keys:
        if k in prior_models:
            pred = prior_models[k].predict(X_v2_base).astype(np.float32).reshape(-1, 1)
            prior_cols.append(pred)
    X_prior = np.hstack(prior_cols) if prior_cols else np.zeros((len(all_mols), 1), dtype=np.float32)
    print(f"   外部先验完成: {X_prior.shape} ({time.time() - t0:.1f}s)")

    print("5. Taylor-Butina 聚类 5-Fold 切分 + Tanimoto Top-16 近邻矩阵...")
    train_bvs = all_bvs[:n_tr]
    test_bvs = all_bvs[n_tr:]
    butina_folds = compute_taylor_butina_folds(train_bvs, n_splits=5, dist_thresh=0.35)
    tr_knn_idx, tr_knn_sim = compute_similarity_matrix(train_bvs, train_bvs, top_k=16)
    te_knn_idx, te_knn_sim = compute_similarity_matrix(test_bvs, train_bvs, top_k=16)

    print("6. 对齐 pharebio_train_raw.csv 删失标签...")
    raw_vals, raw_mods, _ = build_raw_censor_targets(train_rows)

    out_path = PHARE_DIR / "v3_stage_a.npz"
    np.savez_compressed(
        out_path,
        X_rdkit_all=X_rdkit_all,
        X_fp_all=X_fp_all,
        X_fp_svd=X_fp_svd,
        X_prior=X_prior,
        butina_folds=butina_folds,
        tr_knn_idx=tr_knn_idx,
        tr_knn_sim=tr_knn_sim,
        te_knn_idx=te_knn_idx,
        te_knn_sim=te_knn_sim,
        raw_vals=raw_vals,
        raw_mods=raw_mods,
    )
    print(f"✅ 阶段 A 完成! 保存至 {out_path} ({out_path.stat().st_size / 1024 / 1024:.1f} MB, 耗时 {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
