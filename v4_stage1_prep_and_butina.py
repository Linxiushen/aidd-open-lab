#!/usr/bin/env python3
"""
OpenADMET x Phare Bio v4.0 Championship — Stage 1 (Pure CPU, No PyTorch)
Author: Xulin Chen (Leon S Kennedy / @Linxiushen)

1. Loads ALL 6,514 training compounds from 2026-12-23 stereochemistry-fixed
   pharebio_train_raw_20261223.csv (preserving exact '=', '<', '>' modifiers)
   + 2,789 blinded test compounds = 9,303 molecules.
2. Builds TRUE official Taylor-Butina 5-Fold CV at Tanimoto >= 0.35
   (RDKit Butina distThresh = 1.0 - 0.35 = 0.65!) so CV mirrors blind test 1:1.
3. Extracts:
   - RDKit full 2D + ionization/zwitterion/pharmacophore SMARTS descriptors
   - Selected fast Mordred 2D topological/electrotopological descriptors
   - 6,823-dim multi-topology count + FCFP4 pharmacophore fingerprints + 160-dim SVD
   - 10-endpoint external ADMET v2 priors + Top-32 Tanimoto similarity graph
"""

from __future__ import annotations

import csv
import json
import math
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
from mordred import Calculator, descriptors as m_desc
from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator, rdPartialCharges
from rdkit.ML.Cluster import Butina
from sklearn.decomposition import TruncatedSVD
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import RobustScaler

from aidd_engine import featurize_mol as featurize_v2_3259

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent
FOUND_DIR = BASE_DIR / "data" / "v4_foundation"
PHARE_DIR = BASE_DIR / "data" / "pharebio"
CKPT_DIR = BASE_DIR / "data" / "v4_ckpts"
PRIOR_BUNDLE_PATH = BASE_DIR / "models" / "championship_10ep_ensemble.joblib"

REG_SPECS = [
    ("HLM_CLint", True),
    ("MDCK-MDR1_Papp", True),
    ("PPB_fu", True),
    ("RPTEC_Cytotoxicity", False),
]

_SMARTS_PATTERNS = [
    Chem.MolFromSmarts("[$([NX3;H2,H1;!$(NC=O)]),$([NX3;H0;!$(NC=O);!$(N=*)])]"),  # basic amine
    Chem.MolFromSmarts("[NX4+]"),  # quaternary / protonated ammonium
    Chem.MolFromSmarts("[CX3](=O)[OX2H1,OX1-]"),  # carboxylic acid
    Chem.MolFromSmarts("[SX4](=O)(=O)[NX3,OX2H,OX1-]"),  # sulfonamide/sulfonic
    Chem.MolFromSmarts("c1nnnn1"),  # tetrazole
    Chem.MolFromSmarts("[OX2H][cX3]:[c]"),  # phenol
    Chem.MolFromSmarts("[F]"),
    Chem.MolFromSmarts("[Cl]"),
    Chem.MolFromSmarts("[Br]"),
    Chem.MolFromSmarts("[#7;a]"),  # aromatic N
    Chem.MolFromSmarts("[#16]"),  # sulfur
    Chem.MolFromSmarts("[CX3](=O)[NX3]"),  # amide
    Chem.MolFromSmarts("[CX3]=[OX1]"),  # carbonyl
    Chem.MolFromSmarts("[NX3][CX3](=[OX1])[NX3]"),  # urea
    Chem.MolFromSmarts("[#6;R]1[#6;R][#7;R][#6;R][#6;R][#6;R]1"),  # piperidine (hERG!)
    Chem.MolFromSmarts("[#6;R]1[#6;R][#7;R][#6;R][#6;R][#7;R]1"),  # piperazine (hERG!)
    Chem.MolFromSmarts("c1ccccc1"),  # phenyl
    Chem.MolFromSmarts("[OX2H]"),  # hydroxyl
    Chem.MolFromSmarts("[#6;r8,#6;r9,#6;r10,#6;r11,#6;r12]"),  # macrocycle ring atom (antibiotics!)
    Chem.MolFromSmarts("[CX3](=O)N1[CX4][CX4]1"),  # beta-lactam (antibiotics!)
    Chem.MolFromSmarts("[NX3][CX4H]([CX4])[CX3](=O)"),  # peptide backbone motif
]


def compute_rdkit_and_mordred(mols: list[Chem.Mol], n_tr: int) -> np.ndarray:
    desc_funcs = [fn for _, fn in Descriptors.descList]
    n_desc = len(desc_funcs)
    n_extra = 8 + len(_SMARTS_PATTERNS)
    out_rdk = np.zeros((len(mols), n_desc + n_extra), dtype=np.float32)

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
            out_rdk[i, j] = val

        pos_atoms = sum(1 for a in mol.GetAtoms() if a.GetFormalCharge() > 0)
        neg_atoms = sum(1 for a in mol.GetAtoms() if a.GetFormalCharge() < 0)
        net_charge = Chem.GetFormalCharge(mol)
        is_zwitterion = 1.0 if (pos_atoms > 0 and neg_atoms > 0) else 0.0
        n_rings_macro = sum(1 for ring in mol.GetRingInfo().AtomRings() if len(ring) >= 10)
        max_ring_sz = max((len(ring) for ring in mol.GetRingInfo().AtomRings()), default=0)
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
        out_rdk[i, base + 0] = net_charge
        out_rdk[i, base + 1] = pos_atoms
        out_rdk[i, base + 2] = neg_atoms
        out_rdk[i, base + 3] = is_zwitterion
        out_rdk[i, base + 4] = max(-2.0, min(2.0, max_q))
        out_rdk[i, base + 5] = max(-2.0, min(2.0, min_q))
        out_rdk[i, base + 6] = float(n_rings_macro)
        out_rdk[i, base + 7] = float(max_ring_sz)
        for k, pat in enumerate(_SMARTS_PATTERNS):
            if pat is not None:
                out_rdk[i, base + 8 + k] = float(len(mol.GetSubstructMatches(pat)))

    # Selected fast Mordred 2D families (Autocorrelation, EState, MoeType, BCUT, Chi, TopoPSA, Lipinski, SLogP)
    fast_modules = [
        m_desc.Autocorrelation,
        m_desc.AtomCount,
        m_desc.BondCount,
        m_desc.CarbonTypes,
        m_desc.Constitutional,
        m_desc.EState,
        m_desc.HydrogenBond,
        m_desc.MoeType,
        m_desc.Polarizability,
        m_desc.RingCount,
        m_desc.RotatableBond,
        m_desc.SLogP,
        m_desc.TopoPSA,
        m_desc.TopologicalIndex,
        m_desc.ZagrebIndex,
    ]
    calc = Calculator(fast_modules, ignore_3D=True)
    print(f"   Computing {len(calc.descriptors)} fast Mordred 2D descriptors across {len(mols)} molecules...")
    m_df = calc.pandas(mols, nproc=6, quiet=True)
    m_mat = np.zeros((len(mols), len(calc.descriptors)), dtype=np.float32)
    for j, col in enumerate(m_df.columns):
        arr = np.array([float(v) if isinstance(v, (int, float, np.number)) and math.isfinite(float(v)) else np.nan for v in m_df[col]], dtype=np.float32)
        nan_frac = float(np.isnan(arr[:n_tr]).mean())
        if nan_frac < 0.15:
            med = float(np.nanmedian(arr[:n_tr])) if not np.isnan(arr[:n_tr]).all() else 0.0
            arr = np.where(np.isnan(arr), med, arr)
            m_mat[:, j] = np.clip(arr, -1e6, 1e6)

    raw_comb = np.hstack([np.nan_to_num(out_rdk, nan=0.0, posinf=0.0, neginf=0.0), m_mat])
    col_std = np.std(raw_comb[:n_tr], axis=0)
    keep = col_std > 1e-6
    clean = raw_comb[:, keep]

    # Deduplicate near-collinear exact duplicates by rounded std/mean hash
    scaler = RobustScaler(quantile_range=(5.0, 95.0))
    tr_s = np.clip(scaler.fit_transform(clean[:n_tr]), -15.0, 15.0).astype(np.float32)
    te_s = np.clip(scaler.transform(clean[n_tr:]), -15.0, 15.0).astype(np.float32)
    return np.vstack([tr_s, te_s])


def compute_fingerprints(mols: list[Chem.Mol]) -> tuple[np.ndarray, list]:
    g_ecfp4 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    g_ecfp6 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=1024)
    # Pharmacophore Feature-Morgan FCFP4 (crucial for hERG basic-N/hydrophobic distance & passive permeability!)
    inv_gen = rdFingerprintGenerator.GetMorganFeatureAtomInvGen()
    g_fcfp4 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024, atomInvariantsGenerator=inv_gen)
    g_ap = rdFingerprintGenerator.GetAtomPairGenerator(fpSize=1024)
    g_tt = rdFingerprintGenerator.GetTopologicalTorsionGenerator(fpSize=512)
    g_rdk = rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=1024)

    X_fp = np.zeros((len(mols), 2048 + 1024 + 1024 + 1024 + 512 + 1024 + 167), dtype=np.float32)
    bvs_ecfp4 = []
    empty_bv = DataStructs.ExplicitBitVect(2048)

    for i, mol in enumerate(mols):
        if mol is None:
            bvs_ecfp4.append(empty_bv)
            continue
        bvs_ecfp4.append(g_ecfp4.GetFingerprint(mol))
        c4 = np.log1p(g_ecfp4.GetCountFingerprintAsNumPy(mol).astype(np.float32))
        c6 = np.log1p(g_ecfp6.GetCountFingerprintAsNumPy(mol).astype(np.float32))
        cf4 = np.log1p(g_fcfp4.GetCountFingerprintAsNumPy(mol).astype(np.float32))
        cap = np.log1p(g_ap.GetCountFingerprintAsNumPy(mol).astype(np.float32))
        ctt = np.log1p(g_tt.GetCountFingerprintAsNumPy(mol).astype(np.float32))
        crdk = g_rdk.GetFingerprintAsNumPy(mol).astype(np.float32)
        maccs_bv = MACCSkeys.GenMACCSKeys(mol)
        maccs_arr = np.zeros((167,), dtype=np.float32)
        DataStructs.ConvertToNumpyArray(maccs_bv, maccs_arr)
        X_fp[i] = np.concatenate([c4, c6, cf4, cap, ctt, crdk, maccs_arr])

    return X_fp, bvs_ecfp4


def compute_official_butina_folds(train_bvs: list, strat_labels: np.ndarray, n_splits: int = 5) -> np.ndarray:
    """Official split: Taylor-Butina on 2048-bit ECFP4 at Tanimoto >= 0.35 => distThresh = 0.65!"""
    nfps = len(train_bvs)
    dists = []
    for i in range(1, nfps):
        sims = DataStructs.BulkTanimotoSimilarity(train_bvs[i], train_bvs[:i])
        dists.extend([1.0 - x for x in sims])
    clusters = Butina.ClusterData(dists, nfps, 0.65, isDistData=True)

    cluster_ids = np.zeros(nfps, dtype=np.int64)
    for cid, members in enumerate(clusters):
        for m in members:
            cluster_ids[m] = cid

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
    folds = np.zeros(nfps, dtype=np.int64)
    for fold_idx, (_, val_idx) in enumerate(sgkf.split(np.zeros((nfps, 1)), strat_labels, groups=cluster_ids)):
        folds[val_idx] = fold_idx

    sizes = [int((folds == f).sum()) for f in range(n_splits)]
    print(f"   OFFICIAL Taylor-Butina (Tanimoto>=0.35, distThresh=0.65): {nfps} mols -> {len(clusters)} clusters -> fold sizes={sizes}")
    return folds


def compute_similarity_matrix(query_bvs: list, train_bvs: list, top_k: int = 32) -> tuple[np.ndarray, np.ndarray]:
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


def main() -> None:
    t0 = time.time()
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    with (FOUND_DIR / "pharebio_train_raw_20261223.csv").open("r", encoding="utf-8") as f:
        train_rows = list(csv.DictReader(f))
    with (PHARE_DIR / "pharebio_test_blinded.csv").open("r", encoding="utf-8") as f:
        test_rows = list(csv.DictReader(f))

    n_tr = len(train_rows)
    n_te = len(test_rows)
    train_smiles = [r["SMILES"].strip() for r in train_rows]
    test_smiles = [r["SMILES"].strip() for r in test_rows]
    all_smiles = train_smiles + test_smiles

    print(f"1. Parsing {len(all_smiles)} molecules (Train_raw={n_tr}, Test={n_te})...")
    all_mols = [Chem.MolFromSmiles(s) for s in all_smiles]
    can_smiles = [Chem.MolToSmiles(m, canonical=True) if m is not None else s for m, s in zip(all_mols, all_smiles)]

    # Build exact uncensored (=) and censored (<, >) label matrices in evaluation scale (log10 for first 3, linear for RPTEC)
    # mods: 0 = exact ('='), -1 = left-censored ('<'), +1 = right-censored ('>'), -9 = missing
    y_val = np.full((n_tr, 4), np.nan, dtype=np.float64)
    y_mod = np.full((n_tr, 4), -9, dtype=np.int8)
    for j, (ep, is_l10) in enumerate(REG_SPECS):
        for i, r in enumerate(train_rows):
            ms = (r.get(f"{ep}_modifier") or "").strip()
            vs = (r.get(ep) or "").strip()
            if not ms or not vs:
                continue
            try:
                v = float(vs)
                if math.isfinite(v):
                    if not is_l10:
                        y_val[i, j] = v
                        y_mod[i, j] = 0 if ms == "=" else (-1 if ms == "<" else 1)
                    elif v > 0:
                        y_val[i, j] = math.log10(v)
                        y_mod[i, j] = 0 if ms == "=" else (-1 if ms == "<" else 1)
                    elif ms == "<":
                        # MDCK-MDR1_Papp '< 0' censored rows: set placeholder, refine to 1st-pct exact below
                        y_val[i, j] = -1.5
                        y_mod[i, j] = -1
            except ValueError:
                pass
        if is_l10 and (y_mod[:, j] == 0).any() and (y_mod[:, j] == -1).any():
            low_b = float(np.percentile(y_val[y_mod[:, j] == 0, j], 1.0))
            mask_zero_censor = (y_mod[:, j] == -1) & (y_val[:, j] == -1.5)
            y_val[mask_zero_censor, j] = low_b

    y_herg_cls = np.full(n_tr, -1, dtype=np.int64)
    y_herg_inh = np.full(n_tr, np.nan, dtype=np.float64)
    for i, r in enumerate(train_rows):
        ts = (r.get("hERG_Tier") or "").strip()
        ins = (r.get("hERG_Inhibition") or "").strip()
        if ts:
            tv = int(float(ts))
            y_herg_cls[i] = tv
            if ins:
                y_herg_inh[i] = max(-35.0, min(135.0, float(ins)))

    for j, (ep, _) in enumerate(REG_SPECS):
        print(f"   [{ep:18s}] exact(=)={int((y_mod[:, j]==0).sum()):4d} | <={int((y_mod[:, j]==-1).sum()):4d} | >={int((y_mod[:, j]==1).sum()):3d}")
    print(f"   [hERG_Tier         ] exact(=)={int((y_herg_cls>=0).sum()):4d}")

    print("2. Extracting RDKit 2D + Antibiotic SMARTS + Mordred 2D descriptors...")
    X_physchem = compute_rdkit_and_mordred(all_mols, n_tr)
    print(f"   Clean scaled physchem+Mordred matrix: {X_physchem.shape} ({time.time() - t0:.1f}s)")

    print("3. Extracting 6,823-dim Multi-Topology + FCFP4 Pharmacophore Count Fingerprints + 160-dim SVD...")
    X_fp, all_bvs = compute_fingerprints(all_mols)
    X_fp_svd = TruncatedSVD(n_components=160, random_state=42).fit_transform(X_fp).astype(np.float32)
    print(f"   Fingerprints ready: {X_fp.shape} ({time.time() - t0:.1f}s)")

    print("4. Extracting v2 10-endpoint external ADMET priors...")
    X_v2 = np.vstack([featurize_v2_3259(m) if m is not None else np.zeros(3259, dtype=np.float32) for m in all_mols])
    p_models = joblib.load(PRIOR_BUNDLE_PATH).get("models", {})
    p_keys = ["CYP1A2", "CYP2C9", "CYP2D6", "CYP3A4", "LogD", "KSOL", "HLM_CLint", "MLM_CLint", "Caco2_Papp", "MPPB"]
    X_prior_v2 = np.hstack([p_models[k].predict(X_v2).astype(np.float32).reshape(-1, 1) for k in p_keys if k in p_models])

    print("5. Building OFFICIAL Tanimoto >= 0.35 (distThresh=0.65) Taylor-Butina 5-Fold split & Top-32 kNN...")
    strat_lbl = np.where(y_herg_cls >= 0, y_herg_cls, 3)
    folds = compute_official_butina_folds(all_bvs[:n_tr], strat_lbl, n_splits=5)
    tr_knn_idx, tr_knn_sim = compute_similarity_matrix(all_bvs[:n_tr], all_bvs[:n_tr], top_k=32)
    te_knn_idx, te_knn_sim = compute_similarity_matrix(all_bvs[n_tr:], all_bvs[:n_tr], top_k=32)

    (CKPT_DIR / "v4_smiles.json").write_text(
        json.dumps({"n_train": n_tr, "n_test": n_te, "all_smiles": all_smiles, "can_smiles": can_smiles}),
        encoding="utf-8",
    )
    out_npz = CKPT_DIR / "v4_stage1.npz"
    np.savez_compressed(
        out_npz,
        X_physchem=X_physchem,
        X_fp=X_fp,
        X_fp_svd=X_fp_svd,
        X_prior_v2=X_prior_v2,
        folds=folds,
        y_val=y_val,
        y_mod=y_mod,
        y_herg_cls=y_herg_cls,
        y_herg_inh=y_herg_inh,
        tr_knn_idx=tr_knn_idx,
        tr_knn_sim=tr_knn_sim,
        te_knn_idx=te_knn_idx,
        te_knn_sim=te_knn_sim,
    )
    print(f"✅ Stage 1 COMPLETE! Saved {out_npz} ({out_npz.stat().st_size/1024/1024:.1f} MB in {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
