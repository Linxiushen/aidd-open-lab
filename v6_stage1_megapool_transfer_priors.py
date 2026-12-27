#!/usr/bin/env python3
"""
OpenADMET x Phare Bio v6.0 World-Top-5 Sprint — Stage 1 (Pure CPU: 26 Zero-Leakage Public Cytotoxicity, pKa, Biogen-ADME & 306k-hERG Transfer Priors)
Author: Xulin Chen (Leon S Kennedy / @Linxiushen)

STRICTLY ISOLATED FROM PYTORCH (prevents macOS OpenMP SIGSEGV).
100% Public Open-Science Datasets (Proprietary Data = False).
Every external compound sharing a connectivity InChIKey with ANY Phare Bio train or test compound is EXCLUDED
prior to training so there is ZERO target leakage and ZERO train-vs-test domain distortion!

26 Experimental Priors Extracted for all 9,303 Phare Bio Molecules:
  [Cytotoxicity & Organ Stress — 11 Priors targeting RPTEC_Cytotoxicity]:
    0: Tox21_SR_MMP      (Mitochondrial Membrane Potential Disruption — #1 renal RPTEC mechanism!)
    1: Tox21_SR_p53      (p53 Apoptosis / DNA-damage cytotoxicity)
    2: Tox21_SR_ARE      (Oxidative Stress Antioxidant Response)
    3: Tox21_SR_HSE      (Heat-Shock Cellular Stress)
    4: Tox21_SR_ATAD5    (Genotoxic Stress)
    5: Tox21_NR_AhR      (AhR Xenobiotic Stress)
    6: Tox21_Mean_Rate   (Composite Empirical Cytotoxicity Burden across all 12 Tox21 assays)
    7: ClinTox_CT_TOX    (FDA Clinical Trial Toxicity)
    8: TDC_LD50          (7,385-compound Acute Organism Toxicity LD50)
    9: TDC_DILI          (Drug-Induced Organ Injury)
   10: TDC_Ames          (7,278-compound Electrophilic Mutagenicity)
  [Ionization & Exact-Assay Industrial ADME — 10 Priors targeting HLM, MDCK, PPB_fu]:
   11: OpenADMET_pKa     (7,246 experimental Acid/Base pKa measurements)
   12: Biogen_HLM_CLint  (3,086 Biogen log HLM CLint)
   13: Biogen_RLM_CLint  (3,053 Biogen log RLM CLint)
   14: ASAP_HLM_CLint    (407 ASAP log10 HLM CLint)
   15: TDC_HLM_Stab      (6,013 NCATS HLM Metabolic Stability)
   16: Biogen_MDCK_ER    (2,641 Biogen log MDR1-MDCK Efflux Ratio)
   17: ASAP_MDCK_Papp    (551 ASAP log10 MDR1-MDCKII Papp)
   18: TDC_PAMPA_NCATS   (2,034 NCATS Passive Permeability)
   19: Biogen_hPPB       (1,794 Biogen log Human PPB % Unbound — exact human PPB_fu match!)
   20: TDC_PPBR_AZ       (1,614 AstraZeneca log10 Human PPB Unbound Fraction)
  [Massive Experimental hERG — 5 Priors targeting hERG_Tier & hERG_Inhibition]:
   21: TDC_hERG_Karim    (13,445 curated hERG blocker probability)
   22: TDC_hERG_Classic  (655 clinical hERG blocker probability)
   23: hERGCentral_10uM  (Continuous % hERG Inhibition at 10 uM from active-enriched 45k TDC_herg_central_at_10um)
   24: hERGCentral_1uM   (Continuous % hERG Inhibition at 1 uM from active-enriched 45k TDC_herg_central_at_1um)
   25: hERGCentral_Cls   (Binary hERG blocker probability from active-enriched 45k TDC_herg_central_inhib)
"""

from __future__ import annotations

import csv
import json
import math
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import lightgbm as lgb
import numpy as np
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, Lipinski, MACCSkeys, rdFingerprintGenerator, rdMolDescriptors
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent
D_DIR = BASE_DIR / "data" / "v6_megapool" / "datasets"
CK4_DIR = BASE_DIR / "data" / "v4_ckpts"
CK6_DIR = BASE_DIR / "data" / "v6_ckpts"


def _fast_mol_features_chunk(smiles_chunk: list[str]) -> np.ndarray:
    """Fast 2,843-dim representation (25 fast 2D physchem + Count Chiral ECFP4-1536 + Chiral FCFP4-768 + AtomPair-347 + MACCS-167)
    capable of featurizing 90,000+ external compounds in ~20s across 6 cores!"""
    n = len(smiles_chunk)
    out = np.zeros((n, 25 + 1536 + 768 + 384 + 167), dtype=np.float32)

    g_ec4 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1536, includeChirality=True)
    inv_f = rdFingerprintGenerator.GetMorganFeatureAtomInvGen()
    g_fc4 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=768, includeChirality=True, atomInvariantsGenerator=inv_f)
    g_ap = rdFingerprintGenerator.GetAtomPairGenerator(fpSize=384, includeChirality=True)

    for i, smi in enumerate(smiles_chunk):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        try:
            mw = Descriptors.MolWt(mol)
            logp, mr = Crippen.MolLogP(mol), Crippen.MolMR(mol)
            tpsa = rdMolDescriptors.CalcTPSA(mol)
            hbd = Lipinski.NumHDonors(mol)
            hba = Lipinski.NumHAcceptors(mol)
            rot = Lipinski.NumRotatableBonds(mol)
            rings = rdMolDescriptors.CalcNumRings(mol)
            arom = rdMolDescriptors.CalcNumAromaticRings(mol)
            aliph = rdMolDescriptors.CalcNumAliphaticRings(mol)
            het = rdMolDescriptors.CalcNumHeteroatoms(mol)
            fsp3 = rdMolDescriptors.CalcFractionCSP3(mol)
            heavy = float(mol.GetNumHeavyAtoms())
            fchg = float(Chem.GetFormalCharge(mol))
            pos_a = sum(1 for a in mol.GetAtoms() if a.GetFormalCharge() > 0)
            neg_a = sum(1 for a in mol.GetAtoms() if a.GetFormalCharge() < 0)
            hal = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() in (9, 17, 35, 53))
            n_cnt = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 7)
            o_cnt = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 8)
            s_cnt = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 16)
            basic_n = sum(
                1 for a in mol.GetAtoms()
                if a.GetAtomicNum() == 7 and not a.GetIsAromatic() and a.GetTotalNumHs() >= 0 and sum(1 for nb in a.GetNeighbors() if nb.GetAtomicNum() == 8 or (nb.GetAtomicNum() == 6 and any(b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtom(nb).GetAtomicNum() == 8 for b in nb.GetBonds()))) == 0
            )
            acid_o = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 8 and a.GetTotalNumHs() == 1)
            spiro = rdMolDescriptors.CalcNumSpiroAtoms(mol)
            bridge = rdMolDescriptors.CalcNumBridgeheadAtoms(mol)
            labute = rdMolDescriptors.CalcLabuteASA(mol)
            phys = np.array([
                mw, logp, mr, tpsa, hbd, hba, rot, rings, arom, aliph, het, fsp3,
                heavy, fchg, pos_a, neg_a, hal, n_cnt, o_cnt, s_cnt, basic_n, acid_o, spiro, bridge, labute,
            ], dtype=np.float32)
            out[i, :25] = np.nan_to_num(phys, nan=0.0, posinf=0.0, neginf=0.0)
        except Exception:
            pass

        f1 = np.log1p(g_ec4.GetCountFingerprintAsNumPy(mol).astype(np.float32))
        f2 = np.log1p(g_fc4.GetCountFingerprintAsNumPy(mol).astype(np.float32))
        f3 = np.log1p(g_ap.GetCountFingerprintAsNumPy(mol).astype(np.float32))
        mc = np.array(MACCSkeys.GenMACCSKeys(mol), dtype=np.float32)
        out[i, 25:] = np.concatenate([f1, f2, f3, mc])
    return out


def featurize_smiles_pool(smiles_list: list[str]) -> np.ndarray:
    chunks = [smiles_list[i : i + 1500] for i in range(0, len(smiles_list), 1500)]
    with ProcessPoolExecutor(max_workers=6) as ex:
        parts = list(ex.map(_fast_mol_features_chunk, chunks))
    return np.vstack(parts)


def _canon_and_ik_chunk(raw_smiles: list[str]) -> list[tuple[str, str]]:
    res = []
    for s in raw_smiles:
        if not s:
            res.append(("", ""))
            continue
        m = Chem.MolFromSmiles(s)
        if m is None:
            res.append(("", ""))
            continue
        try:
            cs = Chem.MolToSmiles(m, isomericSmiles=True)
            ik = Chem.MolToInchiKey(m).split("-")[0]
            res.append((cs, ik))
        except Exception:
            res.append(("", ""))
    return res


def load_tasks_and_unique_pool(phare_iks: set[str]):
    """Load all 26 external tasks, deduplicating SMILES into one master pool for single-pass featurization!"""
    tasks = []  # list of dict(name, is_cls, pairs=[(raw_smi, float_y)])

    # 1. Tox21 (6 key stress/cytotoxicity endpoints + 1 composite burden)
    tox21_cols = ["SR-MMP", "SR-p53", "SR-ARE", "SR-HSE", "SR-ATAD5", "NR-AhR"]
    tox21_all_cols = ["NR-AR", "NR-AR-LBD", "NR-AhR", "NR-Aromatase", "NR-ER", "NR-ER-LBD", "NR-PPAR-gamma", "SR-ARE", "SR-ATAD5", "SR-HSE", "SR-MMP", "SR-p53"]
    t21_buckets = {c: [] for c in tox21_cols}
    t21_comp = []
    with (D_DIR / "MoleculeNet_Tox21.csv").open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            s = (r.get("SMILES") or "").strip()
            if not s:
                continue
            vals = []
            for c in tox21_all_cols:
                v = (r.get(c) or "").strip()
                if v in ("0", "1", "0.0", "1.0"):
                    fv = float(v)
                    vals.append(fv)
                    if c in t21_buckets:
                        t21_buckets[c].append((s, fv))
            if len(vals) >= 4:
                t21_comp.append((s, float(np.mean(vals))))
    for c in tox21_cols:
        tasks.append({"name": f"Tox21_{c.replace('-', '_')}", "is_cls": True, "pairs": t21_buckets[c]})
    tasks.append({"name": "Tox21_Mean_Burden", "is_cls": False, "pairs": t21_comp})

    # 2. ClinTox, LD50, DILI, Ames
    def _read_simple(fn: str, smi_col: str, y_col: str, transform=None):
        prs = []
        with (D_DIR / fn).open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                s = (r.get(smi_col) or "").strip()
                ys = (r.get(y_col) or "").strip()
                if not s or not ys:
                    continue
                try:
                    yv = float(ys)
                    if math.isfinite(yv):
                        if transform is not None:
                            yv = transform(yv)
                        if math.isfinite(yv):
                            prs.append((s, yv))
                except Exception:
                    pass
        return prs

    tasks.append({"name": "ClinTox_CT_TOX", "is_cls": True, "pairs": _read_simple("MoleculeNet_ClinTox.csv", "SMILES", "CT_TOX")})
    tasks.append({"name": "TDC_LD50", "is_cls": False, "pairs": _read_simple("TDC_ld50_zhu.csv", "SMILES", "Y")})
    tasks.append({"name": "TDC_DILI", "is_cls": True, "pairs": _read_simple("TDC_dili.csv", "SMILES", "Y")})
    tasks.append({"name": "TDC_Ames", "is_cls": True, "pairs": _read_simple("TDC_ames.csv", "SMILES", "Y")})

    # 3. OpenADMET pKa (aggregate median primary pKa per SMILES)
    pka_map: dict[str, list[float]] = {}
    with (D_DIR / "openadmet_pka.csv").open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            s = (r.get("SMILES") or "").strip()
            vs = (r.get("pka_value") or "").strip()
            if s and vs:
                try:
                    v = float(vs)
                    if -2.0 <= v <= 16.0:
                        pka_map.setdefault(s, []).append(v)
                except Exception:
                    pass
    # Keep max pKa (strongest basic center / protonation driver at pH 7.4!)
    tasks.append({"name": "OpenADMET_pKa_Max", "is_cls": False, "pairs": [(s, float(max(vs))) for s, vs in pka_map.items()]})

    # 4. Industrial Exact-Assay ADME
    tasks.append({"name": "Biogen_HLM_CLint", "is_cls": False, "pairs": _read_simple("Biogen_ADME_HLM_CLint_v2.csv", "SMILES", "log HLM CLint")})
    tasks.append({"name": "Biogen_RLM_CLint", "is_cls": False, "pairs": _read_simple("Biogen_ADME_RLM_CLint_v2.csv", "SMILES", "log RLM CLint")})
    tasks.append({"name": "ASAP_HLM_CLint", "is_cls": False, "pairs": _read_simple("ASAP_OpenADMET_HLM.csv", "SMILES", "HLM", lambda v: math.log10(max(v, 0.1)))})
    tasks.append({"name": "TDC_HLM_Stab", "is_cls": True, "pairs": _read_simple("TDC_hlm.csv", "SMILES", "Y")})
    tasks.append({"name": "Biogen_MDCK_ER", "is_cls": False, "pairs": _read_simple("Biogen_ADME_MDR1-MDCK_ER_v2.csv", "SMILES", "log MDR1-MDCK ER")})
    tasks.append({"name": "ASAP_MDCK_Papp", "is_cls": False, "pairs": _read_simple("ASAP_OpenADMET_MDR1-MDCKII.csv", "SMILES", "MDR1-MDCKII", lambda v: math.log10(max(v, 1e-3)))})
    tasks.append({"name": "TDC_PAMPA_NCATS", "is_cls": True, "pairs": _read_simple("TDC_pampa_ncats.csv", "SMILES", "Y")})
    tasks.append({"name": "Biogen_hPPB", "is_cls": False, "pairs": _read_simple("Biogen_ADME_hPPB_v2.csv", "SMILES", "log hPPB")})
    tasks.append({"name": "TDC_PPBR_AZ", "is_cls": False, "pairs": _read_simple("TDC_ppbr_az.csv", "SMILES", "Y", lambda v: math.log10(max(100.0 - min(v, 99.95), 0.05) / 100.0))})

    # 5. Massive hERG Datasets (active-enriched stratified 45k sample of 306,893 hERG-Central!)
    tasks.append({"name": "TDC_hERG_Karim", "is_cls": True, "pairs": _read_simple("TDC_herg_karim.csv", "SMILES", "Y")})
    tasks.append({"name": "TDC_hERG_Classic", "is_cls": True, "pairs": _read_simple("TDC_herg.csv", "SMILES", "Y")})

    rng = np.random.default_rng(42)
    for fn, tname, is_c in [
        ("TDC_herg_central_at_10um.csv", "hERGCentral_10uM", False),
        ("TDC_herg_central_at_1um.csv", "hERGCentral_1uM", False),
        ("TDC_herg_central_inhib.csv", "hERGCentral_Cls", True),
    ]:
        all_p = _read_simple(fn, "SMILES", "Y", None if is_c else (lambda v: max(-25.0, min(115.0, v))))
        if is_c:
            act = [p for p in all_p if p[1] >= 0.5]
            ina = [p for p in all_p if p[1] < 0.5]
        else:
            act = [p for p in all_p if p[1] >= 22.0]
            ina = [p for p in all_p if p[1] < 22.0]
        n_keep_ina = min(len(ina), max(22000, 44000 - len(act)))
        sel_idx = rng.choice(len(ina), size=n_keep_ina, replace=False)
        sub_p = act + [ina[int(i)] for i in sel_idx]
        tasks.append({"name": tname, "is_cls": is_c, "pairs": sub_p})

    # Collect unique raw SMILES across all 26 tasks, canonicalize + check Phare Bio InChIKey overlap in parallel!
    uniq_raw = sorted({s for t in tasks for s, _ in t["pairs"]})
    print(f"   Canonicalizing & de-overlapping {len(uniq_raw)} unique external compounds across 6 cores...")
    chunks = [uniq_raw[i : i + 3000] for i in range(0, len(uniq_raw), 3000)]
    with ProcessPoolExecutor(max_workers=6) as ex:
        cik_parts = list(ex.map(_canon_and_ik_chunk, chunks))
    cik_flat = [item for sub in cik_parts for item in sub]

    raw_to_pool_idx: dict[str, int] = {}
    pool_smiles: list[str] = []
    can_to_idx: dict[str, int] = {}
    n_excluded_overlap = 0
    for r_smi, (c_smi, ik) in zip(uniq_raw, cik_flat):
        if not c_smi or not ik:
            continue
        if ik in phare_iks:
            n_excluded_overlap += 1
            continue
        if c_smi not in can_to_idx:
            can_to_idx[c_smi] = len(pool_smiles)
            pool_smiles.append(c_smi)
        raw_to_pool_idx[r_smi] = can_to_idx[c_smi]

    print(f"   Clean external pool: {len(pool_smiles)} unique molecules (excluded {n_excluded_overlap} Phare Bio connectivity overlaps!)")
    return tasks, pool_smiles, raw_to_pool_idx


def main() -> None:
    t0 = time.time()
    CK6_DIR.mkdir(parents=True, exist_ok=True)
    out_p = CK6_DIR / "v6_stage1_megapool_priors.npz"
    if out_p.is_file():
        print(f"[SKIP] {out_p.name} exists")
        return

    smi_doc = json.loads((CK4_DIR / "v4_smiles.json").read_text(encoding="utf-8"))
    phare_smiles: list[str] = smi_doc["all_smiles"]
    s1_v4 = np.load(CK4_DIR / "v4_stage1.npz")
    n_phare = len(phare_smiles)
    n_tr = len(s1_v4["folds"])

    phare_iks = set()
    for s in phare_smiles:
        m = Chem.MolFromSmiles(s)
        if m is not None:
            phare_iks.add(Chem.MolToInchiKey(m).split("-")[0])

    tasks, pool_smiles, raw_to_pool_idx = load_tasks_and_unique_pool(phare_iks)

    tf = time.time()
    print(f"   Featurizing {len(pool_smiles)} external + {n_phare} Phare Bio molecules...")
    X_pool = featurize_smiles_pool(pool_smiles)
    X_phare = featurize_smiles_pool(phare_smiles)
    print(f"   Featurized X_pool={X_pool.shape} & X_phare={X_phare.shape} in {time.time() - tf:.1f}s!")

    X_v6_priors = np.zeros((n_phare, len(tasks)), dtype=np.float32)
    prior_names = [t["name"] for t in tasks]

    for j, task in enumerate(tasks):
        ts = time.time()
        tname = task["name"]
        is_cls = task["is_cls"]

        # Deduplicate by pool index (average continuous labels or majority vote binary labels)
        by_idx: dict[int, list[float]] = {}
        for r_smi, yv in task["pairs"]:
            p_idx = raw_to_pool_idx.get(r_smi)
            if p_idx is not None:
                by_idx.setdefault(p_idx, []).append(yv)

        idxs = np.array(sorted(by_idx.keys()), dtype=np.int64)
        if is_cls:
            y_arr = np.array([1 if np.mean(by_idx[i]) >= 0.5 else 0 for i in idxs], dtype=np.int64)
            splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            splits = list(splitter.split(idxs, y_arr))
        else:
            y_arr = np.array([float(np.median(by_idx[i])) for i in idxs], dtype=np.float64)
            splitter = KFold(n_splits=5, shuffle=True, random_state=42)
            splits = list(splitter.split(idxs))

        oof = np.zeros(len(idxs), dtype=np.float64)
        pred_ph = np.zeros(n_phare, dtype=np.float64)
        n_est = 450 if len(idxs) > 25000 else 700

        for fold, (tr_r, va_r) in enumerate(splits):
            tr_p, va_p = idxs[tr_r], idxs[va_r]
            if is_cls:
                mdl = lgb.LGBMClassifier(
                    objective="binary", n_estimators=n_est, learning_rate=0.038, num_leaves=31,
                    min_child_samples=18, colsample_bytree=0.22, subsample=0.82, subsample_freq=1,
                    reg_alpha=1.0, reg_lambda=3.0, random_state=42 + fold, n_jobs=6, verbose=-1,
                )
                mdl.fit(X_pool[tr_p], y_arr[tr_r], eval_set=[(X_pool[va_p], y_arr[va_r])], callbacks=[lgb.early_stopping(45, verbose=False)])
                oof[va_r] = mdl.predict_proba(X_pool[va_p])[:, 1]
                pred_ph += mdl.predict_proba(X_phare)[:, 1] / 5.0
            else:
                mdl = lgb.LGBMRegressor(
                    objective="regression_l1", n_estimators=n_est, learning_rate=0.038, num_leaves=31,
                    min_child_samples=18, colsample_bytree=0.22, subsample=0.82, subsample_freq=1,
                    reg_alpha=1.0, reg_lambda=3.0, random_state=42 + fold, n_jobs=6, verbose=-1,
                )
                mdl.fit(X_pool[tr_p], y_arr[tr_r], eval_set=[(X_pool[va_p], y_arr[va_r])], callbacks=[lgb.early_stopping(45, verbose=False)])
                oof[va_r] = mdl.predict(X_pool[va_p])
                pred_ph += mdl.predict(X_phare) / 5.0

        X_v6_priors[:, j] = pred_ph.astype(np.float32)
        if is_cls:
            metric_str = f"AUC={roc_auc_score(y_arr, oof):.4f}"
        else:
            rae = float(np.sum(np.abs(y_arr - oof)) / max(1e-9, np.sum(np.abs(y_arr - np.mean(y_arr)))))
            rho = float(spearmanr(y_arr, oof).statistic)
            metric_str = f"RAE={rae:.4f}, ρ={rho:.4f}"
        print(f"   [{j + 1:2d}/26 {tname:20s}] n={len(idxs):5d} | {metric_str} ({time.time() - ts:.1f}s)")

    # Print zero-shot correlations on Phare Bio targets (especially RPTEC_Cytotoxicity & hERG_Inhibition!)
    print("\n   [Zero-Shot Signal Verification on Phare Bio Train]:")
    for k, ep in enumerate(["HLM_CLint", "MDCK-MDR1_Papp", "PPB_fu", "RPTEC_Cytotoxicity"]):
        mk = s1_v4["y_mod"][:, k] == 0
        cs = [(prior_names[j], float(spearmanr(s1_v4["y_val"][mk, k], X_v6_priors[:n_tr][mk, j]).statistic)) for j in range(len(tasks))]
        top4 = sorted(cs, key=lambda x: abs(x[1]), reverse=True)[:4]
        print(f"      -> {ep:18s}: " + ", ".join(f"{nm} ρ={r:+.3f}" for nm, r in top4))
    mi = ~np.isnan(s1_v4["y_herg_inh"])
    cs_h = [(prior_names[j], float(spearmanr(s1_v4["y_herg_inh"][mi], X_v6_priors[:n_tr][mi, j]).statistic)) for j in range(len(tasks))]
    top4_h = sorted(cs_h, key=lambda x: abs(x[1]), reverse=True)[:4]
    print(f"      -> {'hERG_Inhibition':18s}: " + ", ".join(f"{nm} ρ={r:+.3f}" for nm, r in top4_h))

    np.savez_compressed(out_p, X_v6_priors=X_v6_priors, prior_names=np.array(prior_names))
    print(f"\n✅✅ v6.0 Stage 1 SAVED -> {out_p} in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
