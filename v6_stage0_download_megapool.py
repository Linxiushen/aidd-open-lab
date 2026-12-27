#!/usr/bin/env python3
"""
OpenADMET x Phare Bio v6.0 World-Top-5 Sprint — Stage 0: Download Public ADMET, Cytotoxicity, pKa, hERG & 6 New OpenADMET MPNNs
Author: Xulin Chen (Leon S Kennedy / @Linxiushen)

100% Open Public Datasets & Apache-2.0 Open Weights (Proprietary Data = False).
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "data" / "v6_megapool"


def download_openadmet_models(out_dir: Path) -> None:
    m_dir = out_dir / "models"
    m_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        ("cyp7_v2", "openadmet/cyp1a2-cyp2d6-cyp3a4-cyp2c9-cyp2b6-cyp2c8-cyp2c19-chemeleon-v2", "anvil_training/model.pth", "anvil_training/model.json"),
        ("pxr_v1", "openadmet/pxr-chemeleon-v1", "anvil_training/model.pth", "anvil_training/model.json"),
        ("ahr_v1", "openadmet/ahr-chemeleon-v1", "anvil_training/model.pth", "anvil_training/model.json"),
        ("ht2b_v1", "openadmet/5ht2-chemeleon-baseline", "anvil_training/model.pth", "anvil_training/model.json"),
        ("logd_mini", "openadmet/logd-chemprop_foundation_minimol-v1", "model.pth", "model.json"),
        ("mpbp_mini", "openadmet/mpbp-chemprop_foundation_minimol-v1", "model.pth", "model.json"),
    ]
    for tag, repo, pth_rel, js_rel in specs:
        dst_pth = m_dir / f"{tag}.pth"
        dst_js = m_dir / f"{tag}.json"
        if not dst_pth.is_file():
            p = hf_hub_download(repo_id=repo, filename=pth_rel, repo_type="model")
            shutil.copy2(p, dst_pth)
        if not dst_js.is_file():
            j = hf_hub_download(repo_id=repo, filename=js_rel, repo_type="model")
            shutil.copy2(j, dst_js)
        meta = json.loads(dst_js.read_text(encoding="utf-8"))
        print(f"  [Model {tag:10s}] downloaded ({dst_pth.stat().st_size / 1e6:.1f} MB) | meta keys={list(meta.keys())[:6]}")


def download_public_datasets(out_dir: Path) -> None:
    d_dir = out_dir / "datasets"
    d_dir.mkdir(parents=True, exist_ok=True)
    api = HfApi()

    # 1. Direct OpenADMET public CSV/TSVs
    for tag, repo, fn in [
        ("openadmet_pka.csv", "openadmet/pka-modeling-data", "pka_measurements.csv"),
        ("octant_cyp_reactivity.tsv", "openadmet/Octant_CYP_inhibition_reactivity_blog_release", "reactivity.tsv"),
        ("octant_cyp_inhibition.tsv", "openadmet/Octant_CYP_inhibition_reactivity_blog_release", "inhibition.tsv"),
    ]:
        dst = d_dir / tag
        if not dst.is_file():
            p = hf_hub_download(repo_id=repo, filename=fn, repo_type="dataset")
            shutil.copy2(p, dst)
        print(f"  [Dataset {tag:28s}] {dst.stat().st_size / 1e3:.1f} KB")

    # 2. scikit-fingerprints public benchmark datasets (Parquet / CSV)
    skfp_repos = [
        "scikit-fingerprints/MoleculeNet_Tox21",
        "scikit-fingerprints/MoleculeNet_ClinTox",
        "scikit-fingerprints/TDC_ld50_zhu",
        "scikit-fingerprints/TDC_dili",
        "scikit-fingerprints/TDC_ames",
        "scikit-fingerprints/Biogen_ADME_HLM_CLint_v2",
        "scikit-fingerprints/Biogen_ADME_MDR1-MDCK_ER_v2",
        "scikit-fingerprints/Biogen_ADME_hPPB_v2",
        "scikit-fingerprints/Biogen_ADME_rPPB_v2",
        "scikit-fingerprints/Biogen_ADME_RLM_CLint_v2",
        "scikit-fingerprints/TDC_hlm",
        "scikit-fingerprints/TDC_ppbr_az",
        "scikit-fingerprints/TDC_pampa_ncats",
        "scikit-fingerprints/ASAP_OpenADMET_HLM",
        "scikit-fingerprints/ASAP_OpenADMET_MDR1-MDCKII",
        "scikit-fingerprints/TDC_herg_karim",
        "scikit-fingerprints/TDC_herg",
        "scikit-fingerprints/TDC_herg_central_inhib",
    ]
    for repo in skfp_repos:
        short = repo.split("/")[-1]
        files = [f for f in api.list_repo_files(repo, repo_type="dataset") if f.endswith((".parquet", ".csv"))]
        for idx, fn in enumerate(files):
            ext = ".parquet" if fn.endswith(".parquet") else ".csv"
            dst = d_dir / (f"{short}{ext}" if len(files) == 1 else f"{short}_{idx}{ext}")
            if not dst.is_file():
                p = hf_hub_download(repo_id=repo, filename=fn, repo_type="dataset")
                shutil.copy2(p, dst)
            print(f"  [SKFP {dst.name:36s}] {dst.stat().st_size / 1e3:.1f} KB (from {fn})")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("1. Downloading 6 NEW OpenADMET Pretrained Supervised MPNNs...")
    download_openadmet_models(OUT_DIR)
    print("\n2. Downloading 21 Public Cytotoxicity / pKa / Biogen-ADME / hERG Benchmark Datasets...")
    download_public_datasets(OUT_DIR)
    print("\n✅ Stage 0 Megapool Download Complete!")


if __name__ == "__main__":
    main()
