"""
Phare Bio v3.0 阶段 B：纯 PyTorch MPS 分子语言基础大模型 Embedding 提取（隔离 LightGBM 避免 OpenMP 冲突）
提取：
1. DeepChem/ChemBERTa-77M-MTR (384 维，针对 77M 分子多任务理化性质预训练)
2. seyonec/ChemBERTa-zinc-base-v1 (768 维，RoBERTa 化学语言模型，如可用)
同时保存完整 Embedding 及 SVD 压缩流形供 TabICLv2 / CatBoost / ResMLP 使用。
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

BASE_DIR = Path(__file__).resolve().parent
PHARE_DIR = BASE_DIR / "data" / "pharebio"


def encode_model(model_id: str, smiles_list: list[str], device: torch.device, batch_size: int = 128) -> np.ndarray:
    print(f"   加载 {model_id} -> {device} ...")
    tok = AutoTokenizer.from_pretrained(model_id)
    try:
        mdl = AutoModel.from_pretrained(model_id, use_safetensors=True)
    except Exception:
        mdl = AutoModel.from_pretrained(model_id)
    mdl.to(device)
    mdl.eval()

    embs = []
    with torch.no_grad():
        for start in range(0, len(smiles_list), batch_size):
            batch = smiles_list[start : start + batch_size]
            enc = tok(batch, padding=True, truncation=True, max_length=256, return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            out = mdl(**enc)
            mask = enc["attention_mask"].unsqueeze(-1).float()
            mean_pool = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
            cls_pool = out.last_hidden_state[:, 0, :]
            vec = (0.65 * mean_pool + 0.35 * cls_pool).cpu().numpy().astype(np.float32)
            embs.append(vec)
    arr = np.vstack(embs)
    del mdl
    if device.type == "mps":
        torch.mps.empty_cache()
    print(f"   {model_id} 完成! shape={arr.shape}")
    return arr


def main() -> None:
    t0 = time.time()
    meta = json.loads((PHARE_DIR / "v3_smiles.json").read_text(encoding="utf-8"))
    smiles_list = meta["can_smiles"]
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    cb_mtr = encode_model("DeepChem/ChemBERTa-77M-MTR", smiles_list, device, batch_size=128)
    cb_mlm = encode_model("DeepChem/ChemBERTa-77M-MLM", smiles_list, device, batch_size=128)

    out_path = PHARE_DIR / "v3_stage_b_lm.npz"
    np.savez_compressed(out_path, cb_mtr=cb_mtr, cb_mlm=cb_mlm)
    print(f"✅ 阶段 B 完成! 保存至 {out_path} ({out_path.stat().st_size / 1024 / 1024:.1f} MB, 耗时 {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
