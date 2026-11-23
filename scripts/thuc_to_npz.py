"""Chuyển OOF/test của script LLM của Thức (outputs/oof_<tag>_f<k>.npy, test_<tag>_f<k>.npy) sang npz {va, oof, test}.

OOF của Thức đặt theo thứ tự train.csv lọc theo fold **của Thức** (llm_thuc/folds_thuc.csv, khác data/folds.csv).
Dùng: python scripts/thuc_to_npz.py <thư mục outputs> <tag> <k> [<k> ...] --out dl_tmp/thuc/<tên>_f{k}.npz
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.constants import ROOT  # noqa: E402
from src.data import load_train  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("outputs")
ap.add_argument("tag")
ap.add_argument("folds", nargs="+", type=int)
ap.add_argument("--out", required=True, help="mẫu đường dẫn, có {k}")
a = ap.parse_args()
tf = pd.read_csv(ROOT / "llm_thuc" / "folds_thuc.csv")
f = load_train()["id"].map(dict(zip(tf.id, tf.fold))).to_numpy()
for k in a.folds:
    va = np.where(f == k)[0]
    oof = np.load(Path(a.outputs) / f"oof_{a.tag}_f{k}.npy")
    te = np.load(Path(a.outputs) / f"test_{a.tag}_f{k}.npy")
    assert len(oof) == len(va), (k, len(oof), len(va))
    np.savez(a.out.format(k=k), va=va, oof=oof.astype(np.float32), test=te.astype(np.float32))
    print(f"fold {k}: {len(va)} dòng → {a.out.format(k=k)}")
