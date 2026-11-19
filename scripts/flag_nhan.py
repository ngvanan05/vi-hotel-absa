"""R1 (docs/PLAN_R1_R5.md): lọc các ô nhãn train đáng ngờ để user gán lại tay.

Tiêu chí: xác suất OOF trung bình của các model trong ens_10 rất chắc chắn mà ngược nhãn
(p > nguong mà y = 0, hoặc p < 1 - nguong mà y = 1), trên 14 nhãn chính. Chỉ xuất id + con số,
KHÔNG đọc hay in text review (luật CLAUDE.md); người đọc text và quyết là user.

Dùng: python scripts/flag_nhan.py [--nguong 0.9] [--runs r1,r2,...]
Ra:   data/nhan_nghi_ngo.csv (id, cot, y_goc, p_tb, so_model_sai, nhac_goc, huong, y_moi, ghi_chu)
      → user điền y_moi (0/1, bỏ trống = giữ nguyên) theo docs/quy_uoc_nhan.md, lưu thành data/nhan_sua.csv
      (giữ nguyên cột; chỉ cần các dòng có sửa). Chỗ lưỡng lự thật theo quy ước thì GIỮ NGUYÊN.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.constants import ASPECTS, COLS, DATA_DIR, MAIN_LABELS, RUNS_DIR, check_runs_dir  # noqa: E402
from src.data import labels, load_train  # noqa: E402

ENS10 = ["phobert_la_e10_aug", "xlmr_large_mean_e10", "xlmr_large_la_e10",
         "xlmr_large_la_e15_aug_synthABD_w", "xlmr_large_la_e15_s7", "xlmr_large_aq2_e5_aug_w"]

ap = argparse.ArgumentParser()
ap.add_argument("--nguong", type=float, default=0.9)
ap.add_argument("--runs", default=",".join(ENS10))
args = ap.parse_args()

check_runs_dir(write=False)
df = load_train()
y = labels(df)
runs = args.runs.split(",")
oofs = np.stack([np.load(RUNS_DIR / r / "oof.npy") for r in runs])  # (m, n, 21)
p = oofs.mean(0)

rows = []
for c in MAIN_LABELS:
    j = COLS.index(c)
    nhac_j = COLS.index(f"{c.rsplit('_', 1)[0]}_nhac")
    fp = (y[:, j] == 0) & (p[:, j] > args.nguong)      # model rất chắc là 1, nhãn đang 0 → nghi sót nhãn (FN của người gán)
    fn = (y[:, j] == 1) & (p[:, j] < 1 - args.nguong)  # model rất chắc là 0, nhãn đang 1 → nghi gán nhầm
    for mask, huong in ((fp, "nghi_sot_nhan_1"), (fn, "nghi_gan_nham_1")):
        for i in np.where(mask)[0]:
            rows.append({
                "id": df["id"].iloc[i], "cot": c, "y_goc": int(y[i, j]), "p_tb": round(float(p[i, j]), 3),
                "so_model_sai": int(((oofs[:, i, j] > 0.5) != y[i, j]).sum()), "nhac_goc": int(y[i, nhac_j]),
                "huong": huong, "y_moi": "", "ghi_chu": "",
            })

out = pd.DataFrame(rows).sort_values(["so_model_sai", "p_tb"], key=lambda s: (s - 0.5).abs() if s.name == "p_tb" else s,
                                     ascending=False).reset_index(drop=True)
out.to_csv(DATA_DIR / "nhan_nghi_ngo.csv", index=False)

print(f"Đã ghi {DATA_DIR / 'nhan_nghi_ngo.csv'}: {len(out)} ô nghi ngờ (ngưỡng {args.nguong}), "
      f"{out['id'].nunique()} review, {int((out['so_model_sai'] == len(runs)).sum())} ô cả {len(runs)} model cùng ngược nhãn")
print("\nTheo nhãn:")
print(out.groupby(["cot", "huong"]).size().unstack(fill_value=0).to_string())
print("\nViệc của user: đọc review theo id, điền y_moi (0/1) theo docs/quy_uoc_nhan.md, lưu data/nhan_sua.csv.")
