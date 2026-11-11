"""Gom review tổng hợp (sinh từ mô tả nhãn, prompt: docs/prompt_tong_hop.md) thành data/du_lieu_them_tonghop.csv.

Lọc 3 lớp, không in text:
1. Hình thức: JSON hợp lệ, text không trống, tên nhãn hợp lệ, chỉ dùng ký hiệu ẩn danh [TEN]/[SO]/[EMAIL]/[URL].
2. Trùng lặp: bỏ câu trùng nhau (sau chuẩn hóa) và câu quá giống một review train (cosine TF-IDF ký tự ≥ 0,8),
   để dữ liệu tổng hợp không vô tình chép lại review thật.
3. Ý nghĩa: hai model của nhóm dự đoán; loại câu có nhãn khen/chê bị model phản đối rất mạnh
   (nhãn 1 mà xác suất < 0,05, hoặc nhãn 0 mà xác suất > 0,95).

source_id = "tong_hop" → fold -1: luôn ở phần train của mọi fold (src/train.py: load_extra).
Dùng: python scripts/build_synth.py
"""
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.constants import ASPECTS, COLS, DATA_DIR, MAIN_LABELS  # noqa: E402
from src.data import load_train  # noqa: E402
from src.preprocess import normalize  # noqa: E402

SYN = DATA_DIR / "synth"
CHECK_MODELS = ["phobert_la_e10", "xlmr_large_la_e15"]
TOOL = "Claude Sonnet (sinh từ mô tả nhãn và quy ước, prompt: docs/prompt_tong_hop.md)"
BRACKET = re.compile(r"\[[^\]]*\]")
OK_TAGS = {"[TEN]", "[SO]", "[EMAIL]", "[URL]"}

rows = []
for f in sorted(glob.glob(str(SYN / "out_*.jsonl"))):
    n = 0
    for line in open(f, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        n += 1
        try:
            d = json.loads(line)
            rows.append({"nhom": Path(f).stem, "text": str(d["text"]).strip(), "nhan": list(d["nhan"]), "loi": ""})
        except (json.JSONDecodeError, KeyError, TypeError):
            rows.append({"nhom": Path(f).stem, "text": "", "nhan": [], "loi": "json hỏng"})
    print(f"{Path(f).name}: {n} dòng")
out = pd.DataFrame(rows)

for i, r in out.iterrows():
    if r["loi"]:
        continue
    if not r["text"]:
        out.at[i, "loi"] = "trống"
    elif any(c not in COLS for c in r["nhan"]):
        out.at[i, "loi"] = "nhãn lạ"
    elif any(t.upper() not in OK_TAGS for t in BRACKET.findall(r["text"])):
        out.at[i, "loi"] = "ký hiệu lạ"

# Lớp 2: trùng lặp
norm = out["text"].map(lambda t: normalize(t) if t else "")
out.loc[(out["loi"] == "") & norm.duplicated(keep="first"), "loi"] = "trùng câu tổng hợp"
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402

train = load_train()
vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True).fit(train["text"].map(normalize))
cand = out.index[out["loi"] == ""]
sim = (vec.transform(norm[cand]) @ vec.transform(train["text"].map(normalize)).T).max(axis=1).toarray().ravel()
out.loc[cand[sim >= 0.8], "loi"] = "quá giống review train"
print(f"Độ giống lớn nhất với train: trung vị {np.median(sim):.2f}, p95 {np.percentile(sim, 95):.2f}")
print("Lớp 1–2:", out.loc[out["loi"] != "", "loi"].value_counts().to_dict() or "không lỗi")

# Nhãn 21 cột (nhac = max(nhac, khen, che))
ok = out[out["loi"] == ""].reset_index(drop=True)
y = np.zeros((len(ok), len(COLS)), dtype=int)
for i, labs in enumerate(ok["nhan"]):
    for c in labs:
        y[i, COLS.index(c)] = 1
for a in ASPECTS:
    j = [COLS.index(f"{a}_{s}") for s in ("nhac", "khen", "che")]
    y[:, j[0]] = y[:, j].max(1)

# Lớp 3: model của nhóm phản đối rất mạnh
from src.predict import predict_run  # noqa: E402

p = np.mean([predict_run(m, "cuda", ok["text"].tolist()) for m in CHECK_MODELS], axis=0)
main = [COLS.index(c) for c in MAIN_LABELS]
bad = ((y[:, main] == 1) & (p[:, main] < 0.05)) | ((y[:, main] == 0) & (p[:, main] > 0.95))
keep = ~bad.any(1)
print(f"Lớp 3: loại {int((~keep).sum())}/{len(ok)} câu bị model phản đối mạnh")
for c, n in sorted(zip(MAIN_LABELS, bad.sum(0)), key=lambda x: -x[1])[:6]:
    print(f"  {c}: {int(n)}")
agree = ((p[:, main] > 0.5) == y[:, main]).mean(0)
print("Tỷ lệ model đồng ý với nhãn tổng hợp (trước lọc):", {c: round(float(a), 2) for c, a in zip(MAIN_LABELS, agree)})

ok, y = ok[keep].reset_index(drop=True), y[keep]
res = pd.DataFrame({"id": [f"synth_{i:04d}" for i in range(len(ok))], "source_id": "tong_hop", "text": ok["text"]})
res = pd.concat([res, pd.DataFrame(y, columns=COLS)], axis=1)
res["nhom"], res["cong_cu"] = ok["nhom"], TOOL
res.to_csv(DATA_DIR / "du_lieu_them_tonghop.csv", index=False, encoding="utf-8")
print(f"\nĐã ghi data/du_lieu_them_tonghop.csv: {len(res)} dòng")
print("Số mẫu dương:", {c: int(res[c].sum()) for c in MAIN_LABELS})
