"""Gom câu viết lại của các agent thành data/du_lieu_them.csv, kèm 2 lớp kiểm tra.

1. Hình thức: đúng source_id, không trống, không trùng câu gốc, giữ đủ [TEN]/[SO]/[EMAIL]/[URL],
   độ dài 0,5–2 lần câu gốc, giữ dấu/không dấu như câu gốc.
2. Ý nghĩa: hai model của nhóm dự đoán câu gốc và câu viết lại; loại câu viết lại nếu có nhãn khen/chê
   nào bị đảo chiều rõ (một bên > 0,7, bên kia < 0,3).

Nhãn của câu viết lại chép từ câu gốc. Không in text. Dùng: python scripts/build_extra.py
"""
import argparse
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.constants import COLS, DATA_DIR, MAIN_LABELS  # noqa: E402
from src.data import load_train  # noqa: E402

AUG = DATA_DIR / "aug"
ap = argparse.ArgumentParser()
ap.add_argument("--prefix", default="out", help="tiền tố file kết quả của agent: out (lần 1), out2 (lần 2)")
ap.add_argument("--name", default="du_lieu_them.csv")
ap.add_argument("--id-prefix", default="aug_")
ap.add_argument("--tool", default="Claude Sonnet (viết lại review train, prompt: data/aug/prompt.md)")
args = ap.parse_args()
CHECK_MODELS = ["phobert_la_e10", "xlmr_large_la_e15"]
PLACE = re.compile(r"\[(?:TEN|SO|EMAIL|URL)\]", re.I)
VI_MARK = re.compile(r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]", re.I)

df = load_train().set_index("id")
PII = {"train_2572", "train_4125", "train_4666", "train_1128", "train_2191", "train_1701", "train_1727", "train_1842", "train_1933", "train_1952", "train_0459"}  # dòng còn sót thông tin nhận dạng: không dùng
rows = []
for b in range(8):
    merged = AUG / f"{args.prefix}_{b}.jsonl"  # có file gộp thì chỉ đọc file gộp (một số agent để lại cả file phần)
    files = [str(merged)] if merged.exists() else sorted(glob.glob(str(AUG / f"{args.prefix}_{b}_part*.jsonl")))
    n_in = sum(1 for _ in open(AUG / f"batch_{b}.jsonl", encoding="utf-8"))
    got = []
    for f in files:
        for line in open(f, encoding="utf-8"):
            line = line.strip()
            if line:
                try:
                    got.append(json.loads(line))
                except json.JSONDecodeError:
                    got.append({"source_id": None, "text": None, "loi": "json"})
    print(f"batch_{b}: đầu vào {n_in}, đầu ra {len(got)} ({len(files)} file)")
    rows += got

out = pd.DataFrame(rows)
reasons = pd.Series("", index=out.index)
bad_json = out["text"].isna() | out["source_id"].isna()
reasons[bad_json] = "json hỏng"
ok = ~bad_json & out["source_id"].isin(df.index) & ~out["source_id"].isin(PII)
reasons[~bad_json & ~ok] = "source_id lạ"
dup_src = out["source_id"].duplicated(keep="first") & ok
reasons[dup_src] = "trùng source_id"
ok &= ~dup_src
for i in out.index[ok]:
    src, txt = df.loc[out.at[i, "source_id"], "text"], str(out.at[i, "text"]).strip()
    r = ""
    if not txt:
        r = "trống"
    elif txt == src.strip():
        r = "trùng câu gốc"
    elif sorted(m.upper() for m in PLACE.findall(txt)) != sorted(m.upper() for m in PLACE.findall(src)):
        r = "sai ký hiệu ẩn danh"
    elif not 0.5 <= len(txt.split()) / max(len(src.split()), 1) <= 2.0:
        r = "độ dài lệch"
    elif bool(VI_MARK.search(src)) != bool(VI_MARK.search(txt)):
        r = "đổi có dấu/không dấu"
    reasons[i] = r
form_ok = ok & (reasons == "")
print("\nLớp 1 (hình thức):", reasons[reasons != ""].value_counts().to_dict() or "không lỗi", f"→ đạt {int(form_ok.sum())}")

# Lớp 2: kiểm tra ý bằng model của nhóm
from src.predict import predict_run  # noqa: E402

cand = out[form_ok].reset_index(drop=True)
src_texts = df.loc[cand["source_id"], "text"].tolist()
p_src = np.mean([predict_run(m, "cuda", src_texts) for m in CHECK_MODELS], axis=0)
p_new = np.mean([predict_run(m, "cuda", cand["text"].tolist()) for m in CHECK_MODELS], axis=0)
main = [COLS.index(c) for c in MAIN_LABELS]
flip = ((p_src[:, main] > 0.7) & (p_new[:, main] < 0.3)) | ((p_src[:, main] < 0.3) & (p_new[:, main] > 0.7))
keep = ~flip.any(1)
print(f"Lớp 2 (ý nghĩa): {int((~keep).sum())} câu bị đảo chiều ít nhất 1 nhãn → loại; giữ {int(keep.sum())}")
for c, n in sorted(zip(MAIN_LABELS, flip.sum(0)), key=lambda x: -x[1])[:5]:
    print(f"  {c}: {int(n)} câu đảo chiều")

final = cand[keep].reset_index(drop=True)
lab = df.loc[final["source_id"], COLS].reset_index(drop=True)
res = pd.DataFrame({"id": args.id_prefix + final["source_id"], "source_id": final["source_id"], "text": final["text"]})
res = pd.concat([res, lab], axis=1)
res["cong_cu"] = args.tool
res.to_csv(DATA_DIR / args.name, index=False, encoding="utf-8")
print(f"\nĐã ghi data/{args.name}: {len(res)} dòng")
