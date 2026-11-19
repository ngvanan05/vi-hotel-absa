"""S2a: xuất lô review train cho agent đánh dấu đoạn bằng chứng, rồi gom và kiểm kết quả.

  python scripts/build_evidence.py export            # data/bang_chung/pilot.jsonl (200) + batch_<k>.jsonl (phần còn lại)
  python scripts/build_evidence.py build [--only pilot]  # out_*.jsonl → data/du_lieu_them_bang_chung.csv + thống kê

Đầu vào cho agent: id, text, nhan (các nhãn khen/chê = 1 của người gán). Bỏ 11 id có thông tin nhận dạng và review không
có nhãn khen/chê nào. Kiểm tra: đúng id, chỉ khóa có trong nhan, `trich` phải là chuỗi con nguyên văn của text (không thì
bỏ cụm). Nhãn không bị đổi. Không in text ra màn hình.
"""
import argparse
import glob
import json
import unicodedata
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.constants import DATA_DIR, MAIN_LABELS, SEED  # noqa: E402
from src.data import load_train  # noqa: E402

OUT = DATA_DIR / "bang_chung"
PII = {"train_2572", "train_4125", "train_4666", "train_1128", "train_2191", "train_1701", "train_1727", "train_1842",
       "train_1933", "train_1952", "train_0459"}
ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["export", "build"])
ap.add_argument("--n-batches", type=int, default=12)
ap.add_argument("--pilot", type=int, default=200)
ap.add_argument("--only", help="chỉ gom file out_<only>*.jsonl (vd pilot)")
args = ap.parse_args()

df = load_train()
df = df[~df["id"].isin(PII)].reset_index(drop=True)
nhan = [[c for c in MAIN_LABELS if r[c] == 1] for _, r in df.iterrows()]
df["nhan"] = nhan
df = df[df["nhan"].str.len() > 0].reset_index(drop=True)

if args.mode == "export":
    OUT.mkdir(parents=True, exist_ok=True)
    order = np.random.default_rng(SEED).permutation(len(df))
    parts = {"pilot": order[: args.pilot]}
    for k, chunk in enumerate(np.array_split(order[args.pilot:], args.n_batches)):
        parts[f"batch_{k}"] = chunk
    for name, idx in parts.items():
        with open(OUT / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for i in sorted(idx):
                r = df.iloc[i]
                f.write(json.dumps({"id": r["id"], "text": r["text"], "nhan": r["nhan"]}, ensure_ascii=False) + "\n")
        print(f"{name}: {len(idx)} review, {sum(len(df.iloc[i]['nhan']) for i in idx)} ô dương")
    print(f"Tổng {len(df)} review có nhãn khen/chê (đã bỏ {len(PII)} id nhận dạng)")
    sys.exit()

text = dict(zip(df["id"], df["text"]))


def nfc_locate(t, s):
    """Tìm đoạn t[i:j] có NFC == NFC(s); trả (đoạn gốc, i) hoặc (s, -1)."""
    target = unicodedata.normalize("NFC", s)
    tn = unicodedata.normalize("NFC", t)
    if target not in tn:
        return s, -1
    for i in range(len(t)):
        if unicodedata.normalize("NFC", t[i:i + 1]) and not unicodedata.combining(t[i]):
            for j in range(i + 1, min(len(t), i + 3 * len(s) + 2) + 1):
                if unicodedata.normalize("NFC", t[i:j]) == target and (j == len(t) or not unicodedata.combining(t[j])):
                    return t[i:j], i
    return s, -1


want = dict(zip(df["id"], df["nhan"]))
pattern = f"out_{args.only}.jsonl" if args.only else "out_*.jsonl"  # --only: đúng 1 file (batch_1 không gom batch_10)
rows, seen, bad_json, bad_key, not_sub, dup, n_nfc = [], set(), 0, 0, 0, 0, 0
for path in sorted(glob.glob(str(OUT / pattern))):
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        try:
            o = json.loads(line)
            rid, ev = o["id"], o["bang_chung"]
        except (json.JSONDecodeError, KeyError, TypeError):
            bad_json += 1
            continue
        if rid not in want or rid in seen:
            dup += rid in seen
            bad_key += rid not in want
            continue
        seen.add(rid)
        for lab, spans in ev.items():
            if lab not in want[rid] or not isinstance(spans, list):
                bad_key += 1
                continue
            for s in spans[:4]:
                if not isinstance(s, str) or not s.strip():
                    continue
                s = s.strip()
                start = text[rid].find(s)
                if start < 0:  # text gốc trộn Unicode NFD: khớp sau NFC rồi lấy lại đúng đoạn của text gốc
                    s, start = nfc_locate(text[rid], s)
                    n_nfc += start >= 0
                if start < 0:
                    not_sub += 1
                    continue
                kc, loai = lab.rsplit("_", 1)
                rows.append({"id": rid, "khia_canh": kc, "loai": loai, "trich": s, "bat_dau": start})

ev = pd.DataFrame(rows, columns=["id", "khia_canh", "loai", "trich", "bat_dau"]).drop_duplicates()
print(f"Review có kết quả: {len(seen)} | dòng JSON lỗi {bad_json} | id/khóa sai {bad_key} | id lặp {dup} | "
      f"cụm không phải chuỗi con (bỏ) {not_sub} | khớp lại qua NFC {n_nfc} | cụm giữ {len(ev)}")
cells = [(rid, lab) for rid in seen for lab in want[rid]]
have = set(zip(ev["id"], ev["khia_canh"] + "_" + ev["loai"]))
cov = pd.Series([(rid, lab) in have for rid, lab in cells], index=[lab for _, lab in cells])
print(f"Ô dương có ≥ 1 cụm: {cov.mean():.1%} ({int(cov.sum())}/{len(cov)})")
print(cov.groupby(level=0).mean().reindex(MAIN_LABELS).map("{:.0%}".format).to_string())
lens = ev["trich"].str.split().str.len()
print(f"Số từ mỗi cụm: trung vị {lens.median():.0f}, p90 {lens.quantile(0.9):.0f}")
name = "du_lieu_them_bang_chung.csv" if not args.only else f"du_lieu_them_bang_chung_{args.only}.csv"
ev.to_csv(DATA_DIR / name, index=False)
print(f"Đã ghi data/{name}")
