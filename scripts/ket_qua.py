"""Sinh các bảng tự động cho docs/KET_QUA.md (giữa các cặp <!-- AUTO:tên --> ... <!-- /AUTO:tên -->).

Dùng: python scripts/ket_qua.py
- Bảng public: từ submissions/public_summary.csv + public_scores.csv (chép tay từ trang chấm).
- Suy ra số mẫu dương của từng nhãn trên 220 mẫu public từ P/R đã công bố (không đọc test).
- Bảng run: tính lại từ oof.npy của mọi run (ngưỡng 0,5 và nested), cấu hình từ config.json,
  thời gian/VRAM từ fold*.json, GPU từ env.json. Chỉ dùng nhãn train + xác suất OOF.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.constants import ASPECTS, COLS, MAIN_LABELS, ROOT, RUNS_DIR, SUBMISSIONS_DIR  # noqa: E402
from src.data import labels, load_folds, load_train  # noqa: E402
from src.threshold import nested_binary  # noqa: E402

DOC = ROOT / "docs" / "KET_QUA.md"
NAME = {"nhan_vien": "Nhân viên", "sach_se": "Sạch sẽ", "vi_tri": "Vị trí", "phong": "Phòng",
        "gia_tri": "Giá trị", "an_uong": "Ăn uống", "tien_nghi": "Tiện nghi"}


def f(x, d=4):
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}".replace(".", ",")


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


# ---------- public ----------
summ = pd.read_csv(SUBMISSIONS_DIR / "public_summary.csv")
asp = pd.read_csv(SUBMISSIONS_DIR / "public_scores.csv")

t_sub = table(["Lần", "Bản", "Thời gian", "Public", "CV nested", "Public − CV", "F1 khen", "F1 chê", "P", "R", "Acc", "Kappa"],
              [[r.lan, f"`{r.thu_muc}`", r.thoi_gian, f"**{f(r.absa_f1_public)}**", f(r.cv_nested), f"{r.absa_f1_public - r.cv_nested:+.4f}".replace(".", ","),
                f(r.f1_khen, 3), f(r.f1_che, 3), f(r.precision, 3), f(r.recall, 3), f(r.accuracy, 3), f(r.kappa, 3)] for r in summ.itertuples()])

rows = []
for a in ASPECTS:
    g = asp[asp.khia_canh == a].sort_values("lan")
    rows.append([NAME[a], *[f(x, 3) for x in g.f1_khen], *[f(x, 3) for x in g.f1_che]])
lans = sorted(asp.lan.unique())
t_asp = table(["Khía cạnh", *[f"khen #{l}" for l in lans], *[f"chê #{l}" for l in lans]], rows)


def infer_n(rs, ps, fs):
    """Số mẫu dương nhỏ nhất (≤ 220) khớp mọi bộ (P, R, F1) đã làm tròn 3 chữ số."""
    for n in range(1, 221):
        ok = True
        for r, p, f1 in zip(rs, ps, fs):
            hit = False
            for tp in range(0, n + 1):
                if abs(tp / n - r) > 0.0005:
                    continue
                for pred in range(tp, 221):
                    if pred and abs(tp / pred - p) <= 0.0005 and abs(2 * tp / (n + pred) - f1) <= 0.0005:
                        hit = True
                        break
                if hit:
                    break
            ok &= hit
        if ok:
            return n
    return None


train = load_train()
rows = []
for a in ASPECTS:
    g = asp[asp.khia_canh == a].sort_values("lan")
    for pol in ("khen", "che"):
        n = infer_n(g[f"r_{pol}"], g[f"p_{pol}"], g[f"f1_{pol}"])
        exp = train[f"{a}_{pol}"].mean() * 220
        tp = [round(r * n) for r in g[f"r_{pol}"]] if n else []
        rows.append([f"{a}_{pol}", n or "?", f(exp, 1), f(n / exp, 2) if n else "", " / ".join(f"{n - t}" for t in tp) if n else "",
                     "±" + f(1 / (2 * n) / 14) if n else ""])
t_n = table(["Nhãn", "Dương trên public (suy ra)", "Kỳ vọng theo tỷ lệ train", "Tỷ lệ public/train", "Số bị sót (FN) lần 1/2/3/4",
             "1 ô sai ≈ đổi điểm public"], rows)

# ---------- runs ----------
df = train
y, fold = labels(df), load_folds(df)
main = [COLS.index(c) for c in MAIN_LABELS]
khen = [COLS.index(c) for c in MAIN_LABELS if c.endswith("khen")]
che = [COLS.index(c) for c in MAIN_LABELS if c.endswith("che")]


def macro(b, idx):
    return float(np.mean([f1_score(y[:, j], b[:, j], zero_division=0) for j in idx]))


exp = pd.read_csv(ROOT / "experiments.csv")
NOTES = {r.run_name: str(r.note).replace("|", "/") for r in exp.itertuples() if isinstance(r.note, str) and r.note not in ("ngưỡng 0,5",)}
rows, rows_asp = [], []
for d in sorted(p for p in RUNS_DIR.iterdir() if (p / "oof.npy").exists()):
    oof = np.load(d / "oof.npy")
    if oof.shape != y.shape:
        continue
    cfg = json.loads((d / "config.json").read_text(encoding="utf-8")) if (d / "config.json").exists() else {}
    is_ens = "ensemble_of" in cfg or d.name.startswith("ens")
    b05 = (oof >= 0.5).astype(int)
    bn = nested_binary(oof, y, fold)
    folds = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(d.glob("fold*.json"))]
    secs = sum(x.get("train_seconds", 0) for x in folds)
    vram = max([x.get("peak_vram_gb", 0) for x in folds] or [0])
    best_ep = ",".join(str(x.get("best_epoch", "")) for x in folds)
    gpu = json.loads((d / "env.json").read_text())["gpu"].replace("NVIDIA GeForce ", "") if (d / "env.json").exists() else ""
    has_w = (d / "weights").exists() and any((d / "weights").glob("*.safetensors"))
    full = (RUNS_DIR / f"{d.name}_full" / "test_probs.npy").exists()
    if is_ens:
        mo = "ensemble: " + " + ".join(r for r in cfg.get("ensemble_of", []) if not r.endswith("_full")) + (" (test trộn bản _full)" if any(r.endswith("_full") for r in cfg.get("ensemble_of", [])) else "")
    elif "backbone" not in cfg:
        mo = "TF-IDF (word 1–2 + char_wb 2–5) + " + d.name.split("_")[-1].upper()
    else:
        mo = re.sub(r"^(FacebookAI|vinai|BAAI|uitnlp|5CD-AI|microsoft|intfloat)/", "", str(cfg.get("backbone", "?")))
        mo += f" · {cfg.get('head', '?')}" + (" · câu hỏi" + ("v2" if cfg.get("query_style") == "v2" else "") if cfg.get("query") else "")
        ex = cfg.get("extra")
        if ex:
            ex = ex if isinstance(ex, list) else [ex]
            mo += " · +" + "+".join(e.replace("du_lieu_them", "dlt").replace(".csv", "") for e in ex)
        mo += f" · e{cfg.get('epochs', '?')} · seed {cfg.get('seed', '?')}"
    rows.append([d.name, mo, f(macro(b05, main)), f"**{f(macro(bn, main))}**", f(macro(bn, khen)), f(macro(bn, che)),
                 f(secs / 60, 0) if secs else "", f(vram, 1) if vram else "", gpu, best_ep, ("W" if has_w else "") + ("+F" if full else ""),
                 NOTES.get(d.name, "")])
    rows_asp.append([d.name, *[f(np.mean([f1_score(y[:, COLS.index(f"{a}_{p}")], bn[:, COLS.index(f"{a}_{p}")]) for p in ("khen", "che")]), 3) for a in ASPECTS],
                     f(min(f1_score(y[:, j], bn[:, j]) for j in main), 3)])

t_runs = table(["Run", "Mô hình", "CV ngưỡng 0,5", "CV nested", "F1 khen", "F1 chê", "Train (phút, 5 fold)", "VRAM đỉnh (GB)", "GPU",
                "Best epoch từng fold", "Weights trên laptop (W) / có bản full (F)", "Ghi chú (experiments.csv)"], rows)
t_runs_asp = table(["Run", *[NAME[a] for a in ASPECTS], "Nhãn thấp nhất"], rows_asp)

# ---------- ghi vào doc ----------
text = DOC.read_text(encoding="utf-8")
for key, val in {"public": t_sub, "public_asp": t_asp, "public_n": t_n, "runs": t_runs, "runs_asp": t_runs_asp}.items():
    text = re.sub(rf"(<!-- AUTO:{key} -->\n).*?(<!-- /AUTO:{key} -->)", lambda m: m.group(1) + val + "\n" + m.group(2), text, flags=re.S)
DOC.write_text(text, encoding="utf-8")
print(f"Đã cập nhật {DOC} ({len(rows)} run)")
