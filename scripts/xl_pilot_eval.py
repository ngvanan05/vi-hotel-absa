"""Chấm go/no-go cho pilot XLM-R XL (chỉ các fold đã chạy, mặc định 0 và 1). Chỉ dùng xác suất + nhãn, không đọc text.

Dùng: python scripts/xl_pilot_eval.py [--run xlmr_xl_lora_la_e8_abd] [--folds 0 1]

Đạt khi cả hai:
  1. F1 ngưỡng 0,5 ở epoch tốt nhất, trung bình các fold ≥ mốc XLM-R large + 0,005. Mốc = trung bình 2 lần chạy cùng
     config XLM-R large (synthABD và synthABD_w) trên đúng các fold đó.
  2. ens_10 + XL hơn ens_10 ít nhất 0,004 trên các dòng thuộc các fold đó (ngưỡng nested chéo giữa các fold).
Ghi thêm <run>/pilot_eval.json.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import expit, logit
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.constants import COLS, MAIN_LABELS, RUNS_DIR  # noqa: E402
from src.data import labels, load_folds, load_train  # noqa: E402
from src.ensemble import load_run  # noqa: E402
from src.threshold import nested_binary  # noqa: E402

ENS10 = ["phobert_la_e10_aug", "xlmr_large_mean_e10", "xlmr_large_la_e10", "xlmr_large_la_e15_aug_synthABD_w",
         "xlmr_large_la_e15_s7", "xlmr_large_aq2_e5_aug_w"]
REF = ["xlmr_large_la_e15_aug_synthABD_w", "xlmr_large_la_e15_aug_synthABD"]
EPS = 1e-6

ap = argparse.ArgumentParser()
ap.add_argument("--run", default="xlmr_xl_lora_la_e8_abd")
ap.add_argument("--folds", type=int, nargs="*")
args = ap.parse_args()

run_dir = RUNS_DIR / args.run
folds = args.folds if args.folds else sorted(int(p.stem.removeprefix("fold")) for p in run_dir.glob("fold[0-9].json"))
if not folds:
    sys.exit(f"Không có fold nào trong {run_dir}")
df = load_train()
y, fold = labels(df), load_folds(df)
main = [COLS.index(c) for c in MAIN_LABELS]

# 1. Model đơn: log từng epoch và so với XLM-R large trên cùng fold
print(f"== {args.run}, fold {folds}")
infos = {k: json.loads((run_dir / f"fold{k}.json").read_text(encoding="utf-8")) for k in folds}
for k, inf in infos.items():
    f1s = [r["absa_f1"] for r in inf["log"]]
    mins = [round(r["seconds"] / 60, 1) for r in inf["log"]]
    print(f"fold {k}: tốt nhất {inf['best_f1']:.4f} ở epoch {inf['best_epoch']} | {inf['train_seconds'] / 60:.0f} phút | "
          f"VRAM đỉnh {inf['peak_vram_gb']:.1f} GB | RAM đỉnh {inf['peak_ram_gb']:.1f} GB")
    print(f"   F1 theo epoch {f1s} | phút/epoch {mins}")
ref = {r: [json.loads((RUNS_DIR / r / f"fold{k}.json").read_text(encoding="utf-8"))["best_f1"] for k in folds] for r in REF}
xl_mean = float(np.mean([infos[k]["best_f1"] for k in folds]))
ref_mean = float(np.mean([v for r in REF for v in ref[r]]))
for r in REF:
    print(f"   mốc {r}: {[round(v, 4) for v in ref[r]]}")
crit1 = xl_mean >= ref_mean + 0.005
print(f"Tiêu chí 1 (ngưỡng 0,5): XL {xl_mean:.4f} vs large {ref_mean:.4f} → {xl_mean - ref_mean:+.4f} "
      f"(cần ≥ +0,005): {'ĐẠT' if crit1 else 'KHÔNG ĐẠT'}")

# 2. Ensemble trên các dòng của các fold đã chạy, ngưỡng nested chéo giữa các fold
rows = np.where(np.isin(fold, folds))[0]
oof = np.full((len(df), len(COLS)), np.nan, dtype=np.float32)
for k in folds:
    d = np.load(run_dir / f"fold{k}.npz")
    oof[d["va"]] = d["oof"]
lx = logit(np.clip(oof[rows], EPS, 1 - EPS))
zx = (lx - lx.mean(0)) / (lx.std(0) + 1e-6)
zs = {n: load_run(n)[0][rows] for n in ENS10}  # z theo thống kê OOF đầy đủ của từng run, như lúc ghép ens_10
yy, ff = y[rows], fold[rows]


def ens(names, extra=None):
    z = [zs[n] for n in names] + ([extra] if extra is not None else [])
    return expit(np.mean(z, axis=0))


def macro(b, idx):
    return float(np.mean([f1_score(yy[idx, j], b[idx, j]) for j in main]))


cands = {
    "ens_10": ens(ENS10),
    "ens_10 + XL": ens(ENS10, zx),
    "ens_10, XL thay synthABD_w": ens([n for n in ENS10 if n != "xlmr_large_la_e15_aug_synthABD_w"], zx),
    "XL đơn": expit(zx),
    "large synthABD_w đơn": expit(zs["xlmr_large_la_e15_aug_synthABD_w"]),
}
if len(folds) > 1:
    pred = {k: nested_binary(v, yy, ff) for k, v in cands.items()}
else:  # 1 fold: không có fold khác để học ngưỡng → ngưỡng 0,5
    pred = {k: (v >= 0.5).astype(int) for k, v in cands.items()}
all_idx = np.arange(len(rows))
rng = np.random.default_rng(0)
boots = [rng.integers(0, len(rows), len(rows)) for _ in range(500)]
score = {k: macro(b, all_idx) for k, b in pred.items()}


def p_better(a, b):
    return float(np.mean([macro(pred[a], i) > macro(pred[b], i) for i in boots]))


print(f"\nNgưỡng nested chéo {len(folds)} fold, {len(rows)} dòng:")
for k in cands:
    print(f"  {k:28s} {score[k]:.4f}")
gain_add = score["ens_10 + XL"] - score["ens_10"]
gain_rep = score["ens_10, XL thay synthABD_w"] - score["ens_10"]
p_add, p_rep = p_better("ens_10 + XL", "ens_10"), p_better("ens_10, XL thay synthABD_w", "ens_10")
p_single = p_better("XL đơn", "large synthABD_w đơn")
print(f"  thêm XL: {gain_add:+.4f} (P {p_add:.2f}) | XL thay synthABD_w: {gain_rep:+.4f} (P {p_rep:.2f}) | "
      f"XL đơn vs large đơn: {score['XL đơn'] - score['large synthABD_w đơn']:+.4f} (P {p_single:.2f})")
crit2 = max(gain_add, gain_rep) >= 0.004
print(f"Tiêu chí 2 (ensemble, cần ≥ +0,004): {'ĐẠT' if crit2 else 'KHÔNG ĐẠT'}")
verdict = crit1 and crit2
print(f"\nKẾT LUẬN: {'ĐẠT → đề xuất chạy tiếp 3 fold + bản full (cần user duyệt)' if verdict else 'KHÔNG ĐẠT → dừng XL, bản 05 là bản cuối'}")

(run_dir / "pilot_eval.json").write_text(json.dumps({
    "folds": folds, "xl_mean_f1_05": xl_mean, "ref_mean_f1_05": ref_mean, "crit1": bool(crit1),
    "nested": score, "gain_add": gain_add, "gain_replace": gain_rep, "p_add": p_add, "p_replace": p_rep,
    "p_single": p_single, "crit2": bool(crit2), "pass": bool(verdict),
}, ensure_ascii=False, indent=2), encoding="utf-8")
