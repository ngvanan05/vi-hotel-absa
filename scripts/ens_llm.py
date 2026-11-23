"""Trộn bản 21 (ens_19) với một LLM chỉ có OOF trên một phần dòng (ví dụ Qwen3.5-9B của Thức, 3/5 fold theo cách chia riêng).

Dùng: python scripts/ens_llm.py --npz dl_tmp/thuc/thuc_f0.npz dl_tmp/thuc/thuc_f1.npz dl_tmp/thuc/thuc_f4.npz --alpha 0.6 --name 47_...
- Điểm trộn = (1 - alpha) · z(bản 21) + alpha · z(LLM). z(LLM) chuẩn hóa theo mean/std OOF của LLM; test = TB xác suất các fold.
- Ngưỡng 14 nhãn học trên các dòng có OOF của LLM (che_weight 0,7 như bản 21); CV báo cáo = nested theo folds.csv của nhóm.
- Mỗi dự đoán OOF của LLM là trung thực (dòng không nằm trong phần train của model dự đoán nó), dù cách chia fold khác nhóm.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.constants import COLS, MAIN_LABELS, ROOT, RUNS_DIR, SCORER, SUBMISSIONS_DIR, TEST_CSV  # noqa: E402
from src.data import labels, load_folds, load_test, load_train  # noqa: E402
from src.evaluate import to_binary  # noqa: E402
from src.threshold import fit, nested_binary  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--npz", nargs="+", required=True)
ap.add_argument("--alpha", type=float, required=True)
ap.add_argument("--name", required=True)
ap.add_argument("--che-weight", type=float, default=0.7)
ap.add_argument("--note", default="")
a = ap.parse_args()

eps = 1e-6
df = load_train()
y, fold = labels(df), load_folds(df)
main = [COLS.index(c) for c in MAIN_LABELS]
base_oof = logit(np.clip(np.load(RUNS_DIR / "ens_19" / "oof.npy").astype(np.float64), eps, 1 - eps))
base_te = logit(np.clip(np.load(RUNS_DIR / "ens_19" / "test_probs.npy").astype(np.float64), eps, 1 - eps))

q = np.zeros_like(base_oof)
rows, tests = [], []
for f in a.npz:
    d = np.load(f)
    q[d["va"]] = d["oof"]
    rows.append(d["va"])
    tests.append(d["test"])
rows = np.concatenate(rows)
assert len(set(rows)) == len(rows)
lo = logit(np.clip(q[rows], eps, 1 - eps))
mu, sd = lo.mean(0), lo.std(0) + eps
qz = (lo - mu) / sd
qz_te = (logit(np.clip(np.mean(tests, 0), eps, 1 - eps)) - mu) / sd

oof = expit((1 - a.alpha) * base_oof[rows] + a.alpha * qz)
te = expit((1 - a.alpha) * base_te + a.alpha * qz_te)
fy, ff = y[rows], fold[rows]
cv = np.mean([f1_score(fy[:, j], nested_binary(oof, fy, ff, a.che_weight)[:, j]) for j in main])
cv_base = np.mean([f1_score(fy[:, j], nested_binary(expit(base_oof[rows]), fy, ff, a.che_weight)[:, j]) for j in main])
th = fit(oof, fy, a.che_weight)
print(f"{len(rows)} dòng | CV nested: bản 21 {cv_base:.4f} → trộn {cv:.4f}")

out = SUBMISSIONS_DIR / a.name
out.mkdir(parents=True, exist_ok=True)
sub = pd.DataFrame(to_binary(te.astype(np.float32), th), columns=COLS)
sub.insert(0, "id", load_test()["id"].to_numpy())
sub.to_csv(out / "submission.csv", index=False, encoding="utf-8")
(out / "thresholds.json").write_text(json.dumps(dict(zip(COLS, np.round(th, 4).tolist())), indent=2), encoding="utf-8")
ref = pd.read_csv(SUBMISSIONS_DIR / "21_ens12_Xavg_che07" / "submission.csv")
diff = int((ref[MAIN_LABELS].to_numpy() != sub[MAIN_LABELS].to_numpy()).sum())
commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
(out / "NOTE.md").write_text(
    f"# {a.name}\n\n- Lệnh: `python scripts/ens_llm.py --npz {' '.join(a.npz)} --alpha {a.alpha} --name {a.name}`\n- Commit: {commit}\n"
    f"- = (1 − {a.alpha}) · bản 21 (ens_19) + {a.alpha} · LLM (z-score), ngưỡng học trên {len(rows)} dòng có OOF LLM, chê ×{a.che_weight}.\n"
    f"- CV nested trên {len(rows)} dòng: bản 21 {cv_base:.4f} → **{cv:.4f}**. {diff} ô nhãn chính khác bản 21 trên test.\n"
    f"- {a.note}\n- Điểm public: (điền sau khi nộp)\n",
    encoding="utf-8",
)
print(f"{diff} ô khác bản 21")
sys.exit(subprocess.run([sys.executable, str(SCORER), "--kiem-tra", str(out / "submission.csv"), str(TEST_CSV)]).returncode)
