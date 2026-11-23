"""Trộn bản 21 (ens_19) với nhiều LLM (mỗi LLM là bộ npz OOF theo fold riêng), ghi file nộp.

Dùng:
  python scripts/ens_multi.py --base 0.35 \
      --llm q35:0.45:dl_tmp/thuc/thuc_f{0,1,2,3,4}.npz \
      --llm aug:0.2:dl_tmp/thuc/aug_f{0,1,2,3,4}.npz --name 51_...
  (mỗi --llm là "tên:trọng số:file1,file2,..." hoặc các file cách nhau bởi dấu phẩy sau khi shell mở {})

- Điểm trộn = w_base · logit(bản 21) + Σ w_i · z(LLM_i); z chuẩn hóa theo mean/std OOF của LLM đó.
  Test của LLM = TB xác suất các fold model. Giống ens_llm.py khi chỉ có 1 LLM.
- Chỉ dùng các dòng mọi LLM đều có OOF. Ngưỡng 14 nhãn học trên các dòng đó (chê ×0,7);
  CV báo cáo = nested theo folds.csv của nhóm (cách chấm như combo_eval.py).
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
ap.add_argument("--base", type=float, required=True, help="trọng số bản 21")
ap.add_argument("--llm", action="append", required=True, help="tên:trọng số:file1,file2,...")
ap.add_argument("--name", required=True)
ap.add_argument("--che-weight", type=float, default=0.7)
ap.add_argument("--note", default="")
a = ap.parse_args()

eps = 1e-6
df = load_train()
y, fold = labels(df), load_folds(df)
main = [COLS.index(c) for c in MAIN_LABELS]
lg = lambda p: logit(np.clip(np.asarray(p, np.float64), eps, 1 - eps))  # noqa: E731
base_oof = lg(np.load(RUNS_DIR / "ens_19" / "oof.npy"))
base_te = lg(np.load(RUNS_DIR / "ens_19" / "test_probs.npy"))

comps, mask = [], np.ones(len(df), bool)
for spec in a.llm:
    name, w, files = spec.split(":", 2)
    files = [f for f in files.split(",") if f]
    q, m, tests = np.zeros_like(base_oof), np.zeros(len(df), bool), []
    for f in files:
        d = np.load(f)
        assert not m[d["va"]].any(), f"{f}: trùng dòng"
        q[d["va"]], m[d["va"]] = d["oof"], True
        tests.append(d["test"])
    comps.append((name, float(w), files, q, m, np.mean(tests, 0)))
    mask &= m
rows = np.flatnonzero(mask)

oof_z, te_z = a.base * base_oof[rows], a.base * base_te
for name, w, files, q, m, te in comps:
    lo = lg(q[rows])
    mu, sd = lo.mean(0), lo.std(0) + eps
    oof_z = oof_z + w * (lo - mu) / sd
    te_z = te_z + w * (lg(te) - mu) / sd
oof, te = expit(oof_z), expit(te_z)

fy, ff = y[rows], fold[rows]
score = lambda p: np.mean([f1_score(fy[:, j], nested_binary(p, fy, ff, a.che_weight)[:, j]) for j in main])  # noqa: E731
cv, cv_base = score(oof), score(expit(base_oof[rows]))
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
cmd = f"python scripts/ens_multi.py --base {a.base} " + " ".join(f"--llm {n}:{w}:{','.join(fs)}" for n, w, fs, *_ in comps) + f" --name {a.name}"
mix = f"{a.base} · bản 21 + " + " + ".join(f"{w} · {n}" for n, w, *_ in comps)
(out / "NOTE.md").write_text(
    f"# {a.name}\n\n- Lệnh: `{cmd}`\n- Commit: {commit}\n"
    f"- = {mix} (LLM z-score), ngưỡng học trên {len(rows)} dòng, chê ×{a.che_weight}.\n"
    f"- CV nested trên {len(rows)} dòng: bản 21 {cv_base:.4f} → **{cv:.4f}**. {diff} ô nhãn chính khác bản 21 trên test.\n"
    f"- {a.note}\n- Điểm public: (điền sau khi nộp)\n",
    encoding="utf-8",
)
print(f"{diff} ô khác bản 21")
sys.exit(subprocess.run([sys.executable, str(SCORER), "--kiem-tra", str(out / "submission.csv"), str(TEST_CSV)]).returncode)
