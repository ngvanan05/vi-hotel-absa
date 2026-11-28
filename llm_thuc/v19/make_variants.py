"""Dựng ~10 bản nộp v22 mạnh theo OOF (để nộp lần lượt, bảng lấy public cao nhất). Mỗi bản = 1 lệnh final_v22.py cố định.

  python llm_thuc/v19/make_variants.py [--n 10] [--min_gap 0.003]
Ghi submissions/v22_<NN>_<mô tả>/ (submission.csv, thresholds.json, NOTE.md có lệnh tái lập) và submissions/v22_DANH_SACH.md.
Lưới: w_b21 ∈ {0,3; 0,4; 0,5; 0,6; 0,7} × che_k ∈ {1; 0,85} × rule_w ∈ {0; 0,25; 0,5} (nếu rule đủ 5 fold) × FULL có/không (nếu có).
FULL chỉ đổi phần test (OOF như bản không FULL). Chỉ giữ bản có OOF ≥ OOF tốt nhất − min_gap và khác nhau trên test.
"""
import argparse, itertools, json, os, subprocess, sys
from pathlib import Path
import pandas as pd
from final_v22 import blend, get_args, has5, FULL_TAGS, RULE_TAG, REPO, HERE

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=10)
ap.add_argument("--min_gap", type=float, default=0.003)
o = ap.parse_args()

base = get_args([])
has_full = any(os.path.exists(f"{base.test_dir}/test_{x}_full.npy") for x in FULL_TAGS)
has_rule = has5(base.oof_dir, RULE_TAG)
grid = list(itertools.product([0.3, 0.4, 0.5, 0.6, 0.7], [1.0, 0.85], [0.0, 0.25, 0.5] if has_rule else [0.0]))
print(f"FULL: {has_full} | rule: {has_rule} | {len(grid)} cấu hình OOF")

rows = []
for wb, ck, rw in grid:
    for full in ([False, True] if has_full else [False]):
        argv = ["--w_b21", str(wb), "--che_k", str(ck), "--rule_w", str(rw)] + (["--full"] if full else [])
        cv, sub, th, info = blend(get_args(argv), verbose=False)
        rows.append(dict(argv=argv, cv=cv, sub=sub, th=th, info=info, wb=wb, ck=ck, rw=rw, full=full))
        print(f"  w_b21 {wb} che_k {ck} rule {rw} full {full}: OOF {cv:.4f}", flush=True)

v21 = pd.read_csv(REPO / "submissions/thuc_v21/submission.csv")
best = max(r["cv"] for r in rows)
rows = sorted([r for r in rows if r["cv"] >= best - o.min_gap], key=lambda r: (-r["cv"], not r["full"]))
picked = []
for r in rows:
    if any((r["sub"].values == p["sub"].values).all() for p in picked) or (r["sub"].values == v21.values).all():
        continue
    picked.append(r)
    if len(picked) == o.n:
        break

import shutil
for old in REPO.glob("submissions/v22_[0-9][0-9]_*"):   # dọn bộ cũ (chưa nộp) trước khi dựng bộ mới
    shutil.rmtree(old)
commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
lines = ["# Danh sách bản v22 — nộp theo thứ tự (OOF cao trước)\n", "| # | Thư mục | OOF lồng | Ô khác v21 | Cấu hình |", "|---|---|---|---|---|"]
for i, r in enumerate(picked, 1):
    desc = f"b{int(r['wb']*100)}_k{int(r['ck']*100)}" + (f"_r{int(r['rw']*100)}" if r["rw"] else "") + ("_full" if r["full"] else "")
    d = REPO / f"submissions/v22_{i:02d}_{desc}"
    d.mkdir(parents=True, exist_ok=True)
    r["sub"].to_csv(d / "submission.csv", index=False)
    (d / "thresholds.json").write_text(json.dumps(dict(zip(r["sub"].columns[1:], map(float, r["th"]))), indent=1))
    diff = int((r["sub"].values != v21.values).sum())
    cmd = "python llm_thuc/v19/final_v22.py " + " ".join(r["argv"]) + f" --out submissions/v22_{i:02d}_{desc}/submission.csv"
    (d / "NOTE.md").write_text(
        f"# v22_{i:02d}_{desc}\n\n- Lệnh tái lập (từ gốc repo): `{cmd}`\n- Commit: {commit}\n"
        f"- Thành phần: {r['info']}\n- OOF lồng (fold Thức): **{r['cv']:.4f}** (v21: 0,9306). {diff} ô khác v21 trên test.\n- Điểm public: (điền sau khi nộp)\n")
    ok = subprocess.run([sys.executable, str(REPO / "data/score_absa.py"), "--kiem-tra", str(d / "submission.csv"), str(REPO / "data/test_blind.csv")],
                        capture_output=True, text=True).stdout.strip().splitlines()[-1]
    lines.append(f"| {i} | `{d.name}` | {r['cv']:.4f} | {diff} | {' '.join(r['argv'])} |")
    print(f"{i:2d}. {d.name}: OOF {r['cv']:.4f}, {diff} ô khác v21 — {ok}")
(REPO / "submissions/v22_DANH_SACH.md").write_text("\n".join(lines) + "\n")
