"""Dựng một danh sách bản nộp cụ thể (mỗi bản = tham số final_v22.py), ghi submissions/<prefix>_<NN>_<tên>/.

  python llm_thuc/v19/make_custom.py v21y "b30:--w_b21 0.3" "b35aug:--w_b21 0.35 --extra_q35 qwen35_9b_aug" ...
Mỗi bản: submission.csv (đã --kiem-tra), thresholds.json, NOTE.md (lệnh tái lập, OOF lồng, số ô khác bản đại diện #55).
"""
import json, subprocess, sys
import pandas as pd
from final_v22 import blend, get_args, REPO

prefix, specs = sys.argv[1], sys.argv[2:]
ref = pd.read_csv(REPO / "submissions/v21x_04_b40_k100/submission.csv")   # bản đại diện hiện tại (#55, 0,9442)
commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
seen = []
for i, spec in enumerate(specs, 1):
    name, args = spec.split(":", 1)
    argv = args.split()
    cv, sub, th, info = blend(get_args(argv), verbose=False)
    diff = int((sub.values != ref.values).sum())
    dup = next((s for s, v in seen if (v == sub.values).all()), None)
    if dup or diff == 0:
        print(f"{name}: OOF {cv:.4f} — trùng {'#55' if diff == 0 else dup}, bỏ qua")
        continue
    d = REPO / f"submissions/{prefix}_{i:02d}_{name}"
    d.mkdir(parents=True, exist_ok=True)
    sub.to_csv(d / "submission.csv", index=False)
    (d / "thresholds.json").write_text(json.dumps(dict(zip(sub.columns[1:], map(float, th))), indent=1))
    cmd = f"python llm_thuc/v19/final_v22.py {args} --out submissions/{d.name}/submission.csv"
    (d / "NOTE.md").write_text(
        f"# {d.name}\n\n- Lệnh tái lập (từ gốc repo): `{cmd}`\n- Commit: {commit}\n- Thành phần: {info}\n"
        f"- OOF lồng (fold Thức): **{cv:.4f}** (v21 0,9306; #55 0,9302). {diff} ô khác #55 trên test.\n- Điểm public: (điền sau khi nộp)\n")
    ok = subprocess.run([sys.executable, str(REPO / "data/score_absa.py"), "--kiem-tra", str(d / "submission.csv"), str(REPO / "data/test_blind.csv")],
                        capture_output=True, text=True).stdout.strip().splitlines()[-1]
    seen.append((d.name, sub.values))
    print(f"{d.name}: OOF {cv:.4f}, {diff} ô khác #55 — {ok}", flush=True)
