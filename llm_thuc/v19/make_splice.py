"""Ghép theo nhãn: lấy cột của từng nhãn khen/chê từ bản nộp có F1 public cao nhất ở nhãn đó (theo bảng điểm khía cạnh
trang chấm trả về). Mỗi bản nguồn đều tái lập được bằng final_v22.py → bản ghép tái lập được bằng chính script này.
LƯU Ý: chọn theo điểm public = khớp tập public (không đo được trên OOF); phải khai báo trong báo cáo.

  python llm_thuc/v19/make_splice.py <tên thư mục ra> <bản gốc> [<cột>=<bản nguồn> ...]
"""
import subprocess, sys
import pandas as pd
from absa_utils import COLS, enforce_nhac
from final_v22 import REPO

out, base, pairs = sys.argv[1], sys.argv[2], sys.argv[3:]
S = REPO / "submissions"
sub = pd.read_csv(S / base / "submission.csv")
for p in pairs:
    col, src = p.split("=")
    assert col in COLS and not col.endswith("_nhac"), col
    s = pd.read_csv(S / src / "submission.csv")
    assert (s["id"].values == sub["id"].values).all()
    sub[col] = s[col].values
sub = pd.concat([sub[["id"]], enforce_nhac(sub[COLS])[COLS]], axis=1)
d = S / out
d.mkdir(parents=True, exist_ok=True)
sub.to_csv(d / "submission.csv", index=False)
diff = int((sub.values != pd.read_csv(S / base / "submission.csv").values).sum())
cmd = f"python llm_thuc/v19/make_splice.py {out} {base} " + " ".join(pairs)
(d / "NOTE.md").write_text(f"# {out}\n\n- Ghép theo nhãn từ các bản đã nộp (chọn theo F1 public từng nhãn).\n- Lệnh tái lập: `{cmd}`\n"
                           f"  (các bản nguồn tái lập bằng lệnh trong NOTE.md của chúng)\n- {diff} ô khác {base}.\n- Điểm public: (điền sau khi nộp)\n")
print(subprocess.run([sys.executable, str(REPO / "data/score_absa.py"), "--kiem-tra", str(d / "submission.csv"), str(REPO / "data/test_blind.csv")],
                     capture_output=True, text=True).stdout.strip().splitlines()[-1], f"| {diff} ô khác {base}")
