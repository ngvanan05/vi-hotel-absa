"""Tái lập bản đại diện #80 (v21z_05_splice, public 0,9562) từ xác suất đã lưu, không dùng file nộp cũ nào.

  python scripts/reproduce_best.py [--out submission.csv]

Các bước (mỗi bước tất định, chỉ numpy/pandas):
  1. 5 bản nguồn:
     A = final_v22.py --w_b21 0.4                      (v21: 0,6 · v19 Thức + 0,4 · bản 21; #55)
     B = final_v22.py --w_b21 0.4 --che_k 0.85         (#58)
     C = final_v22.py --w_b21 0 --gw 0,1,0             (chỉ Qwen3.5-9B, 20 adapter; #72)
     D = make_submission.py --run ens_19 --che-weight 0.7 --khen-weight 1.27   (bản 21, ngưỡng khen ×1,27; bản 30)
     E = ens_llm.py --npz thuc_f0..4 --alpha 0.7       (0,3 · bản 21 + 0,7 · Qwen3.5 Thức; bản 50)
  2. Ghép cột (chọn theo F1 public từng nhãn — phải khai trong báo cáo):
     A cho mọi cột, trừ nhan_vien_khen, sach_se_che, an_uong_khen, an_uong_che ← D; tien_nghi_khen ← E;
     tien_nghi_che ← B; vi_tri_che ← C. Sau đó nhac = max(nhac, khen, che).
  3. So với submissions/v21z_05_splice/submission.csv (phải 0 ô lệch).
Xác suất đầu vào: llm_thuc/v19/outputs (55 model của Thức, weights trên Drive — MANIFEST_drive.csv), runs/ens_19 (bản 21),
dl_tmp/thuc/thuc_f*.npz (f0,f1 = qwen35_9b_v2s2, f4 = qwen35_9b_v2s4 của Thức; f2,f3 = kernel anhxuntrn/absa-qwen35-9b-v2s4-f23).
"""
import argparse, os, shutil, subprocess, sys, tempfile
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, "llm_thuc/v19"))
from absa_utils import COLS, enforce_nhac  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="submission.csv")
a = ap.parse_args()
PY, tmp = sys.executable, tempfile.mkdtemp()


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]


src = {}
for k, args in {"A": ["--w_b21", "0.4"], "B": ["--w_b21", "0.4", "--che_k", "0.85"], "C": ["--w_b21", "0", "--gw", "0,1,0"]}.items():
    run([PY, "llm_thuc/v19/final_v22.py", *args, "--out", f"{tmp}/{k}.csv"])
    src[k] = pd.read_csv(f"{tmp}/{k}.csv")
run([PY, "scripts/make_submission.py", "--run", "ens_19", "--name", "zz_repro_D", "--che-weight", "0.7", "--khen-weight", "1.27"])
src["D"] = pd.read_csv("submissions/zz_repro_D/submission.csv")
run([PY, "scripts/ens_llm.py", "--npz", *[f"dl_tmp/thuc/thuc_f{k}.npz" for k in range(5)], "--alpha", "0.7", "--name", "zz_repro_E"])
src["E"] = pd.read_csv("submissions/zz_repro_E/submission.csv")
for d in ("zz_repro_D", "zz_repro_E"):
    shutil.rmtree(f"submissions/{d}", ignore_errors=True)

sub = src["A"].copy()
for col, k in {"nhan_vien_khen": "D", "sach_se_che": "D", "an_uong_khen": "D", "an_uong_che": "D",
               "tien_nghi_khen": "E", "tien_nghi_che": "B", "vi_tri_che": "C"}.items():
    assert (src[k]["id"].values == sub["id"].values).all()
    sub[col] = src[k][col].values
sub = pd.concat([sub[["id"]], enforce_nhac(sub[COLS])[COLS]], axis=1)
sub.to_csv(a.out, index=False)
ref = pd.read_csv("submissions/v21z_05_splice/submission.csv")
print(f"Đã ghi {a.out}. Lệch so với bản đã nộp #80 (public 0,9562): {int((sub.values != ref.values).sum())} ô")
