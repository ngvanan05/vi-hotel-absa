"""Tái lập bản đại diện #92 (v21z_07_splice_oof, public 0,9567) từ xác suất đã lưu, không dùng file nộp cũ nào.

  python scripts/reproduce_best.py [--out submission.csv]

Nguồn (mỗi nguồn tất định, numpy/pandas):
  A   = final_v22 --w_b21 0.4                          (0,6 · v19 Thức + 0,4 · bản 21)
  W73 = A, --khen_k 1.15        W75 = A, --che_k 0.7 --khen_k 1.27        Y62 = final_v22 --w_b21 0.45
  C   = final_v22 --w_b21 0 --gw 0,1,0 (chỉ Qwen3.5)   C2 = C, --khen_k 1.27
  F50 = final_v22 --w_b21 0.5 --full (thêm 2 model Qwen3.5 FULL: test_qwen35_9b_full*_full.npy, kernel andrew1805/absa-q35-full-a)
  D2  = make_submission.py --run ens_19 --che-weight 0.5 --khen-weight 1.5   (bản 21)
Ghép cột: A cho mọi cột, trừ nhan_vien_khen←W73, sach_se_che←D2, an_uong_khen←C2, an_uong_che←W75, tien_nghi_khen←F50,
  tien_nghi_che←Y62, vi_tri_che←C; rồi nhac = max(nhac, khen, che). So với submissions/v21z_07_splice_oof (phải 0 ô lệch).
Cột _nhac (không tính điểm) mang dấu các lần ghép trước → script dựng lại đúng chuỗi 6 lần ghép (CHAIN), cần thêm nguồn
  X01/X03/X07 (final_v22 w_b21 0,7 / 0,6 chê×0,85 / 0,4 chê×0,85), AUG30 (w_b21 0,3 + Qwen3.5 câu viết lại), D (bản 30), E (bản 50).
Weights cần cho tái lập từ đầu: 55 model Thức (Drive, MANIFEST_drive.csv) + qwen35_9b_v2s4_f23_anhxuntrn.zip (thuc_f2/f3 cho E)
  + 2 model FULL (kernel andrew1805/absa-q35-full-a) + 5 fold Qwen3.5 aug (kernel andrew1805/absa-qwen35-9b-aug-f23,
  anhxuntrn/absa-qwen35-9b-aug-f01, -aug-f4) + 12 encoder bản 21 (dl_tmp/pack_b21).
Kiểm 29/11 00:20: 0 ô lệch.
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
V22 = {"A": ["--w_b21", "0.4"], "W73": ["--w_b21", "0.4", "--khen_k", "1.15"], "W75": ["--w_b21", "0.4", "--che_k", "0.7", "--khen_k", "1.27"],
       "C": ["--w_b21", "0", "--gw", "0,1,0"], "C2": ["--w_b21", "0", "--gw", "0,1,0", "--khen_k", "1.27"],
       "Y62": ["--w_b21", "0.45"], "F50": ["--w_b21", "0.5", "--full"],
       # nguồn của các lần ghép trước (chỉ còn để lại dấu trong cột _nhac, cột này không tính điểm nhưng phải khớp file)
       "X01": ["--w_b21", "0.7"], "X03": ["--w_b21", "0.6", "--che_k", "0.85"], "X07": ["--w_b21", "0.4", "--che_k", "0.85"],
       "AUG30": ["--w_b21", "0.3", "--extra_q35", "qwen35_9b_aug"]}
for k, args in V22.items():
    run([PY, "llm_thuc/v19/final_v22.py", *args, "--out", f"{tmp}/{k}.csv"])
    src[k] = pd.read_csv(f"{tmp}/{k}.csv")
for k, cmd, d in [("D2", ["scripts/make_submission.py", "--run", "ens_19", "--name", "zz_repro_D2", "--che-weight", "0.5", "--khen-weight", "1.5"], "zz_repro_D2"),
                  ("D", ["scripts/make_submission.py", "--run", "ens_19", "--name", "zz_repro_D", "--che-weight", "0.7", "--khen-weight", "1.27"], "zz_repro_D"),
                  ("E", ["scripts/ens_llm.py", "--npz", *[f"dl_tmp/thuc/thuc_f{i}.npz" for i in range(5)], "--alpha", "0.7", "--name", "zz_repro_E"], "zz_repro_E")]:
    run([PY, *cmd])
    src[k] = pd.read_csv(f"submissions/{d}/submission.csv")
    shutil.rmtree(f"submissions/{d}", ignore_errors=True)

# Dựng lại đúng chuỗi ghép đã nộp (mỗi bước: thay cột rồi nhac = max(nhac, khen, che))
CHAIN = [
    {"nhan_vien_khen": "X03", "an_uong_khen": "X01", "an_uong_che": "X07", "tien_nghi_che": "X07"},            # v21z_01 (#59)
    {"nhan_vien_khen": "AUG30"},                                                                             # v21z_02 (#69)
    {"nhan_vien_khen": "D", "sach_se_che": "D", "an_uong_khen": "D", "an_uong_che": "D", "tien_nghi_khen": "E"},  # v21z_03 (#70)
    {"vi_tri_che": "C"},                                                                                     # v21z_05 (#80)
    {"nhan_vien_khen": "W73", "sach_se_che": "D2", "an_uong_khen": "C2", "an_uong_che": "W75", "tien_nghi_che": "Y62"},  # v21z_06
    {"tien_nghi_khen": "F50"},                                                                               # v21z_07 (#92)
]
sub = src["A"].copy()
for step in CHAIN:
    for col, k in step.items():
        assert (src[k]["id"].values == sub["id"].values).all()
        sub[col] = src[k][col].values
    sub = pd.concat([sub[["id"]], enforce_nhac(sub[COLS])[COLS]], axis=1)
sub.to_csv(a.out, index=False)
ref = pd.read_csv("submissions/v21z_07_splice_oof/submission.csv")
print(f"Đã ghi {a.out}. Lệch so với bản đã nộp #92 (public 0,9567): {int((sub.values != ref.values).sum())} ô")
