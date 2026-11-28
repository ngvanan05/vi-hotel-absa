"""Chạy lại lệnh tái lập ghi trong NOTE.md của các bản nộp (v21x/v21y/v21w/v21z, bản 30, bản 50) và đếm ô lệch.

  python scripts/verify_repro.py
Bản final_v22.py ghi ra thư mục tạm; bản ghép (make_splice.py) ghi ra submissions/zz_<tên> rồi xóa.
"""
import glob, os, re, shutil, subprocess, sys, tempfile
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
PY = sys.executable
tmp = tempfile.mkdtemp()
bad = 0


def compare(name, out, ref):
    global bad
    if not os.path.exists(out):
        print(f"{name:30s} LỖI: không tạo được file"); bad += 1; return
    diff = int((pd.read_csv(out).values != pd.read_csv(ref).values).sum())
    print(f"{name:30s} lệch {diff} ô"); bad += diff > 0


dirs = sorted(glob.glob("submissions/v21[xyw]_*/")) + sorted(glob.glob("submissions/v21z_*/"))
for d in dirs:
    name = d.rstrip("/").split("/")[-1]
    cmd = re.search(r"Lệnh tái lập[^`]*`([^`]+)`", open(d + "NOTE.md").read()).group(1)
    if "make_splice" in cmd:
        parts = cmd.split()[2:]
        parts[0] = "zz_" + name
        subprocess.run([PY, "llm_thuc/v19/make_splice.py"] + parts, capture_output=True, text=True)
        compare(name, f"submissions/zz_{name}/submission.csv", d + "submission.csv")
        shutil.rmtree(f"submissions/zz_{name}", ignore_errors=True)
    else:
        args = cmd.split("final_v22.py")[1].split("--out")[0].split()
        out = f"{tmp}/{name}.csv"
        subprocess.run([PY, "llm_thuc/v19/final_v22.py"] + args + ["--out", out], capture_output=True, text=True)
        compare(name, out, d + "submission.csv")

# nguồn cũ dùng trong bản ghép
subprocess.run([PY, "scripts/make_submission.py", "--run", "ens_19", "--name", "zz_30", "--che-weight", "0.7", "--khen-weight", "1.27"], capture_output=True)
compare("30_ens12_Xavg_che07_khen127", "submissions/zz_30/submission.csv", "submissions/30_ens12_Xavg_che07_khen127/submission.csv")
shutil.rmtree("submissions/zz_30", ignore_errors=True)
npz = [f"dl_tmp/thuc/thuc_f{k}.npz" for k in range(5)]
subprocess.run([PY, "scripts/ens_llm.py", "--npz", *npz, "--alpha", "0.7", "--name", "zz_50"], capture_output=True)
compare("50_ens21_thucq35x5_a07_che07", "submissions/zz_50/submission.csv", "submissions/50_ens21_thucq35x5_a07_che07/submission.csv")
shutil.rmtree("submissions/zz_50", ignore_errors=True)
print("Số bản lỗi/lệch:", bad)
