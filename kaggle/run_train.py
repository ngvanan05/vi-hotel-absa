"""Chạy trên Kaggle: cài thư viện, tìm dữ liệu và code trong /kaggle/input, train theo config.

Có 2 GPU thì chia config thành 2 hàng, mỗi hàng chạy tuần tự trên một GPU.
Output nằm ở /kaggle/working/runs; log từng config ở /kaggle/working/logs. Không in text review.
"""
import glob
import os
import subprocess
import sys
import tarfile
import threading

CONFIGS = [  # đợt D1b-2 (16/11): R1 nhãn sửa tay — mỗi GPU 1 run
    "configs/phobert_la_e10_aug_r1.yaml",               # cổng đơn: so _r5b 0,9019 (cùng norm_v2)
    "configs/xlmr_large_la_e15_aug_synthABD_w_r1.yaml", # thay thành viên mạnh nhất ens_10 nếu qua cổng
]
PACKAGES = ["transformers==5.22.2", "underthesea==9.5.0", "iterative-stratification==0.1.9", "sentencepiece", "protobuf", "safetensors", "pyyaml", "bitsandbytes==0.50.2", "accelerate==1.15.0"]


def only(pattern):
    found = glob.glob(pattern, recursive=True)
    return found[0] if found else None


train_csv = only("/kaggle/input/**/train.csv")
if not train_csv:
    sys.exit("Không tìm thấy train.csv trong /kaggle/input: kiểm tra dataset dữ liệu đã gắn vào notebook chưa.")

code_dir = "/tmp/absa_code"
src = only("/kaggle/input/**/src/train.py")
if src:
    code_dir = os.path.dirname(os.path.dirname(src))
else:
    archive = only("/kaggle/input/**/code.tgz")
    if not archive:
        sys.exit("Không tìm thấy code: kiểm tra dataset code đã gắn vào notebook chưa.")
    os.makedirs(code_dir, exist_ok=True)
    with tarfile.open(archive) as t:
        t.extractall(code_dir, filter="data")

subprocess.run([sys.executable, "-m", "pip", "install", "-q", *PACKAGES], check=True)

n_gpu = len([l for l in subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.splitlines() if l.startswith("GPU")])
n_gpu = max(1, min(n_gpu, 2))
os.makedirs("/kaggle/working/logs", exist_ok=True)
failed = []


def worker(gpu, configs):
    env = {
        **os.environ,
        "ABSA_DATA_DIR": os.path.dirname(train_csv),
        "ABSA_RUNS_DIR": "/kaggle/working/runs",
        "CUDA_VISIBLE_DEVICES": str(gpu),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",  # giảm phân mảnh VRAM (LLM 9B sát 15 GB)
    }
    for config in configs:
        name = os.path.splitext(os.path.basename(config))[0]
        log = f"/kaggle/working/logs/{name}.log"
        print(f"=== GPU {gpu}: {config} bắt đầu", flush=True)
        with open(log, "w", encoding="utf-8") as f:
            code = subprocess.run([sys.executable, "scripts/train.py", "--config", config], cwd=code_dir, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
        keep = [l for l in open(log, encoding="utf-8", errors="replace") if l.startswith(("fold", "CV ", "Điểm fold", "F1 khen", "Nhãn yếu", "Tổng thời gian", "VRAM", "Traceback", "torch.", "RuntimeError"))]
        print(f"=== GPU {gpu}: {config} kết thúc (mã {code})\n" + "".join(keep[-12:]), flush=True)
        if code:
            failed.append(config)


# CONFIGS là danh sách phẳng (chia xen kẽ cho các GPU) hoặc danh sách các hàng, mỗi hàng một GPU
if CONFIGS and isinstance(CONFIGS[0], list):
    queues = CONFIGS[:n_gpu] if n_gpu > 1 else [sum(CONFIGS, [])]
else:
    queues = [CONFIGS[g::n_gpu] for g in range(n_gpu)]
threads = [threading.Thread(target=worker, args=(g, q)) for g, q in enumerate(queues)]
for t in threads:
    t.start()
for t in threads:
    t.join()
print(f"Xong. Lỗi: {failed or 'không'}. Tải /kaggle/working/runs về máy.", flush=True)
