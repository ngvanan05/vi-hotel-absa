"""Dựng notebook Kaggle cho các job Qwen3.5-9B v2 (công thức Thức) còn lại: seed 5–8 theo fold + model FULL (100% train).

Dùng: python scripts/make_q35_jobs.py            # ghi dl_tmp/thuc/jobs/<tên job>/ (notebook + kernel-metadata, owner để OWNER)
      python scripts/make_q35_jobs.py --list     # in danh sách job
Đẩy:  sed -i 's/OWNER/<tài khoản>/' dl_tmp/thuc/jobs/<job>/kernel-metadata.json && kaggle kernels push -p dl_tmp/thuc/jobs/<job>

- Mỗi job dùng 2 GPU T4: mỗi GPU chạy 1 lệnh train_llm.py (tag/seed/fold riêng). Fold theo cách chia của Thức (llm_thuc/v19/folds.csv).
- Code + dữ liệu lấy nguyên từ notebook dl_tmp/thuc/push_v2s5-f01 (cùng train_llm.py/absa_utils.py/folds với v19).
- Model FULL: --folds -1, train trên 100% train.csv, dùng trọng số cuối epoch 3 (log v2: epoch 3 luôn là đỉnh val), chỉ ra test_<tag>_full.npy.
"""
import argparse
import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "dl_tmp/thuc/push_v2s5-f01/absa-qwen35-9b-v2s5-f01.ipynb"
OUT = ROOT / "dl_tmp/thuc/jobs"
SEED = {"qwen35_9b_v2s5": 2718, "qwen35_9b_v2s6": 3141, "qwen35_9b_v2s7": 1618, "qwen35_9b_v2s8": 4242,
        "qwen35_9b_full": 2024, "qwen35_9b_fulls2": 7, "qwen35_9b_fulls3": 99, "qwen35_9b_fulls4": 314}
# tên job -> [(tag, folds) cho GPU0, GPU1]
JOBS = {
    "q35-v2s5-f23": [("qwen35_9b_v2s5", "2"), ("qwen35_9b_v2s5", "3")],
    "q35-v2s56-f4": [("qwen35_9b_v2s5", "4"), ("qwen35_9b_v2s6", "4")],
    "q35-v2s6-f01": [("qwen35_9b_v2s6", "0"), ("qwen35_9b_v2s6", "1")],
    "q35-v2s6-f23": [("qwen35_9b_v2s6", "2"), ("qwen35_9b_v2s6", "3")],
    "q35-v2s7-f01": [("qwen35_9b_v2s7", "0"), ("qwen35_9b_v2s7", "1")],
    "q35-v2s7-f23": [("qwen35_9b_v2s7", "2"), ("qwen35_9b_v2s7", "3")],
    "q35-v2s78-f4": [("qwen35_9b_v2s7", "4"), ("qwen35_9b_v2s8", "4")],
    "q35-v2s8-f01": [("qwen35_9b_v2s8", "0"), ("qwen35_9b_v2s8", "1")],
    "q35-v2s8-f23": [("qwen35_9b_v2s8", "2"), ("qwen35_9b_v2s8", "3")],
    "q35-full-a": [("qwen35_9b_full", "-1"), ("qwen35_9b_fulls2", "-1")],
    "q35-full-b": [("qwen35_9b_fulls3", "-1"), ("qwen35_9b_fulls4", "-1")],
}
COMMON = ("--model Qwen/Qwen3.5-9B-Base --max_len 320 --bs 4 --accum 2 --epochs 3 --lr 1e-4 --head_lr 1e-3 "
          "--lora_r 32 --lora_alpha 64 --emb_fp16 --lora_targets "
          "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj,in_proj_qkv,in_proj_z,out_proj")

RUN = '''JOBS = {jobs!r}   # (tag, seed, folds) cho GPU0, GPU1
COMMON = {common!r}
procs = []
for g, (tag, seed, folds) in enumerate(JOBS):
    cmd = f'CUDA_VISIBLE_DEVICES={{g}} python train_llm.py {{COMMON}} --tag {{tag}} --seed {{seed}} --folds {{folds}} > train_gpu{{g}}.log 2>&1'
    print(cmd); procs.append((g, subprocess.Popen(cmd, shell=True)))
    time.sleep(90)   # lệch giờ tải mô hình giữa 2 tiến trình
t0 = time.time()
while any(p.poll() is None for _, p in procs):
    time.sleep(300)
    for g, _ in procs:
        L = open(f'train_gpu{{g}}.log').read().splitlines()
        V = [l for l in L if 'val ABSA' in l or 'xong' in l or 'Error' in l]; I = [l for l in L if ' it ' in l]
        print(f'[gpu{{g}}]', (I[-1][:120] if I else '...'), '||', (V[-1][:120] if V else 'chưa có val'), flush=True)
print('exit codes', [p.returncode for _, p in procs], f'{{(time.time()-t0)/60:.0f}} phút')
for g, _ in procs: print(f'--- gpu{{g}} tail'); print(open(f'train_gpu{{g}}.log').read()[-3000:])
'''


def build(name, spec):
    nb = json.loads(SRC.read_text())
    c = nb["cells"]
    jobs = [(t, SEED[t], f) for t, f in spec]
    desc = "; ".join(f"GPU{g}: {t} seed {s} " + ("FULL (100% train)" if f == "-1" else f"fold {f}") for g, (t, s, f) in enumerate(jobs))
    c[0]["source"] = (f"# ABSA – Qwen3.5-9B-Base QLoRA, công thức v2 của Thức — job `{name}`\n{desc}.\n"
                      "Fold theo cách chia của Thức. Không dữ liệu thêm, không sửa nhãn. Claude dựng (scripts/make_q35_jobs.py).\n")
    c[3]["source"] = RUN.format(jobs=jobs, common=COMMON)
    c[4]["source"] = f"!zip -q -r outputs_{name.replace('-', '_')}.zip outputs models requirements_llm_gpu.txt train_gpu*.log\n!rm -rf ~/.cache/huggingface"
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    (d / f"absa-{name}.ipynb").write_text(json.dumps(nb, ensure_ascii=False))
    meta = json.loads((SRC.parent / "kernel-metadata.json").read_text())
    meta.update(id=f"OWNER/absa-{name}", title=f"absa-{name}", code_file=f"absa-{name}.ipynb")
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    return desc


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    for n, s in JOBS.items():
        print(f"{n:14s}", build(n, s) if not a.list else s)
