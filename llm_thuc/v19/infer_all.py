"""Suy luận lại xác suất test của cả 55 mô hình fold trong bản nộp (v19) từ trọng số đã công bố – chạy được trên 1 GPU T4 16GB.

  python infer_all.py --weights weights --out_dir outputs_infer [--hf_repo <user>/<repo>]
  python final_v19.py --test_dir outputs_infer          # ghép -> submission.csv

Bố cục thư mục trọng số (giống repo HuggingFace):
  weights/<tag>/fold<k>/adapter_config.json, adapter_model.safetensors   (LoRA, Qwen3 / Qwen3.5)
  weights/<tag>/fold<k>.safetensors                                      (XLM-R-large + đầu label-attention, fp16)
Mô hình gốc (Qwen/Qwen3-8B-Base, Qwen/Qwen3.5-9B-Base, xlm-roberta-large) tự tải từ HuggingFace.
Thời gian tham khảo trên T4: ~1,5 phút/adapter LLM + nạp mô hình gốc; tổng ~1,5–2 giờ. VRAM đỉnh ~11 GB.
"""
import argparse, os, shutil, subprocess, sys, time

LLM = [  # tag, mô hình gốc
    ("qwen3_8b_v2", "Qwen/Qwen3-8B-Base"), ("qwen3_8b_v2s2", "Qwen/Qwen3-8B-Base"), ("qwen3_8b_v2s3", "Qwen/Qwen3-8B-Base"),
    ("qwen3_8b_v3", "Qwen/Qwen3-8B-Base"), ("qwen3_8b_v3s2", "Qwen/Qwen3-8B-Base"),
    ("qwen35_9b_v2", "Qwen/Qwen3.5-9B-Base"), ("qwen35_9b_v2s2", "Qwen/Qwen3.5-9B-Base"), ("qwen35_9b_v2s3", "Qwen/Qwen3.5-9B-Base"), ("qwen35_9b_v2s4", "Qwen/Qwen3.5-9B-Base"),
]
ENC = [("xlmr_la", "xlm-roberta-large"), ("xlmr_la_s2", "xlm-roberta-large")]


def run(cmd):
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="weights")
    ap.add_argument("--out_dir", default="outputs_infer")
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--hf_repo", default=None, help="tải trọng số từ repo HuggingFace này vào --weights")
    ap.add_argument("--only", nargs="*", default=None, help="chỉ chạy các tag này")
    ap.add_argument("--clean_cache", action="store_true", help="xóa cache mô hình gốc sau khi xong để đỡ tốn đĩa")
    a = ap.parse_args()
    if a.hf_repo:
        from huggingface_hub import snapshot_download
        snapshot_download(a.hf_repo, local_dir=a.weights)
    os.makedirs(a.out_dir, exist_ok=True)
    py, t0, prev = sys.executable, time.time(), None
    for tag, base in LLM:
        if a.only and tag not in a.only:
            continue
        if a.clean_cache and prev and prev != base:   # đổi mô hình gốc -> xóa cache cái cũ
            shutil.rmtree(os.path.expanduser("~/.cache/huggingface/hub/models--" + prev.replace("/", "--")), ignore_errors=True)
        run([py, "infer_llm.py", "--model", base, "--tag", tag, "--adapter_dir", f"{a.weights}/{tag}",
             "--data_dir", a.data_dir, "--out_dir", a.out_dir, "--max_len", "320", "--bs", "8"])
        prev = base
    for tag, base in ENC:
        if a.only and tag not in a.only:
            continue
        run([py, "train_transformer.py", "--model", base, "--tag", tag, "--predict_only", "--head", "la",
             "--model_dir", f"{a.weights}/{tag}", "--data_dir", a.data_dir, "--out_dir", a.out_dir,
             "--max_len", "256", "--folds", "0", "1", "2", "3", "4"])
    print(f"Xong suy luận sau {(time.time() - t0) / 60:.1f} phút -> {a.out_dir}")


if __name__ == "__main__":
    main()
