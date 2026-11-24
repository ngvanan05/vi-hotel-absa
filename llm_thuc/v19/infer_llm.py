"""Suy luận LLM + LoRA adapter (chạy trên 1 GPU T4 16GB, nạp 4-bit; hoặc CPU rất chậm).

    python infer_llm.py --model Qwen/Qwen2.5-7B --tag qwen25_7b --adapter_dir models/qwen25_7b --folds 0 1 2 3 4
Ra: outputs/test_<tag>_f<k>.npy (và oof_<tag>_f<k>.npy nếu --with_oof) – dùng tiếp trong submission.ipynb.
"""
import argparse, os, time
import numpy as np, pandas as pd, torch
from absa_utils import COLS
from train_llm import encode, predict


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-7B")
    p.add_argument("--tag", default="qwen25_7b")
    p.add_argument("--adapter_dir", default=None)
    p.add_argument("--head", default="last", choices=["last", "la"])
    p.add_argument("--data_dir", default="data")
    p.add_argument("--out_dir", default="outputs")
    p.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--max_len", type=int, default=320)
    p.add_argument("--bs", type=int, default=16)
    p.add_argument("--with_oof", action="store_true")
    p.add_argument("--no_4bit", action="store_true")
    a = p.parse_args(argv)
    a.adapter_dir = a.adapter_dir or f"models/{a.tag}"
    from transformers import AutoTokenizer, BitsAndBytesConfig
    from train_llm import seqcls_class
    AutoModelForSequenceClassification = seqcls_class(a.model)
    from peft import PeftModel
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    te = pd.read_csv(f"{a.data_dir}/test_blind.csv")
    ids_te = [encode(tok, t, a.max_len) for t in te.text]
    if a.with_oof:
        tr = pd.read_csv(f"{a.data_dir}/train.csv").merge(pd.read_csv(f"{a.data_dir}/folds.csv"), on="id")
    kw = dict(num_labels=len(COLS), problem_type="multi_label_classification")
    if a.no_4bit or device.type == "cpu":
        base = AutoModelForSequenceClassification.from_pretrained(a.model, torch_dtype=torch.float16 if device.type == "cuda" else torch.float32, **kw).to(device)
    else:
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
        base = AutoModelForSequenceClassification.from_pretrained(a.model, quantization_config=q, torch_dtype=torch.float16, device_map={"": 0}, **kw)
    base.config.pad_token_id = tok.pad_token_id
    from train_llm import attach_head
    attach_head(base, a.head)
    os.makedirs(a.out_dir, exist_ok=True)
    model = None
    for k in a.folds:
        t0 = time.time(); name = f"fold{k}" if k >= 0 else "full"     # k = -1: adapter train trên 100% dữ liệu
        if model is None:
            model = PeftModel.from_pretrained(base, f"{a.adapter_dir}/{name}", adapter_name=name)
        else:
            model.load_adapter(f"{a.adapter_dir}/{name}", adapter_name=name)
        model.set_adapter(name)
        np.save(f"{a.out_dir}/test_{a.tag}_{'f' + str(k) if k >= 0 else 'full'}.npy", predict(model, ids_te, tok.pad_token_id, a.bs, device))
        if a.with_oof and k >= 0:
            ids_va = [encode(tok, t, a.max_len) for t in tr[tr.fold == k].text]
            np.save(f"{a.out_dir}/oof_{a.tag}_f{k}.npy", predict(model, ids_va, tok.pad_token_id, a.bs, device))
        print(f"fold {k}: {time.time() - t0:.0f}s", flush=True)
    if torch.cuda.is_available():
        print(f"VRAM cao nhất: {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")


if __name__ == "__main__":
    main()
