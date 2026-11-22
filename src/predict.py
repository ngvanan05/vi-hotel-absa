"""Nạp weights của một run, suy luận test, trả về xác suất trung bình các fold (n, 21)."""
import gc
import json

import numpy as np
import torch

from .constants import COLS, RUNS_DIR
from .data import load_test
from .models.transformer import AbsaModel, load_tokenizer
from .train import encode_units, n_out, predict_ids, sm_groups, to_cols
from .weights_io import load_weights


def predict_run(name, device=None, texts=None, run_dir=None):
    """texts=None: suy luận test_blind.csv; truyền texts để suy luận câu bất kỳ (ví dụ kiểm tra dữ liệu thêm).
    run_dir: thư mục run (mặc định RUNS_DIR/name), ví dụ thư mục weights đã đóng gói."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = RUNS_DIR / name if run_dir is None else run_dir
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    tok = load_tokenizer(cfg["backbone"], cfg.get("revision"))
    texts = load_test()["text"].tolist() if texts is None else list(texts)
    owner = None
    if cfg.get("clause"):
        # R4: giống hệt lúc train (src/clause.py): tách mệnh đề, dự đoán từng mệnh đề, max theo review cho TỪNG fold,
        # rồi mới lấy trung bình các fold
        from .clause import _SPLIT, _SPLIT_SENT, build_units
        from .clause import encode_units as clause_units

        pat = _SPLIT_SENT if cfg.get("clause_split") == "sentence" else _SPLIT
        units, owner, _ = build_units(texts, cfg.get("clause_min_words", 3), pat)
        ids = clause_units(tok, units, owner, texts, cfg)
    else:
        ids = encode_units(tok, texts, cfg)
    files = sorted((run_dir / "weights").glob("*.safetensors"))  # fold0..4 hoặc full
    if not files:
        raise FileNotFoundError(f"Không có weights trong {run_dir}")
    if cfg.get("lora"):
        return _predict_lora(cfg, tok, ids, files, device)
    dtype = None  # float32: AMP khác nhau giữa các GPU làm lệch xác suất, có thể đổi nhãn sát ngưỡng
    probs = 0
    for path in files:
        with torch.device(device):  # dựng model thẳng trên thiết bị, không chiếm RAM CPU (model large ~2,2 GB)
            model = AbsaModel(cfg["backbone"], cfg["head"], vocab_size=len(tok), dropout=cfg["dropout"], pretrained=False, n_out=n_out(cfg))
        model.load_state_dict(load_weights(path, device=device))
        pr = to_cols(predict_ids(model, tok, ids, device, cfg["batch_size"] * 2, dtype, n_out(cfg), sm_groups(cfg)), cfg)
        if owner is not None:
            from .clause import review_max

            pr = review_max(pr, owner, len(texts))
        probs = probs + pr / len(files)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    return probs


def _predict_lora(cfg, tok, ids, files, device):
    """Run LoRA (XLM-R XL, LLM 7–9B 4-bit): encoder gốc đóng băng dùng chung cho mọi fold → nạp 1 lần (Hugging Face, ghim revision);
    mỗi fold chỉ nạp phần được học (LoRA, head, vector token mới). Encoder fp16 thì suy luận bằng fp16 như lúc train."""
    fp16_base = bool(cfg.get("base_fp16")) and device == "cuda"
    model = AbsaModel(cfg["backbone"], cfg["head"], vocab_size=len(tok), dropout=cfg["dropout"], n_out=n_out(cfg), lora=cfg["lora"],
                      revision=cfg.get("revision"), base_dtype=torch.float16 if fp16_base else torch.float32,
                      load_4bit=bool(cfg.get("load_4bit"))).to(device)  # LLM ≤ 9B: 4-bit như lúc train (vừa T4 16 GB)
    need = set(model.trainable_state())
    dtype = torch.float16 if fp16_base else None
    probs = 0
    for path in files:
        sd = load_weights(path, device=device)
        if set(sd) != need:
            raise ValueError(f"{path.name}: khóa không khớp phần LoRA của model ({len(set(sd) ^ need)} khóa lệch)")
        model.load_state_dict(sd, strict=False)
        probs = probs + to_cols(predict_ids(model, tok, ids, device, cfg["batch_size"] * 2, dtype, n_out(cfg), sm_groups(cfg)), cfg) / len(files)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return probs
