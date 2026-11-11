"""Nạp weights của một run, suy luận test, trả về xác suất trung bình các fold (n, 21)."""
import gc
import json

import numpy as np
import torch
from safetensors.torch import load_file

from .constants import COLS, RUNS_DIR
from .data import load_test
from .models.transformer import AbsaModel, load_tokenizer
from .train import encode_units, n_out, predict_ids, to_cols


def predict_run(name, device=None, texts=None):
    """texts=None: suy luận test_blind.csv; truyền texts để suy luận câu bất kỳ (ví dụ kiểm tra dữ liệu thêm)."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = RUNS_DIR / name
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    tok = load_tokenizer(cfg["backbone"])
    ids = encode_units(tok, load_test()["text"].tolist() if texts is None else list(texts), cfg)
    dtype = None  # float32: AMP khác nhau giữa các GPU làm lệch xác suất, có thể đổi nhãn sát ngưỡng
    files = sorted((run_dir / "weights").glob("*.safetensors"))  # fold0..4 hoặc full
    if not files:
        raise FileNotFoundError(f"Không có weights trong {run_dir}")
    probs = 0
    for path in files:
        with torch.device(device):  # dựng model thẳng trên thiết bị, không chiếm RAM CPU (model large ~2,2 GB)
            model = AbsaModel(cfg["backbone"], cfg["head"], vocab_size=len(tok), dropout=cfg["dropout"], pretrained=False, n_out=n_out(cfg))
        model.load_state_dict(load_file(path, device=device))
        probs = probs + to_cols(predict_ids(model, tok, ids, device, cfg["batch_size"] * 2, dtype, n_out(cfg)), cfg) / len(files)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    return probs
