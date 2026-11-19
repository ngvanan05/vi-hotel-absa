"""Đóng gói weights để nộp: fp16 + cắt bảng từ vựng (xem src/weights_io.py).

Dùng: python scripts/pack_weights.py --runs xlmr_large_la_e10 xlmr_large_la_e10_full ... --out /đường/dẫn/pack
Kết quả: <out>/<run>/config.json, <out>/<run>/weights/*.safetensors, <out>/<run>/kept_ids.json (chỉ số lượng).
Dòng giữ lại = token đặc biệt + mọi token xuất hiện khi mã hóa test và train theo đúng config của run
(kể cả câu hỏi ở dạng câu hỏi, tách từ ở PhoBERT). Chỉ dùng id token, không in text.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.constants import RUNS_DIR  # noqa: E402
from src.data import load_test, load_train  # noqa: E402
from src.models.transformer import load_tokenizer  # noqa: E402
from src.train import encode_units  # noqa: E402
from src.weights_io import load_weights, save_compact  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--runs", nargs="+", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()

texts = load_test()["text"].tolist() + load_train()["text"].tolist()
cache = {}


def kept_ids(cfg):
    key = (cfg["backbone"], cfg["max_len"], bool(cfg.get("segment")), bool(cfg.get("query")), str(cfg.get("query_style")),
           bool(cfg.get("clause")), str(cfg.get("clause_split")), cfg.get("clause_min_words"))
    if key not in cache:
        tok = load_tokenizer(cfg["backbone"])
        ids = set(tok.all_special_ids) | {i for i in (tok.pad_token_id, tok.bos_token_id, tok.eos_token_id, tok.unk_token_id) if i is not None}
        for seq in encode_units(tok, texts, cfg):
            ids.update(int(i) for i in seq)
        if cfg.get("clause"):
            # R4: mã hóa từng mệnh đề riêng có thể ra token khác (đầu mệnh đề) → giữ thêm id của mọi mệnh đề train + test
            from src.clause import _SPLIT, _SPLIT_SENT, build_units
            from src.clause import encode_units as clause_units

            pat = _SPLIT_SENT if cfg.get("clause_split") == "sentence" else _SPLIT
            units, owner, _ = build_units(texts, cfg.get("clause_min_words", 3), pat)
            for seq in clause_units(tok, units, owner, texts, cfg):
                ids.update(int(i) for i in seq)
        cache[key] = ids
    return cache[key]


for name in args.runs:
    src_dir, dst_dir = RUNS_DIR / name, Path(args.out) / name
    cfg = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
    keep = kept_ids(cfg)
    (dst_dir / "weights").mkdir(parents=True, exist_ok=True)
    shutil.copy(src_dir / "config.json", dst_dir / "config.json")
    for extra in ("oof.npy", "test_probs.npy"):  # oof: thống kê chuẩn hóa + ngưỡng; test_probs: xác suất gốc để đối chiếu
        if (src_dir / extra).exists():
            shutil.copy(src_dir / extra, dst_dir / extra)
    for path in sorted((src_dir / "weights").glob("*.safetensors")):
        save_compact(load_weights(path), keep, dst_dir / "weights" / path.name)
    size = sum(p.stat().st_size for p in (dst_dir / "weights").glob("*.safetensors")) / 2**30
    (dst_dir / "kept_ids.json").write_text(json.dumps({"n_kept": len(keep)}), encoding="utf-8")
    print(f"{name}: giữ {len(keep)} dòng từ vựng | {size:.2f} GB", flush=True)
