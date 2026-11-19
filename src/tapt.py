"""TAPT: học tiếp masked language modeling trên text train (+ câu viết lại) trước khi fine-tune.

Chỉ dùng text của train.csv và file dữ liệu thêm (dẫn xuất từ train). KHÔNG dùng text test.
Không dùng nhãn, nên text của các fold validation vẫn được dùng (học không giám sát trên input), ghi rõ trong báo cáo.

Config fine-tune dùng: backbone: "tapt:<tên>" và khối
  tapt: {base: FacebookAI/xlm-roberta-large, epochs: 4, lr: 2.0e-5, batch_size: 8, grad_accum: 2, extra: [du_lieu_them.csv]}
Checkpoint lưu ở RUNS_DIR/<tên>/model (config, tokenizer, weights). Bản nộp chỉ cần config + tokenizer của thư mục này
(weights encoder đã nằm trong weights fine-tune).
"""
import json
import math
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer, DataCollatorForLanguageModeling, get_linear_schedule_with_warmup

from .constants import DATA_DIR, RUNS_DIR
from .data import load_train
from .preprocess import normalize

PLACEHOLDERS = ["[ten]", "[so]", "[email]", "[url]"]


def tapt_dir(backbone):
    return RUNS_DIR / backbone.removeprefix("tapt:") / "model"


def ensure_tapt(cfg, device="cuda"):
    """Tạo checkpoint TAPT nếu chưa có. Trả về đường dẫn thư mục model."""
    out = tapt_dir(cfg["backbone"])
    if (out / "config.json").exists() and any(out.glob("*.safetensors")):
        print(f"TAPT: đã có {out}", flush=True)
        return out
    t = cfg["tapt"]
    from .train import set_seed  # tránh import vòng

    set_seed(t.get("seed", 42))
    texts = load_train()["text"].tolist()
    for name in t.get("extra", []):
        texts += pd.read_csv(DATA_DIR / name)["text"].tolist()
    texts = [normalize(x) for x in texts]
    tok = AutoTokenizer.from_pretrained(t["base"])
    tok.add_tokens(PLACEHOLDERS, special_tokens=True)
    enc = tok(texts, truncation=True, max_length=t.get("max_len", 256), padding=False)["input_ids"]
    model = AutoModelForMaskedLM.from_pretrained(t["base"], dtype=torch.float32)
    model.resize_token_embeddings(len(tok))
    # T4 16 GB: XLM-R large + Adam đầy đủ bị hết bộ nhớ (bảng từ vựng 250k chiếm ~1 GB tham số + 2 GB trạng thái Adam).
    # Đóng băng embedding từ (lm_head.decoder dùng chung trọng số nên cũng đứng yên) và bật gradient checkpointing.
    if t.get("freeze_embeddings", True):
        model.get_input_embeddings().weight.requires_grad_(False)
    if t.get("grad_checkpointing", True):
        model.gradient_checkpointing_enable()
    model.to(device).train()
    collate = DataCollatorForLanguageModeling(tok, mlm_probability=t.get("mlm_prob", 0.15))
    bs, acc, epochs = t.get("batch_size", 8), t.get("grad_accum", 2), t.get("epochs", 4)
    steps = math.ceil(len(enc) / bs / acc) * epochs
    opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=t.get("lr", 2e-5), weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    amp = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda" and not use_bf16))
    rng = np.random.default_rng(t.get("seed", 42))
    log, t0 = [], time.time()
    for ep in range(epochs):
        order = rng.permutation(len(enc))
        total, n = 0.0, 0
        for i in range(0, len(order), bs):
            batch = collate([{"input_ids": enc[j]} for j in order[i:i + bs]])
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device_type="cuda", dtype=amp, enabled=device == "cuda"):
                # chỉ tính logit ở vị trí bị che (từ vựng XLM-R 250k: tính cả câu tốn vài GB VRAM)
                hidden = model.base_model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).last_hidden_state
                sel = batch["labels"] != -100
                logits = model.lm_head(hidden[sel])
            loss = torch.nn.functional.cross_entropy(logits.float(), batch["labels"][sel]) / acc
            scaler.scale(loss).backward()
            n += 1
            total += loss.item() * acc
            if n % acc == 0 or i + bs >= len(order):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
        log.append({"epoch": ep + 1, "mlm_loss": total / n, "seconds": round(time.time() - t0, 1)})
        print(f"TAPT epoch {ep + 1}: loss {total / n:.4f} | {time.time() - t0:.0f}s", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    # lưu phần encoder (base model) để AutoModel nạp được như backbone thường
    model.base_model.save_pretrained(out, safe_serialization=True)
    tok.save_pretrained(out)
    (out.parent / "tapt_log.json").write_text(json.dumps({"cfg": t, "n_texts": len(texts), "log": log}, indent=2), encoding="utf-8")
    del model
    torch.cuda.empty_cache()
    return out
