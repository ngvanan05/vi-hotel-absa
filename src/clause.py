"""R4: model mức mệnh đề. Bật bằng config `clause: true` (gọi từ src.train.run).

Mỗi review được tách thành mệnh đề theo dấu câu ([.!?;…,] và xuống dòng, không tách số kiểu "500.000" hay "1,5"); mệnh đề
ngắn hơn `clause_min_words` từ nhập vào mệnh đề trước. Nhãn khen/chê của mệnh đề lấy từ đoạn bằng chứng S2
(data/du_lieu_them_bang_chung.csv, có vị trí ký tự `bat_dau`): cụm thuộc mệnh đề chồng lên nó nhiều nhất, cộng mọi mệnh
đề chứa ≥ 30% cụm. Suy luận: dự đoán từng mệnh đề rồi lấy max theo review → oof.npy / test_probs.npy (n, 21) như mọi run.

Mặt nạ loss (chỉ phần train của fold; validation luôn chấm ở mức review, nhãn gốc):
- cột nhac: không học (nhãn mức mệnh đề không biết nhắc trung tính); xuất nhac = max(khen, chê) của mệnh đề;
- ô dương của review mà không định vị được cụm nào: bỏ ô đó ở mọi mệnh đề của review;
- review có nhãn dương nhưng không có trong bộ bằng chứng (11 id nhận dạng): không vào train.

`clause_context: true`: input = (mệnh đề, cả review) dạng cặp câu, để model thấy ngữ cảnh mà vẫn phải chỉ ra mệnh đề nào.
Dữ liệu thêm (câu viết lại) không có bằng chứng nên không dùng. Không in text review.
"""
import json
import math
import re
import time

import numpy as np
import pandas as pd
import torch
from safetensors.torch import save_file
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup

from .constants import COLS, DATA_DIR, MAIN_LABELS, SEED
from .data import labels
from .evaluate import score_oof, to_binary
from .models.transformer import AbsaModel, load_tokenizer
from .preprocess import normalize, word_segment

_SPLIT = re.compile(r"(?:[!?;\n…]|[.,](?!\d)|(?<!\d)[.,])+")
# clause_split: sentence — chỉ cắt ở dấu kết câu (không cắt ở dấu phẩy): đơn vị dài hơn, nhiều ngữ cảnh hơn
_SPLIT_SENT = re.compile(r"(?:[!?;\n…]|\.(?!\d)|(?<!\d)\.)+")


def clause_ranges(text, min_words=3, pattern=_SPLIT):
    """Danh sách [đầu, cuối) ký tự của các mệnh đề, phủ toàn bộ text."""
    cuts, start = [], 0
    for m in pattern.finditer(text):
        if text[start : m.end()].strip():
            cuts.append([start, m.end()])
        start = m.end()
    if text[start:].strip():
        cuts.append([start, len(text)])
    if not cuts:
        return [[0, len(text)]]
    out = []
    for a, b in cuts:
        if out and len(text[a:b].split()) < min_words:
            out[-1][1] = b
        else:
            out.append([a, b])
    if len(out) > 1 and len(text[out[0][0] : out[0][1]].split()) < min_words:
        out[1][0] = out[0][0]
        out.pop(0)
    out[-1][1] = len(text)
    return out


def build_units(texts, min_words, pattern=_SPLIT):
    """→ (chuỗi mệnh đề, review_of (n_units,), ranges theo review)."""
    units, owner, ranges = [], [], []
    for i, t in enumerate(texts):
        rg = clause_ranges(t, min_words, pattern)
        ranges.append(rg)
        units += [t[a:b] for a, b in rg]
        owner += [i] * len(rg)
    return units, np.array(owner), ranges


def clause_targets(df, ranges, owner, evidence_path):
    """Nhãn (n_units, 21) và trọng số loss (n_units, 21) mức mệnh đề, cùng mặt nạ review được train."""
    y_rev = labels(df)
    first = np.searchsorted(owner, np.arange(len(df)))
    n = len(owner)
    y = np.zeros((n, len(COLS)), dtype=np.float32)
    w = np.ones((n, len(COLS)), dtype=np.float32)
    w[:, 0::3] = 0  # cột nhac
    ev = pd.read_csv(evidence_path)
    row_of = {i: k for k, i in enumerate(df["id"])}
    located = np.zeros((len(df), len(COLS)), dtype=bool)
    has_ev = np.zeros(len(df), dtype=bool)
    texts = df["text"].tolist()
    for r in ev.itertuples(index=False):
        k = row_of.get(r.id)
        if k is None:
            continue
        has_ev[k] = True
        j = COLS.index(f"{r.khia_canh}_{r.loai}")
        if y_rev[k, j] != 1:  # cụm cho ô mà nhãn gốc bằng 0 (không nên xảy ra): bỏ qua, nhãn của người gán là chuẩn
            continue
        s = str(r.trich)
        a = int(r.bat_dau)
        if texts[k][a : a + len(s)] != s:
            a = texts[k].find(s)
            if a < 0:
                continue
        b = a + len(s)
        ov = np.array([max(0, min(b, cb) - max(a, ca)) for ca, cb in ranges[k]])
        if ov.max() <= 0:
            continue
        hit = (ov >= 0.3 * len(s)) | (ov == ov.max())
        y[first[k] + np.where(hit)[0], j] = 1
        located[k, j] = True
    main = [COLS.index(c) for c in MAIN_LABELS]
    for k in range(len(df)):
        sl = slice(first[k], first[k] + len(ranges[k]))
        for j in main:
            if y_rev[k, j] == 1 and not located[k, j]:
                w[sl, j] = 0
    y[:, 0::3] = np.maximum(y[:, 1::3], y[:, 2::3])
    trainable = has_ev | (y_rev[:, [COLS.index(c) for c in MAIN_LABELS]].sum(1) == 0)
    stats = {
        "mệnh_đề": n, "TB_mệnh_đề/review": round(n / len(df), 2),
        "ô_dương_định_vị": f"{int(located[:, main].sum())}/{int(y_rev[:, main].sum())}",
        "review_không_train": int((~trainable).sum()),
    }
    return y, w, trainable, stats


def encode_units(tok, units, owner, texts, cfg):
    seg = cfg.get("segment", False)
    u = [normalize(t) for t in units]
    if seg:
        u = [word_segment(t) for t in u]
    if not cfg.get("clause_context"):
        return tok(u, truncation=True, max_length=cfg["max_len"], padding=False)["input_ids"]
    ctx = [normalize(t) for t in texts]
    if seg:
        ctx = [word_segment(t) for t in ctx]
    return tok(u, [ctx[i] for i in owner], truncation="longest_first", max_length=cfg["max_len"], padding=False)["input_ids"]


def review_max(probs, owner, n_reviews):
    """Gộp max xác suất mệnh đề theo review; nhac = max(khen, chê)."""
    out = np.zeros((n_reviews, probs.shape[1]), dtype=np.float32)
    np.maximum.at(out, owner, probs)
    out[:, 0::3] = np.maximum(out[:, 1::3], out[:, 2::3])
    return out


def train_fold(cfg, fold_id, df, fold, tok, data, run_dir, device):
    from .train import amp_setup, collate, length_batches, predict_ids, set_seed

    set_seed(cfg.get("seed", SEED) + fold_id)
    ids, owner, y, w, trainable, test_ids, test_owner, n_test = data
    rev_tr = np.where((fold != fold_id) & trainable)[0]
    rev_va = np.where(fold == fold_id)[0]
    # đơn vị owner >= len(df) là câu tổng hợp (clause_extra): luôn ở phần train của mọi fold
    tr = np.where(np.isin(owner, rev_tr) | (owner >= len(df)))[0]
    va = np.where(np.isin(owner, rev_va))[0]
    lengths = np.array([len(x) for x in ids])

    yt, wt = y[tr], w[tr]
    pos = (yt * wt).sum(0)
    tot = wt.sum(0)
    pw = np.where(pos > 0, np.sqrt((tot - pos).clip(min=0) / pos.clip(min=1)), 1.0)
    pos_weight = torch.tensor(pw, device=device, dtype=torch.float32)

    model = AbsaModel(cfg["backbone"], cfg["head"], vocab_size=len(tok), dropout=cfg["dropout"], n_out=len(COLS)).to(device)
    steps = int(np.ceil(len(tr) / cfg["batch_size"] / cfg["grad_accum"])) * cfg["epochs"]
    opt = AdamW(model.param_groups(cfg["lr_encoder"], cfg["lr_head"], cfg["weight_decay"], cfg.get("llrd", 1.0)))
    sched = get_linear_schedule_with_warmup(opt, int(steps * cfg["warmup"]), steps)
    dtype, scaler = amp_setup(device)
    rng = np.random.default_rng(cfg.get("seed", SEED) + fold_id)
    va_df = df.iloc[rev_va].reset_index(drop=True)
    remap = np.full(len(df), -1)
    remap[rev_va] = np.arange(len(rev_va))
    va_owner = remap[owner[va]]

    best, best_state, best_probs, stale, rows, best_epoch = -1.0, None, None, 0, [], 0
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for epoch in range(cfg["epochs"]):
        t0 = time.time()
        model.train()
        loss_sum = 0.0
        batches = length_batches(lengths[tr], cfg["batch_size"], rng)
        opt.zero_grad(set_to_none=True)
        for b, rel in enumerate(batches):
            idx = tr[rel]
            input_ids, mask = collate(tok, [ids[j] for j in idx], device)
            target = torch.from_numpy(y[idx]).to(device)
            weight = torch.from_numpy(w[idx]).to(device)
            with torch.amp.autocast("cuda", dtype=dtype, enabled=dtype is not None):
                logits = model(input_ids, mask)
            bce = torch.nn.functional.binary_cross_entropy_with_logits(logits.float(), target, pos_weight=pos_weight, reduction="none")
            loss = (bce * weight).sum() / weight.sum().clamp(min=1) / cfg["grad_accum"]
            (scaler.scale(loss) if scaler else loss).backward()
            if math.isfinite(loss.item()):
                loss_sum += loss.item() * cfg["grad_accum"]
            if (b + 1) % cfg["grad_accum"] == 0 or b + 1 == len(batches):
                if scaler:
                    scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if scaler:
                    scaler.step(opt)
                    scaler.update()
                else:
                    opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
        if not len(rev_va):  # train toàn bộ dữ liệu (full): số epoch cố định, giữ trọng số epoch cuối
            secs = time.time() - t0
            rows.append({"fold": fold_id, "epoch": epoch + 1, "loss": round(loss_sum / len(batches), 4), "absa_f1": float("nan"), "seconds": round(secs, 1)})
            print(f"toàn bộ dữ liệu, epoch {epoch + 1}: loss {rows[-1]['loss']:.4f} | {secs:.0f}s", flush=True)
            best_epoch = epoch + 1
            best_state = {k: v.detach().cpu().clone().contiguous() for k, v in model.trainable_state().items()}
            continue
        probs = review_max(predict_ids(model, tok, [ids[j] for j in va], device, cfg["batch_size"] * 2, dtype), va_owner, len(rev_va))
        f1 = score_oof(va_df, to_binary(probs), n_boot=1)["ABSA_F1"]
        secs = time.time() - t0
        rows.append({"fold": fold_id, "epoch": epoch + 1, "loss": round(loss_sum / len(batches), 4), "absa_f1": round(f1, 4), "seconds": round(secs, 1)})
        print(f"fold {fold_id} epoch {epoch + 1}: loss {rows[-1]['loss']:.4f} | ABSA-F1 {f1:.4f} | {secs:.0f}s", flush=True)
        if f1 > best:
            best, stale, best_epoch = f1, 0, epoch + 1
            best_state = {k: v.detach().cpu().clone().contiguous() for k, v in model.trainable_state().items()}
        else:
            stale += 1
            if stale >= cfg["patience"]:
                print(f"fold {fold_id}: dừng sớm ở epoch {epoch + 1}", flush=True)
                break

    model.load_state_dict(best_state)
    best_probs = (review_max(predict_ids(model, tok, [ids[j] for j in va], device, cfg["batch_size"] * 2, None), va_owner, len(rev_va))
                  if len(rev_va) else np.zeros((0, len(COLS)), dtype=np.float32))
    t0 = time.time()
    test_probs = review_max(predict_ids(model, tok, test_ids, device, cfg["batch_size"] * 2, None), test_owner, n_test)
    infer_secs = time.time() - t0
    if cfg.get("save_weights", True):
        (run_dir / "weights").mkdir(parents=True, exist_ok=True)
        save_file(best_state, run_dir / "weights" / f"fold{fold_id}.safetensors")
    import resource

    info = {
        "fold": fold_id, "best_f1": best, "best_epoch": best_epoch,
        "train_seconds": sum(r["seconds"] for r in rows), "test_infer_seconds": infer_secs,
        "peak_vram_gb": torch.cuda.max_memory_allocated() / 1024**3 if device == "cuda" else 0.0,
        "peak_ram_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2,
        "log": rows,
    }
    np.savez(run_dir / f"fold{fold_id}.npz", va=rev_va, oof=best_probs, test=test_probs,
             extra_va=np.zeros(0, dtype=int), extra_pred=np.zeros((0, len(COLS)), dtype=np.float32))
    (run_dir / f"fold{fold_id}.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"fold {fold_id}: tốt nhất {best:.4f} (epoch {best_epoch}) | {info['train_seconds'] / 60:.1f} phút | "
          f"VRAM đỉnh {info['peak_vram_gb']:.2f} GB", flush=True)
    del model, opt, sched
    torch.cuda.empty_cache()
    return info


def run_clause(cfg, run_dir, df, fold, test_texts, folds=None, limit=None):
    from .train import assemble

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = load_tokenizer(cfg["backbone"], cfg.get("revision"))
    mw = cfg.get("clause_min_words", 3)
    pat = _SPLIT_SENT if cfg.get("clause_split") == "sentence" else _SPLIT
    units, owner, ranges = build_units(df["text"].tolist(), mw, pat)
    y, w, trainable, stats = clause_targets(df, ranges, owner, DATA_DIR / cfg.get("evidence", "du_lieu_them_bang_chung.csv"))
    print(f"R4 mệnh đề: {stats}", flush=True)
    if cfg.get("clause_extra"):
        # câu tổng hợp (sinh từ mô tả nhãn, không từ review; docs/prompt_tong_hop.md): mỗi câu = 1 đơn vị mang nhãn của
        # chính nó, không tách mệnh đề (không có đoạn bằng chứng). Cột nhac vẫn không học.
        names = cfg["clause_extra"] if isinstance(cfg["clause_extra"], list) else [cfg["clause_extra"]]
        ex = pd.concat([pd.read_csv(DATA_DIR / n) for n in names], ignore_index=True)
        ye = ex[COLS].to_numpy(np.float32)
        we = np.ones_like(ye)
        we[:, 0::3] = 0
        units = units + ex["text"].tolist()
        owner = np.concatenate([owner, len(df) + np.arange(len(ex))])
        y, w = np.concatenate([y, ye]), np.concatenate([w, we])
        print(f"R4 câu tổng hợp: {len(ex)} đơn vị từ {names}", flush=True)
    ids = encode_units(tok, units, owner, df["text"].tolist(), cfg)
    t_units, t_owner, _ = build_units(test_texts, mw, pat)
    test_ids = encode_units(tok, t_units, t_owner, test_texts, cfg)
    print(f"R4 test: {len(t_units)} mệnh đề", flush=True)
    data = (ids, owner, y, w, trainable, test_ids, t_owner, len(test_texts))

    if cfg.get("full"):
        # 1 model trên toàn bộ train (fold "-1" = không có validation), số epoch cố định = trung vị best epoch 5 fold
        train_fold(cfg, -1, df, np.zeros_like(fold), tok, data, run_dir, device)
        np.save(run_dir / "test_probs.npy", np.load(run_dir / "fold-1.npz")["test"])
        wf = run_dir / "weights" / "fold-1.safetensors"
        if wf.exists():
            wf.rename(run_dir / "weights" / "full.safetensors")
        print("Xong train toàn bộ dữ liệu (R4)", flush=True)
        return None
    n_folds = len(set(fold))
    for k in (sorted(set(fold)) if folds is None else folds):
        k = int(k)
        if (run_dir / f"fold{k}.json").exists() and not limit:
            print(f"fold {k}: đã có kết quả, bỏ qua", flush=True)
            continue
        train_fold(cfg, k, df, fold, tok, data, run_dir, device)
    if all((run_dir / f"fold{k}.json").exists() for k in range(n_folds)) and not limit:
        return assemble(cfg, run_dir, df, len(test_texts), n_folds)
    print(f"Chưa gộp kết quả: đã có các fold trong {run_dir}")
