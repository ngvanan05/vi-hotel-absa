"""Model lai review + mệnh đề (config `hybrid: true`, gọi từ src.train.run).

Một encoder học cùng lúc hai loại đơn vị, cùng một ý nghĩa nhãn ("đoạn văn này có ≥ 1 lời khen/chê về khía cạnh k"):
- đơn vị review: review gốc + dữ liệu thêm (cfg["extra"], câu viết lại theo fold của câu gốc, câu tổng hợp luôn ở train),
  nhãn review, học cả cột nhac;
- đơn vị mệnh đề: mệnh đề của review gốc (src/clause.py), nhãn từ đoạn bằng chứng, che cột nhac và ô không định vị được.
Suy luận mỗi review cho 2 đầu ra: p_rv (đọc cả review) và p_cl (max các mệnh đề); `oof.npy`/`test_probs.npy` = trung bình,
và lưu riêng `oof_rv/oof_cl/test_rv/test_cl` để dùng từng nửa trong ensemble. Early stopping theo F1 của bản trung bình.
Không in text review.
"""
import json
import math
import resource
import time

import numpy as np
import torch
from safetensors.torch import save_file
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup

from .clause import _SPLIT, build_units, clause_targets, encode_units, review_max
from .constants import COLS, DATA_DIR, SEED
from .data import labels
from .evaluate import score_oof, to_binary
from .models.transformer import AbsaModel, load_tokenizer


def build(cfg, df, fold, extra, extra_fold, test_texts, tok):
    texts = df["text"].tolist()
    n = len(df)
    # mệnh đề của review gốc
    c_units, c_owner, ranges = build_units(texts, cfg.get("clause_min_words", 3), _SPLIT)
    yc, wc, trainable, stats = clause_targets(df, ranges, c_owner, DATA_DIR / cfg.get("evidence", "du_lieu_them_bang_chung.csv"))
    print(f"Lai — mệnh đề: {stats}", flush=True)
    # đơn vị review gốc
    yr = labels(df).astype(np.float32)
    units = texts + c_units
    owner = np.concatenate([np.arange(n), c_owner])           # review gốc sở hữu đơn vị (−1: dữ liệu thêm)
    kind = np.concatenate([np.zeros(n, int), np.ones(len(c_units), int)])
    ufold = np.concatenate([fold, fold[c_owner]])
    ok = np.concatenate([np.ones(n, bool), trainable[c_owner]])  # mệnh đề của review không có bằng chứng: không train
    y = np.concatenate([yr, yc])
    w = np.concatenate([np.ones_like(yr), wc])
    if extra is not None:
        ye = labels(extra).astype(np.float32)
        units += extra["text"].tolist()
        owner = np.concatenate([owner, np.full(len(extra), -1)])
        kind = np.concatenate([kind, np.zeros(len(extra), int)])
        ufold = np.concatenate([ufold, extra_fold])               # −1 = câu tổng hợp: ở train của mọi fold
        ok = np.concatenate([ok, np.ones(len(extra), bool)])
        y, w = np.concatenate([y, ye]), np.concatenate([w, np.ones_like(ye)])
    ids = encode_units(tok, units, owner, texts, {**cfg, "clause_context": False})
    t_c, t_owner, _ = build_units(test_texts, cfg.get("clause_min_words", 3), _SPLIT)
    test_ids = encode_units(tok, list(test_texts) + t_c, None, test_texts, {**cfg, "clause_context": False})
    t_kind = np.concatenate([np.zeros(len(test_texts), int), np.ones(len(t_c), int)])
    t_own = np.concatenate([np.arange(len(test_texts)), t_owner])
    print(f"Lai — đơn vị train: {int((kind == 0).sum())} review (gồm dữ liệu thêm) + {int((kind == 1).sum())} mệnh đề; "
          f"test: {len(test_texts)} review + {len(t_c)} mệnh đề", flush=True)
    return dict(ids=ids, owner=owner, kind=kind, ufold=ufold, ok=ok, y=y, w=w,
                test_ids=test_ids, t_kind=t_kind, t_own=t_own, n_test=len(test_texts))


def split_preds(probs, kind, own, n):
    """→ (p_rv, p_cl, p_avg) mức review từ xác suất đơn vị."""
    p_rv = np.zeros((n, len(COLS)), np.float32)
    p_rv[own[kind == 0]] = probs[kind == 0]
    p_cl = review_max(probs[kind == 1], own[kind == 1], n)
    return p_rv, p_cl, (p_rv + p_cl) / 2


def train_fold(cfg, fold_id, df, d, tok, run_dir, device):
    from .train import amp_setup, collate, length_batches, predict_ids, set_seed

    set_seed(cfg.get("seed", SEED) + fold_id)
    full = fold_id < 0
    tr = np.where((d["ufold"] != fold_id) & d["ok"])[0] if not full else np.where(d["ok"])[0]
    rev_va = np.array([], int) if full else np.where(d["ufold"][: len(df)] == fold_id)[0]
    va = np.where((d["owner"] >= 0) & np.isin(d["owner"], rev_va))[0]
    remap = np.full(len(df), -1)
    remap[rev_va] = np.arange(len(rev_va))
    ids, y, w = d["ids"], d["y"], d["w"]
    lengths = np.array([len(x) for x in ids])
    pos, tot = (y[tr] * w[tr]).sum(0), w[tr].sum(0)
    pos_weight = torch.tensor(np.where(pos > 0, np.sqrt((tot - pos).clip(min=0) / pos.clip(min=1)), 1.0), device=device, dtype=torch.float32)

    model = AbsaModel(cfg["backbone"], cfg["head"], vocab_size=len(tok), dropout=cfg["dropout"], n_out=len(COLS)).to(device)
    steps = int(np.ceil(len(tr) / cfg["batch_size"] / cfg["grad_accum"])) * cfg["epochs"]
    opt = AdamW(model.param_groups(cfg["lr_encoder"], cfg["lr_head"], cfg["weight_decay"], cfg.get("llrd", 1.0)))
    sched = get_linear_schedule_with_warmup(opt, int(steps * cfg["warmup"]), steps)
    dtype, scaler = amp_setup(device)
    rng = np.random.default_rng(cfg.get("seed", SEED) + fold_id)
    va_df = df.iloc[rev_va].reset_index(drop=True)

    def predict_va(dt):
        pr = predict_ids(model, tok, [ids[j] for j in va], device, cfg["batch_size"] * 2, dt)
        return split_preds(pr, d["kind"][va], remap[d["owner"][va]], len(rev_va))

    best, best_state, stale, rows, best_epoch, n_bad = -1.0, None, 0, [], 0, 0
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
            target, weight = torch.from_numpy(y[idx]).to(device), torch.from_numpy(w[idx]).to(device)
            with torch.amp.autocast("cuda", dtype=dtype, enabled=dtype is not None):
                logits = model(input_ids, mask)
            bce = torch.nn.functional.binary_cross_entropy_with_logits(logits.float(), target, pos_weight=pos_weight, reduction="none")
            loss = (bce * weight).sum() / weight.sum().clamp(min=1) / cfg["grad_accum"]
            (scaler.scale(loss) if scaler else loss).backward()
            if math.isfinite(loss.item()):
                loss_sum += loss.item() * cfg["grad_accum"]
            else:
                n_bad += 1
                if n_bad > 20:
                    raise RuntimeError(f"fold {fold_id}: loss không hữu hạn ở {n_bad} batch")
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
        secs = time.time() - t0
        if full:
            rows.append({"fold": fold_id, "epoch": epoch + 1, "loss": round(loss_sum / len(batches), 4), "absa_f1": float("nan"), "seconds": round(secs, 1)})
            print(f"toàn bộ dữ liệu, epoch {epoch + 1}: loss {rows[-1]['loss']:.4f} | {secs:.0f}s", flush=True)
            best_epoch, best_state = epoch + 1, {k: v.detach().cpu().clone().contiguous() for k, v in model.trainable_state().items()}
            continue
        p_rv, p_cl, p_avg = predict_va(dtype)
        f = {k: score_oof(va_df, to_binary(p), n_boot=1)["ABSA_F1"] for k, p in (("rv", p_rv), ("cl", p_cl), ("avg", p_avg))}
        rows.append({"fold": fold_id, "epoch": epoch + 1, "loss": round(loss_sum / len(batches), 4), "absa_f1": round(f["avg"], 4), "seconds": round(secs, 1)})
        print(f"fold {fold_id} epoch {epoch + 1}: loss {rows[-1]['loss']:.4f} | F1 TB {f['avg']:.4f} (review {f['rv']:.4f}, mệnh đề {f['cl']:.4f}) | {secs:.0f}s", flush=True)
        if f["avg"] > best:
            best, stale, best_epoch = f["avg"], 0, epoch + 1
            best_state = {k: v.detach().cpu().clone().contiguous() for k, v in model.trainable_state().items()}
        else:
            stale += 1
            if stale >= cfg["patience"]:
                print(f"fold {fold_id}: dừng sớm ở epoch {epoch + 1}", flush=True)
                break

    model.load_state_dict(best_state)
    empty = np.zeros((0, len(COLS)), np.float32)
    o_rv, o_cl, o_avg = predict_va(None) if not full else (empty, empty, empty)
    t0 = time.time()
    pt = predict_ids(model, tok, d["test_ids"], device, cfg["batch_size"] * 2, None)
    t_rv, t_cl, t_avg = split_preds(pt, d["t_kind"], d["t_own"], d["n_test"])
    infer_secs = time.time() - t0
    if cfg.get("save_weights", True):
        (run_dir / "weights").mkdir(parents=True, exist_ok=True)
        save_file(best_state, run_dir / "weights" / ("full.safetensors" if full else f"fold{fold_id}.safetensors"))
    info = {"fold": fold_id, "best_f1": best, "best_epoch": best_epoch, "train_seconds": sum(r["seconds"] for r in rows),
            "test_infer_seconds": infer_secs, "peak_vram_gb": torch.cuda.max_memory_allocated() / 1024**3 if device == "cuda" else 0.0,
            "peak_ram_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2, "log": rows}
    np.savez(run_dir / f"fold{fold_id}.npz", va=rev_va, oof=o_avg, test=t_avg, oof_rv=o_rv, oof_cl=o_cl, test_rv=t_rv, test_cl=t_cl,
             extra_va=np.zeros(0, dtype=int), extra_pred=empty)
    (run_dir / f"fold{fold_id}.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"fold {fold_id}: tốt nhất {best:.4f} (epoch {best_epoch}) | {info['train_seconds'] / 60:.1f} phút | VRAM đỉnh {info['peak_vram_gb']:.2f} GB", flush=True)
    del model, opt, sched
    torch.cuda.empty_cache()
    return info


def assemble_parts(run_dir, n_train, n_test, n_folds):
    """Ghép riêng nửa review (_rv) và nửa mệnh đề (_cl) thành 2 run con dùng được trong ensemble."""
    for part in ("rv", "cl"):
        out = run_dir.parent / f"{run_dir.name}_{part}"
        out.mkdir(exist_ok=True)
        oof, test = np.zeros((n_train, len(COLS)), np.float32), np.zeros((n_test, len(COLS)), np.float32)
        for k in range(n_folds):
            z = np.load(run_dir / f"fold{k}.npz")
            oof[z["va"]] = z[f"oof_{part}"]
            test += z[f"test_{part}"] / n_folds
        np.save(out / "oof.npy", oof)
        np.save(out / "test_probs.npy", test)
        (out / "config.json").write_text(json.dumps({"name": out.name, "part_of": run_dir.name, "part": part}), encoding="utf-8")


def run_hybrid(cfg, run_dir, df, fold, test_texts, folds=None, limit=None):
    from .train import assemble, load_extra

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = load_tokenizer(cfg["backbone"], cfg.get("revision"))
    extra, extra_fold = load_extra(cfg, df, fold)
    d = build(cfg, df, fold, extra, extra_fold, test_texts, tok)
    if cfg.get("full"):
        train_fold(cfg, -1, df, d, tok, run_dir, device)
        z = np.load(run_dir / "fold-1.npz")
        np.save(run_dir / "test_probs.npy", z["test"])
        for part in ("rv", "cl"):
            out = run_dir.parent / f"{run_dir.name}_{part}"
            out.mkdir(exist_ok=True)
            np.save(out / "test_probs.npy", z[f"test_{part}"])
        print("Xong train toàn bộ dữ liệu (lai)", flush=True)
        return None
    n_folds = len(set(fold))
    for k in (sorted(set(fold)) if folds is None else folds):
        k = int(k)
        if (run_dir / f"fold{k}.json").exists() and not limit:
            print(f"fold {k}: đã có kết quả, bỏ qua", flush=True)
            continue
        train_fold(cfg, k, df, d, tok, run_dir, device)
    if all((run_dir / f"fold{k}.json").exists() for k in range(n_folds)) and not limit:
        assemble_parts(run_dir, len(df), len(test_texts), n_folds)
        return assemble(cfg, run_dir, df, len(test_texts), n_folds)
    print(f"Chưa gộp kết quả: đã có các fold trong {run_dir}")
