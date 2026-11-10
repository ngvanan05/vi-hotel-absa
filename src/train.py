"""Train Transformer theo fold, lưu từng fold để chạy tiếp được khi phiên bị ngắt.

Không in text của train hay test ra màn hình hoặc file.
"""
import csv
import json
import platform
import random
import resource
import time

import numpy as np
import torch
import transformers
from safetensors.torch import save_file
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup

from .constants import ASPECTS, COLS, EXPERIMENTS_CSV, RUNS_DIR, SEED, TRAIN_CSV, check_runs_dir
from .data import labels, load_folds, load_test, load_train
from .evaluate import score_oof, shifted_scores, to_binary, weak_labels
from .models.transformer import AbsaModel, load_tokenizer
from .preprocess import normalize, word_segment

FIELDS = ["run_name", "config", "cv_absa_f1", "ci_low", "ci_high", "f1_khen", "f1_che", "weak_labels", "train_time", "note"]


_IDS_CACHE = {}


class AsymmetricLoss(torch.nn.Module):
    """ASL (Ridnik và cộng sự, 2021): giảm nhẹ mẫu âm dễ, cắt xác suất âm nhỏ."""

    def __init__(self, gamma_neg=4.0, gamma_pos=0.0, clip=0.05, eps=1e-8):
        super().__init__()
        self.gamma_neg, self.gamma_pos, self.clip, self.eps = gamma_neg, gamma_pos, clip, eps

    def forward(self, logits, target):
        p = torch.sigmoid(logits)
        p_neg = (p - self.clip).clamp(min=0) if self.clip else p
        loss_pos = target * torch.log(p.clamp(min=self.eps)) * (1 - p) ** self.gamma_pos
        loss_neg = (1 - target) * torch.log((1 - p_neg).clamp(min=self.eps)) * p_neg ** self.gamma_neg
        return -(loss_pos + loss_neg).sum(1).mean()


class Ema:
    """Trung bình động trọng số; đánh giá và lưu bằng trọng số EMA."""

    def __init__(self, model, decay):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items() if v.dtype.is_floating_point}

    @torch.no_grad()
    def update(self, model):
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1 - self.decay)

    def swap_in(self, model):
        backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict({**backup, **self.shadow})
        return backup


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    transformers.set_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def encode(tok, texts, max_len, segment=False):
    texts = [normalize(t) for t in texts]
    if segment:
        texts = [word_segment(t) for t in texts]
    return tok(texts, truncation=True, max_length=max_len, padding=False)["input_ids"]


# Dạng câu hỏi theo khía cạnh: câu hỏi lấy từ phạm vi khía cạnh trong đề, không lấy từ dữ liệu
QUERIES = {
    "nhan_vien": "nhân viên: thái độ, phục vụ, lễ tân, nhận trả phòng, dịch vụ",
    "sach_se": "sạch sẽ: vệ sinh phòng, phòng tắm, ga gối, mùi, côn trùng",
    "vi_tri": "vị trí: khoảng cách tới biển, trung tâm, đi lại, khu vực xung quanh, tiếng ồn bên ngoài",
    "phong": "phòng: kích thước, nội thất, giường, phòng tắm, thiết bị trong phòng, view, cách âm",
    "gia_tri": "giá trị: giá cả, đáng tiền, phụ thu",
    "an_uong": "ăn uống: bữa sáng, nhà hàng, đồ ăn, đồ uống",
    "tien_nghi": "tiện nghi khách sạn: hồ bơi, spa, gym, khuôn viên, wifi, bãi đỗ xe, thang máy, sảnh, đưa đón",
}


def n_units(cfg):
    """Số đơn vị đầu vào trên mỗi review: 7 cặp (khía cạnh, review) ở dạng câu hỏi, 1 nếu thường."""
    return len(ASPECTS) if cfg.get("query") else 1


def n_out(cfg):
    return 3 if cfg.get("query") else len(COLS)


def encode_units(tok, texts, cfg):
    """Danh sách input_ids theo thứ tự review rồi khía cạnh (i*7+k) ở dạng câu hỏi."""
    if not cfg.get("query"):
        return encode(tok, texts, cfg["max_len"], cfg.get("segment", False))
    texts = [normalize(t) for t in texts]
    queries = [normalize(QUERIES[a]) for a in ASPECTS]
    if cfg.get("segment", False):
        texts = [word_segment(t) for t in texts]
        queries = [word_segment(q) for q in queries]
    first = [q for _ in texts for q in queries]
    second = [t for t in texts for _ in queries]
    return tok(first, second, truncation="only_second", max_length=cfg["max_len"], padding=False)["input_ids"]


def to_cols(probs, cfg):
    """(n*7, 3) → (n, 21) ở dạng câu hỏi; giữ nguyên nếu thường. Thứ tự khớp COLS."""
    return probs.reshape(-1, len(COLS)) if cfg.get("query") else probs


def unit_index(rows, cfg):
    k = n_units(cfg)
    return (np.asarray(rows)[:, None] * k + np.arange(k)).ravel()


def collate(tok, ids, device):
    batch = tok.pad({"input_ids": ids}, padding=True, return_tensors="pt")
    return batch["input_ids"].to(device), batch["attention_mask"].to(device)


def length_batches(lengths, batch_size, rng):
    """Xáo trộn rồi gom theo độ dài để giảm padding (group_by_length)."""
    order = rng.permutation(len(lengths))
    chunks = [order[i : i + batch_size * 50] for i in range(0, len(order), batch_size * 50)]
    batches = []
    for c in chunks:
        c = c[np.argsort(-lengths[c], kind="stable")]
        batches += [c[i : i + batch_size] for i in range(0, len(c), batch_size)]
    rng.shuffle(batches)
    return batches


def amp_setup(device):
    if device != "cuda":
        return None, None
    if torch.cuda.is_bf16_supported(including_emulation=False):
        return torch.bfloat16, None
    return torch.float16, torch.amp.GradScaler("cuda")


@torch.no_grad()
def predict_ids(model, tok, ids, device, batch_size, dtype, n_cols=len(COLS)):
    model.eval()
    order = np.argsort([-len(x) for x in ids], kind="stable")
    probs = np.zeros((len(ids), n_cols), dtype=np.float32)
    for i in range(0, len(ids), batch_size):
        idx = order[i : i + batch_size]
        input_ids, mask = collate(tok, [ids[j] for j in idx], device)
        with torch.amp.autocast("cuda", dtype=dtype, enabled=dtype is not None):
            logits = model(input_ids, mask)
        probs[idx] = torch.sigmoid(logits.float()).cpu().numpy()
    return probs


def train_fold(cfg, fold_id, df, fold, test_ids, tok, run_dir, device):
    set_seed(cfg.get("seed", SEED) + fold_id)
    tr, va = np.where(fold != fold_id)[0], np.where(fold == fold_id)[0]
    y = labels(df).astype(np.float32).reshape(len(df) * n_units(cfg), -1)  # dạng câu hỏi: (n*7, 3)
    key = (cfg["backbone"], cfg["max_len"], cfg.get("segment", False), len(df), bool(cfg.get("query")))
    if key not in _IDS_CACHE:
        _IDS_CACHE[key] = encode_units(tok, df["text"].tolist(), cfg)
    ids = _IDS_CACHE[key]
    lengths = np.array([len(x) for x in ids])
    tr_rows, va_rows = tr, va
    tr, va = unit_index(tr_rows, cfg), unit_index(va_rows, cfg)

    pos = y[tr].sum(0).clip(min=1)
    pw = np.sqrt((len(tr) - pos) / pos)
    che = [2] if cfg.get("query") else [j for j, c in enumerate(COLS) if c.endswith("_che")]
    pw[che] *= cfg.get("che_pos_weight_scale", 1.0)
    pos_weight = torch.tensor(pw, device=device, dtype=torch.float32)
    if cfg.get("loss", "bce") == "asl":
        criterion = AsymmetricLoss(cfg.get("asl_gamma_neg", 4.0), cfg.get("asl_gamma_pos", 0.0), cfg.get("asl_clip", 0.05))
    else:
        criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    model = AbsaModel(cfg["backbone"], cfg["head"], vocab_size=len(tok), dropout=cfg["dropout"], n_out=n_out(cfg)).to(device)
    steps_per_epoch = int(np.ceil(len(tr) / cfg["batch_size"] / cfg["grad_accum"]))
    total = steps_per_epoch * cfg["epochs"]
    opt = AdamW(model.param_groups(cfg["lr_encoder"], cfg["lr_head"], cfg["weight_decay"], cfg.get("llrd", 1.0)))
    ema = Ema(model, cfg["ema"]) if cfg.get("ema") else None
    sched = get_linear_schedule_with_warmup(opt, int(total * cfg["warmup"]), total)
    dtype, scaler = amp_setup(device)
    rng = np.random.default_rng(cfg.get("seed", SEED) + fold_id)

    best, best_state, best_probs, stale, rows = -1.0, None, None, 0, []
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
            with torch.amp.autocast("cuda", dtype=dtype, enabled=dtype is not None):
                logits = model(input_ids, mask)
            loss = criterion(logits.float(), target) / cfg["grad_accum"]
            (scaler.scale(loss) if scaler else loss).backward()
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
                if ema:
                    ema.update(model)
        backup = ema.swap_in(model) if ema else None
        probs = to_cols(predict_ids(model, tok, [ids[j] for j in va], device, cfg["batch_size"] * 2, dtype, n_out(cfg)), cfg)
        va_df = df.iloc[va_rows].reset_index(drop=True)
        f1 = score_oof(va_df, to_binary(probs), n_boot=1)["ABSA_F1"]
        secs = time.time() - t0
        rows.append({"fold": fold_id, "epoch": epoch + 1, "loss": round(loss_sum / len(batches), 4), "absa_f1": round(f1, 4), "seconds": round(secs, 1)})
        print(f"fold {fold_id} epoch {epoch + 1}: loss {rows[-1]['loss']:.4f} | ABSA-F1 {f1:.4f} | {secs:.0f}s", flush=True)
        improved = f1 > best
        if improved:
            best, best_probs, stale = f1, probs, 0
            best_state = {k: v.detach().cpu().clone().contiguous() for k, v in model.state_dict().items()}
        if backup is not None:
            model.load_state_dict(backup)  # trả lại trọng số đang train sau khi đánh giá bằng EMA
        if not improved:
            stale += 1
            if stale >= cfg["patience"]:
                print(f"fold {fold_id}: dừng sớm ở epoch {epoch + 1}", flush=True)
                break

    model.load_state_dict(best_state)
    t0 = time.time()
    # float32 để máy khác chạy lại vẫn ra cùng nhãn (AMP khác nhau giữa các GPU)
    test_probs = to_cols(predict_ids(model, tok, test_ids, device, cfg["batch_size"] * 2, None, n_out(cfg)), cfg)
    infer_secs = time.time() - t0
    if cfg.get("save_weights", True):  # thí nghiệm thăm dò có thể tắt để tiết kiệm dung lượng output
        (run_dir / "weights").mkdir(parents=True, exist_ok=True)
        save_file(best_state, run_dir / "weights" / f"fold{fold_id}.safetensors")

    info = {
        "fold": fold_id, "best_f1": best, "best_epoch": max(rows, key=lambda r: r["absa_f1"])["epoch"],
        "train_seconds": sum(r["seconds"] for r in rows), "test_infer_seconds": infer_secs,
        "peak_vram_gb": torch.cuda.max_memory_allocated() / 1024**3 if device == "cuda" else 0.0,
        "peak_ram_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2,
        "log": rows,
    }
    np.savez(run_dir / f"fold{fold_id}.npz", va=va_rows, oof=best_probs, test=test_probs)
    (run_dir / f"fold{fold_id}.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"fold {fold_id}: tốt nhất {best:.4f} (epoch {info['best_epoch']}) | {info['train_seconds'] / 60:.1f} phút | "
          f"VRAM đỉnh {info['peak_vram_gb']:.2f} GB | RAM đỉnh {info['peak_ram_gb']:.2f} GB", flush=True)
    del model, opt, sched
    torch.cuda.empty_cache()
    return info


def assemble(cfg, run_dir, df, n_test, n_folds):
    """Gộp đủ các fold thành oof.npy, test_probs.npy, metrics.json và ghi experiments.csv."""
    oof = np.zeros((len(df), len(COLS)), dtype=np.float32)
    test_probs = np.zeros((n_test, len(COLS)), dtype=np.float32)
    infos = []
    for k in range(n_folds):
        d = np.load(run_dir / f"fold{k}.npz")
        oof[d["va"]] = d["oof"]
        test_probs += d["test"] / n_folds
        infos.append(json.loads((run_dir / f"fold{k}.json").read_text(encoding="utf-8")))
    np.save(run_dir / "oof.npy", oof)
    np.save(run_dir / "test_probs.npy", test_probs)

    report = score_oof(df, to_binary(oof), n_boot=1000, train_path=TRAIN_CSV)
    report["shifted"] = shifted_scores(df, to_binary(oof))
    train_time = sum(i["train_seconds"] for i in infos)
    report["fold_scores"] = [i["best_f1"] for i in infos]
    report["train_time_s"] = train_time
    report["test_infer_time_s"] = sum(i["test_infer_seconds"] for i in infos)
    report["peak_vram_gb"] = max(i["peak_vram_gb"] for i in infos)
    report["peak_ram_gb"] = max(i["peak_ram_gb"] for i in infos)
    (run_dir / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(run_dir / "train_log.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["fold", "epoch", "loss", "absa_f1", "seconds"])
        w.writeheader()
        for i in infos:
            w.writerows(i["log"])

    print(f"\nCV ABSA-F1 {report['ABSA_F1']:.4f}  CI95 [{report['ABSA_F1_CI95'][0]:.4f}, {report['ABSA_F1_CI95'][1]:.4f}]")
    print(f"Điểm fold: {np.round(report['fold_scores'], 4).tolist()} (độ lệch chuẩn {np.std(report['fold_scores']):.4f})")
    print(f"F1 khen {report['F1_theo_cuc']['khen']:.4f} | F1 chê {report['F1_theo_cuc']['che']:.4f}")
    print("CV mô phỏng ít chê hơn:", {k: round(v, 4) for k, v in report["shifted"].items()})
    print("Nhãn yếu:", weak_labels(report))
    print(f"Tổng thời gian train: {train_time / 60:.1f} phút | suy luận test: {report['test_infer_time_s']:.0f}s")
    print(f"VRAM đỉnh {report['peak_vram_gb']:.2f} GB | RAM đỉnh {report['peak_ram_gb']:.2f} GB")

    new = not EXPERIMENTS_CSV.exists()
    with open(EXPERIMENTS_CSV, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, FIELDS)
        if new:
            w.writeheader()
        w.writerow({
            "run_name": cfg["name"], "config": f"{cfg['backbone']}, {cfg['head']}", "cv_absa_f1": round(report["ABSA_F1"], 4),
            "ci_low": round(report["ABSA_F1_CI95"][0], 4), "ci_high": round(report["ABSA_F1_CI95"][1], 4),
            "f1_khen": round(report["F1_theo_cuc"]["khen"], 4), "f1_che": round(report["F1_theo_cuc"]["che"], 4),
            "weak_labels": weak_labels(report), "train_time": round(train_time), "note": "ngưỡng 0,5",
        })
    return report


def run(cfg, folds=None, limit=None):
    """limit chỉ để chạy thử: dùng ít dữ liệu, ghi vào <name>_smoke, không ghi experiments.csv."""
    check_runs_dir()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if limit:
        cfg = {**cfg, "name": cfg["name"] + "_smoke"}
    run_dir = RUNS_DIR / cfg["name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    (run_dir / "env.json").write_text(json.dumps({
        "python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__,
        "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
        "numpy": np.__version__, "platform": platform.platform(),
    }, indent=2), encoding="utf-8")

    df = load_train()
    fold = load_folds(df)
    test_texts = load_test()["text"].tolist()
    if limit:
        keep = np.random.default_rng(SEED).permutation(len(df))[:limit]
        df, fold = df.iloc[keep].reset_index(drop=True), fold[keep]
        test_texts = test_texts[:32]
    tok = load_tokenizer(cfg["backbone"])
    test_ids = encode_units(tok, test_texts, cfg)

    n_folds = len(set(fold))
    todo = sorted(set(fold)) if folds is None else folds
    for k in todo:
        k = int(k)
        if (run_dir / f"fold{k}.json").exists() and not limit:
            print(f"fold {k}: đã có kết quả, bỏ qua", flush=True)
            continue
        train_fold(cfg, k, df, fold, test_ids, tok, run_dir, device)

    done = all((run_dir / f"fold{k}.json").exists() for k in range(n_folds))
    if done and not limit:
        return assemble(cfg, run_dir, df, len(test_texts), n_folds)
    print(f"Chưa gộp kết quả: đã có các fold trong {run_dir}")
    return None
