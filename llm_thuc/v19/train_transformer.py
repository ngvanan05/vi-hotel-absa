"""Hướng 2 – Tinh chỉnh transformer (mặc định xlm-roberta-large) cho 21 nhãn, K-fold.

Kỹ thuật: mean pooling + 21 sigmoid, BCE; AdamW + LLRD; warmup + cosine; fp16 (AMP);
FGM (huấn luyện đối kháng trên embedding); EMA trọng số; cắt văn bản đầu + đuôi;
tự chạy lại fold với seed khác nếu mô hình "sụp" (đoán toàn 0).

Ví dụ (Kaggle, GPU T4/P100 16GB):
    python train_transformer.py --model xlm-roberta-large --tag xlmr_large --folds 0 1 2 3 4
Chia nhiều phiên/tài khoản: chạy --folds 0 1 2 ở phiên 1, --folds 3 4 ở phiên 2 (fold đã cố định trong data/folds.csv).
Chỉ suy luận lại từ trọng số đã lưu (cho giảng viên):
    python train_transformer.py --model xlm-roberta-large --tag xlmr_large --predict_only --model_dir models/xlmr_large

Ra (outputs/):  oof_<tag>_f<k>.npy (xác suất val fold k, theo thứ tự train.csv của fold đó),
                test_<tag>_f<k>.npy (xác suất test), log_<tag>_f<k>.json (thời gian, phần cứng, điểm từng epoch)
                models/<tag>/fold<k>.safetensors (fp16) nếu --save_model
"""
import argparse, json, math, os, time, copy
import numpy as np, pandas as pd
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel, get_cosine_schedule_with_warmup
from absa_utils import COLS, normalize_text, seed_everything, absa_f1, f1_bin


def get_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="xlm-roberta-large")
    p.add_argument("--tag", default="xlmr_large")
    p.add_argument("--data_dir", default="data")
    p.add_argument("--out_dir", default="outputs")
    p.add_argument("--model_dir", default=None, help="mặc định models/<tag>")
    p.add_argument("--extra_csv", default=None, help="du_lieu_them.csv (cùng 23 cột) – chỉ thêm vào phần train của mỗi fold")
    p.add_argument("--extra_repeat", type=int, default=1, help="lặp dữ liệu thêm bao nhiêu lần")
    p.add_argument("--label_fix", default=None, help="nhan_da_sua.csv (id, cot, cu, moi) – sửa nhãn train trước khi huấn luyện")
    p.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--max_len", type=int, default=256)
    p.add_argument("--bs", type=int, default=8)
    p.add_argument("--accum", type=int, default=2)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=1.2e-5)
    p.add_argument("--head_lr", type=float, default=1e-4)
    p.add_argument("--llrd", type=float, default=0.9)
    p.add_argument("--wd", type=float, default=0.01)
    p.add_argument("--warmup", type=float, default=0.1)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--fgm_eps", type=float, default=0.5, help="0 = tắt FGM")
    p.add_argument("--fgm_start_epoch", type=int, default=1)
    p.add_argument("--ema", type=float, default=0.0,
                   help="vd 0.999; 0 = tắt. Bản shadow fp32 tốn thêm ~2.2GB VRAM với mô hình large")
    p.add_argument("--evals_per_epoch", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no_fp16", action="store_true")
    p.add_argument("--save_model", action="store_true")
    p.add_argument("--predict_only", action="store_true")
    p.add_argument("--max_retries", type=int, default=2)
    p.add_argument("--collapse_th", type=float, default=0.3, help="ABSA-F1@0.5 tối thiểu sau epoch 1, dưới mức này coi là sụp")
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--segment", action="store_true", help="tách từ tiếng Việt bằng pyvi (bắt buộc cho PhoBERT)")
    p.add_argument("--trust_remote_code", action="store_true")
    p.add_argument("--loss", default="bce", choices=["bce", "pw", "asl"], help="bce | pw: pos_weight cho nhãn hiếm | asl: asymmetric loss")
    p.add_argument("--head", default="mean", choices=["mean", "la"], help="mean pooling hoặc label attention")
    p.add_argument("--patience", type=int, default=0, help="dừng sớm sau N lần đánh giá liên tiếp không tăng (0 = tắt)")
    return p.parse_args(argv)


# ---------------- dữ liệu ----------------
def encode(tok, text, max_len):
    """Cắt đầu + đuôi: giữ ~60% token đầu (kèm <s>) và ~40% token cuối (kèm </s>) khi review dài.
    Không phụ thuộc API riêng của từng phiên bản transformers."""
    ids = tok(normalize_text(text), add_special_tokens=True, truncation=False)["input_ids"]
    if len(ids) > max_len:
        h = int(max_len * 0.6)
        ids = ids[:h] + ids[-(max_len - h):]
    return ids


def preprocess(texts, segment=False):
    """Chuẩn hóa nhẹ; nếu segment=True thì tách từ tiếng Việt (pyvi) như PhoBERT yêu cầu: 'nhân viên' -> 'nhân_viên'."""
    texts = [normalize_text(t) for t in texts]
    if segment:
        from pyvi import ViTokenizer
        texts = [ViTokenizer.tokenize(t) for t in texts]
    return texts


class DS(Dataset):
    def __init__(self, texts, tok, max_len, y=None):
        self.x = [encode(tok, t, max_len) for t in texts]
        self.y = None if y is None else y.astype(np.float32)

    def __len__(self): return len(self.x)

    def __getitem__(self, i):
        return self.x[i], (None if self.y is None else self.y[i])


def make_collate(pad_id):
    def collate(batch):
        L = max(len(x) for x, _ in batch)
        ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
        mask = torch.zeros((len(batch), L), dtype=torch.long)
        for i, (x, _) in enumerate(batch):
            ids[i, :len(x)] = torch.tensor(x); mask[i, :len(x)] = 1
        y = None if batch[0][1] is None else torch.tensor(np.stack([b[1] for b in batch]))
        return ids, mask, y
    return collate


# ---------------- mô hình ----------------
class LabelAttnHead(nn.Module):
    """Mỗi nhãn một vector truy vấn: tự chọn token liên quan tới khía cạnh/cực của nhãn đó (attention trên chuỗi),
    ghép với mean pooling của cả câu rồi ra 1 logit. Tham số đầu: 21 × (h + 2h) – rất nhỏ so với encoder."""
    def __init__(self, h, n_out, dropout):
        super().__init__()
        self.q = nn.Parameter(torch.randn(n_out, h) * 0.02)
        self.drop = nn.Dropout(dropout)
        self.w = nn.Parameter(torch.randn(n_out, 2 * h) * 0.02)
        self.b = nn.Parameter(torch.zeros(n_out))

    def forward(self, hs, mask):
        hs32 = hs.float()
        sc = torch.einsum("bld,nd->bln", hs32, self.q) / math.sqrt(hs.size(-1))
        sc = sc.masked_fill(mask.unsqueeze(-1) == 0, -1e4)
        att = torch.softmax(sc, dim=1)                                   # B × L × n
        lab = torch.einsum("bln,bld->bnd", att, hs32)                    # B × n × h
        m = mask.unsqueeze(-1).float()
        mean = ((hs32 * m).sum(1) / m.sum(1).clamp(min=1e-6)).unsqueeze(1).expand_as(lab)
        z = self.drop(torch.cat([lab, mean], -1))                        # B × n × 2h
        return (z * self.w).sum(-1) + self.b


class Net(nn.Module):
    def __init__(self, name, n_out=len(COLS), dropout=0.1, trust_remote_code=False, head="mean"):
        super().__init__()
        self.enc = AutoModel.from_pretrained(name, trust_remote_code=trust_remote_code)
        h = self.enc.config.hidden_size
        self.kind = head
        self.drop = nn.Dropout(dropout)
        self.head = LabelAttnHead(h, n_out, dropout) if head == "la" else nn.Linear(h, n_out)

    def forward(self, ids, mask):
        hs = self.enc(input_ids=ids, attention_mask=mask).last_hidden_state
        if self.kind == "la":
            return self.head(hs, mask)
        m = mask.unsqueeze(-1).to(hs.dtype)
        pooled = (hs * m).sum(1) / m.sum(1).clamp(min=1e-6)
        return self.head(self.drop(pooled))


class ASL(nn.Module):
    """Asymmetric loss (Ridnik 2021) cho đa nhãn mất cân bằng: giảm trọng số mẫu âm dễ (gamma_neg) và
    bỏ mẫu âm có xác suất < clip – giúp tăng recall các nhãn hiếm (chê)."""
    def __init__(self, gamma_neg=2.0, gamma_pos=0.0, clip=0.05):
        super().__init__(); self.gn, self.gp, self.clip = gamma_neg, gamma_pos, clip

    def forward(self, logits, y):
        p = torch.sigmoid(logits)
        pn = (p - self.clip).clamp(min=0)                       # dịch xác suất mẫu âm
        lp = y * torch.log(p.clamp(min=1e-8)) * (1 - p) ** self.gp
        ln = (1 - y) * torch.log((1 - pn).clamp(min=1e-8)) * pn ** self.gn
        return -(lp + ln).mean()


def make_loss(args, y_tr, device):
    if args.loss == "pw":       # pos_weight = sqrt(âm/dương) cho nhãn khen/chê, giới hạn [1, 4]
        pos = y_tr.mean(0).clip(1e-3, 1)
        w = np.where([c.endswith("_nhac") for c in COLS], 1.0, np.clip(np.sqrt((1 - pos) / pos), 1, 4))
        print("pos_weight:", dict(zip(COLS, np.round(w, 2))), flush=True)
        return nn.BCEWithLogitsLoss(pos_weight=torch.tensor(w, dtype=torch.float32, device=device))
    if args.loss == "asl":
        return ASL()
    return nn.BCEWithLogitsLoss()


def param_groups(model, lr, head_lr, llrd, wd):
    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias", "layer_norm")
    layers = list(model.enc.encoder.layer)
    n = len(layers)
    groups = []

    def add(named, this_lr):
        dec = [p for nme, p in named if not any(nd in nme for nd in no_decay)]
        nod = [p for nme, p in named if any(nd in nme for nd in no_decay)]
        if dec: groups.append({"params": dec, "lr": this_lr, "weight_decay": wd})
        if nod: groups.append({"params": nod, "lr": this_lr, "weight_decay": 0.0})

    add(list(model.head.named_parameters()), head_lr)
    for i, layer in enumerate(layers):                       # tầng trên lr cao, tầng dưới lr giảm dần
        add(list(layer.named_parameters()), lr * llrd ** (n - 1 - i))
    seen = {id(p) for g in groups for p in g["params"]}
    rest = [(nme, p) for nme, p in model.enc.named_parameters() if id(p) not in seen]   # embeddings, pooler
    add(rest, lr * llrd ** n)
    return groups


class FGM:
    def __init__(self, model, eps):
        self.model, self.eps, self.backup = model, eps, {}

    def attack(self, emb_name="word_embeddings"):
        for n, p in self.model.named_parameters():
            if p.requires_grad and emb_name in n and p.grad is not None:
                self.backup[n] = p.data.clone()
                norm = torch.norm(p.grad)
                if norm != 0 and not torch.isnan(norm):
                    p.data.add_(self.eps * p.grad / norm)

    def restore(self):
        for n, p in self.model.named_parameters():
            if n in self.backup:
                p.data = self.backup[n]
        self.backup = {}


class EMA:
    def __init__(self, model, decay):
        self.decay = decay
        self.shadow = {n: p.detach().clone().float() for n, p in model.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def update(self, model):
        for n, p in model.named_parameters():
            if n in self.shadow:
                self.shadow[n].mul_(self.decay).add_(p.detach().float(), alpha=1 - self.decay)

    def swap(self, model):
        """Đổi trọng số mô hình <-> trọng số EMA (gọi 2 lần để trả lại)."""
        with torch.no_grad():
            for n, p in model.named_parameters():
                if n in self.shadow:
                    tmp = p.detach().clone().float()
                    p.copy_(self.shadow[n].to(p.dtype)); self.shadow[n] = tmp


@torch.no_grad()
def predict(model, loader, device, fp16):
    model.eval(); out = []
    for ids, mask, _ in loader:
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=fp16):
            out.append(torch.sigmoid(model(ids.to(device), mask.to(device)).float()).cpu().numpy())
    model.train()
    return np.concatenate(out)


def val_score(y, p):
    """ABSA-F1 với ngưỡng tốt nhất từng nhãn trên chính fold (để chọn checkpoint) và ở 0.5."""
    grid = np.arange(0.05, 0.951, 0.025)
    best = np.array([np.nanmax(np.nan_to_num([f1_bin(y[:, j].astype(bool), p[:, j] >= g) for g in grid])) for j in range(len(COLS))])
    pol = [i for i, c in enumerate(COLS) if not c.endswith("_nhac")]
    return float(np.mean(best[pol])), absa_f1(y, p >= 0.5)


# ---------------- huấn luyện 1 fold ----------------
def run_fold(args, k, tr, te, tok, device, seed):
    seed_everything(seed)
    fp16 = (not args.no_fp16) and device.type == "cuda"
    a, b = tr.fold.values != k, tr.fold.values == k
    trn = tr[a]
    if args.extra_csv:
        ex = pd.read_csv(args.extra_csv)
        ex["text"] = preprocess(ex.text, args.segment)
        trn = pd.concat([trn] + [ex] * args.extra_repeat, ignore_index=True)
    collate = make_collate(tok.pad_token_id)
    g = torch.Generator(); g.manual_seed(seed)
    dl_tr = DataLoader(DS(trn.text.tolist(), tok, args.max_len, trn[COLS].values), batch_size=args.bs, shuffle=True,
                       collate_fn=collate, num_workers=args.num_workers, generator=g, drop_last=True)
    dl_va = DataLoader(DS(tr[b].text.tolist(), tok, args.max_len), batch_size=args.bs * 4, collate_fn=collate, num_workers=args.num_workers)
    dl_te = DataLoader(DS(te.text.tolist(), tok, args.max_len), batch_size=args.bs * 4, collate_fn=collate, num_workers=args.num_workers)
    y_va = tr[b][COLS].values

    model = Net(args.model, dropout=args.dropout, trust_remote_code=args.trust_remote_code, head=args.head).to(device)
    opt = torch.optim.AdamW(param_groups(model, args.lr, args.head_lr, args.llrd, args.wd), lr=args.lr, eps=1e-6)
    steps = math.ceil(len(dl_tr) / args.accum) * args.epochs
    sch = get_cosine_schedule_with_warmup(opt, int(args.warmup * steps), steps)
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=fp16)
    except (AttributeError, TypeError):              # torch < 2.3
        scaler = torch.cuda.amp.GradScaler(enabled=fp16)
    fgm = FGM(model, args.fgm_eps) if args.fgm_eps > 0 else None
    ema = EMA(model, args.ema) if args.ema > 0 else None
    lossf = make_loss(args, tr[~b][COLS].values, device)

    eval_at = set(np.linspace(0, len(dl_tr), args.evals_per_epoch + 1, dtype=int)[1:].tolist())
    best, best05, best_state, best_pva, hist = -1, 0.0, None, None, []
    bad, stop = 0, False
    t0 = time.time(); model.train()
    for ep in range(args.epochs):
        if stop: break
        for it, (ids, mask, y) in enumerate(dl_tr, 1):
            ids, mask, y = ids.to(device), mask.to(device), y.to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=fp16):
                loss = lossf(model(ids, mask).float(), y) / args.accum
            scaler.scale(loss).backward()
            if fgm is not None and ep >= args.fgm_start_epoch:
                fgm.attack()
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=fp16):
                    adv = lossf(model(ids, mask).float(), y) / args.accum
                scaler.scale(adv).backward()
                fgm.restore()
            if it % args.accum == 0 or it == len(dl_tr):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sch.step()
                if ema is not None: ema.update(model)
            if it in eval_at:
                if ema is not None: ema.swap(model)
                pva = predict(model, dl_va, device, fp16)
                s_t, s_05 = val_score(y_va, pva)
                best05 = max(best05, np.nan_to_num(s_05))
                hist.append({"epoch": ep + it / len(dl_tr), "val_absa_f1_tuned": s_t, "val_absa_f1_05": s_05, "t": time.time() - t0})
                print(f"  fold {k} ep {ep + it / len(dl_tr):.2f}  val ABSA-F1 tuned {s_t:.4f} | @0.5 {s_05:.4f} | {time.time() - t0:.0f}s", flush=True)
                if s_t > best:
                    best, best_pva, bad = s_t, pva, 0
                    best_state = {n: v.detach().to("cpu", torch.float16).clone() for n, v in model.state_dict().items()}
                else:
                    bad += 1
                if ema is not None: ema.swap(model)
                model.train()
                if args.patience and bad >= args.patience:
                    print(f"  fold {k}: dừng sớm sau {bad} lần đánh giá không tăng", flush=True); stop = True; break
        if ep == 0 and best05 < args.collapse_th:         # @0.5 gần như đoán toàn 0 = mô hình sụp -> chạy lại với seed khác
            return None
    t_train = time.time() - t0
    model.load_state_dict({n: v.float() for n, v in best_state.items()})
    t1 = time.time(); pte = predict(model, dl_te, device, fp16); t_inf = time.time() - t1
    if args.save_model:
        from safetensors.torch import save_file
        os.makedirs(args.model_dir, exist_ok=True)
        save_file(best_state, f"{args.model_dir}/fold{k}.safetensors")
    del model, opt; torch.cuda.empty_cache()
    return best_pva, pte, {"best_val": best, "history": hist, "train_time_s": t_train, "test_infer_time_s": t_inf,
                           "n_train": int(len(trn)), "seed": seed}


def predict_only(args, k, tr, te, tok, device):
    from safetensors.torch import load_file
    fp16 = (not args.no_fp16) and device.type == "cuda"
    model = Net(args.model, trust_remote_code=args.trust_remote_code, head=args.head).to(device)
    model.load_state_dict({n: v.float() for n, v in load_file(f"{args.model_dir}/fold{k}.safetensors").items()})
    collate = make_collate(tok.pad_token_id)
    b = tr.fold.values == k
    dl_va = DataLoader(DS(tr[b].text.tolist(), tok, args.max_len), batch_size=args.bs * 4, collate_fn=collate)
    dl_te = DataLoader(DS(te.text.tolist(), tok, args.max_len), batch_size=args.bs * 4, collate_fn=collate)
    return predict(model, dl_va, device, fp16), predict(model, dl_te, device, fp16)


def hardware():
    info = {"torch": torch.__version__, "cuda": torch.version.cuda}
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        info["vram_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)
    try:
        import transformers, platform, psutil
        info.update(transformers=transformers.__version__, python=platform.python_version(), os=platform.platform(),
                    cpu=platform.processor() or str(os.cpu_count()) + " cores", ram_gb=round(psutil.virtual_memory().total / 2**30, 1))
    except Exception:
        pass
    return info


def main(argv=None):
    args = get_args(argv)
    args.model_dir = args.model_dir or f"models/{args.tag}"
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, hardware())
    tr = pd.read_csv(f"{args.data_dir}/train.csv").merge(pd.read_csv(f"{args.data_dir}/folds.csv"), on="id")
    te = pd.read_csv(f"{args.data_dir}/test_blind.csv")
    if args.label_fix:
        fx = pd.read_csv(args.label_fix); n = 0
        for r in fx.itertuples():
            m = tr.id == r.id
            assert m.sum() == 1 and int(tr.loc[m, r.cot].iloc[0]) == r.cu, f"nhãn sửa không khớp: {r}"
            tr.loc[m, r.cot] = r.moi; n += 1
        print(f"đã sửa {n} ô nhãn từ {args.label_fix}")
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    tr["text"] = preprocess(tr.text, args.segment)
    te["text"] = preprocess(te.text, args.segment)
    print("ví dụ đầu vào:", tr.text.iloc[0][:150], "| số token:", len(tok(tr.text.iloc[0])["input_ids"]))
    for k in args.folds:
        if args.predict_only:
            pva, pte = predict_only(args, k, tr, te, tok, device); log = {"predict_only": True}
        else:
            res = None
            for r in range(args.max_retries + 1):
                seed = args.seed + 1000 * r + k
                print(f"== fold {k} | seed {seed}", flush=True)
                res = run_fold(args, k, tr, te, tok, device, seed)
                if res is not None: break
                print(f"  fold {k}: mô hình sụp sau epoch 1 -> chạy lại với seed khác")
            if res is None:
                raise RuntimeError(f"fold {k} không hội tụ – giảm --lr")
            pva, pte, log = res
        np.save(f"{args.out_dir}/oof_{args.tag}_f{k}.npy", pva)
        np.save(f"{args.out_dir}/test_{args.tag}_f{k}.npy", pte)
        log.update(fold=k, args=vars(args), hardware=hardware())
        json.dump(log, open(f"{args.out_dir}/log_{args.tag}_f{k}.json", "w"), indent=1, ensure_ascii=False)
        print(f"fold {k} xong: best val {log.get('best_val', float('nan')):.4f}", flush=True)


if __name__ == "__main__":
    main()
