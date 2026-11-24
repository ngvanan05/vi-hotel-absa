"""Hướng 3 – Fine-tune LLM mã nguồn mở ≤ 8B (mặc định Qwen2.5-7B) bằng QLoRA làm bộ phân loại 21 nhãn, K-fold.

- Mô hình: AutoModelForSequenceClassification (lấy biểu diễn token cuối) + đầu tuyến tính 21 nhãn, BCE.
- QLoRA: trọng số gốc nạp 4-bit NF4 (bitsandbytes), LoRA r=16 trên mọi lớp tuyến tính; đầu 'score' được huấn luyện đầy đủ.
- fp16 (T4 không hỗ trợ bf16), gradient checkpointing, gom batch theo độ dài để giảm padding.
- Ra cùng định dạng với train_transformer.py: outputs/oof_<tag>_f<k>.npy, test_<tag>_f<k>.npy, log_<tag>_f<k>.json,
  và adapter LoRA: models/<tag>/fold<k>/ (adapter_model.safetensors ~ 50-150MB).

Ví dụ:  python train_llm.py --model Qwen/Qwen2.5-7B --tag qwen25_7b --folds 0
"""
import argparse, json, math, os, time, random
import numpy as np, pandas as pd
import torch
from torch.utils.data import DataLoader
from absa_utils import COLS, normalize_text, seed_everything, absa_f1, f1_bin

PROMPT = ("Đánh giá khách sạn: {text}\n"
          "Phân loại khen/chê theo 7 khía cạnh: nhân viên, sạch sẽ, vị trí, phòng, giá trị, ăn uống, tiện nghi.")


def get_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-7B")
    p.add_argument("--tag", default="qwen25_7b")
    p.add_argument("--data_dir", default="data")
    p.add_argument("--out_dir", default="outputs")
    p.add_argument("--model_dir", default=None)
    p.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--max_len", type=int, default=320)
    p.add_argument("--bs", type=int, default=4)
    p.add_argument("--accum", type=int, default=2)
    p.add_argument("--epochs", type=float, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--head_lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=0.01)
    p.add_argument("--warmup", type=float, default=0.05)
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--evals_per_epoch", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no_4bit", action="store_true", help="nạp fp16/fp32 thay vì 4-bit (chỉ để chạy thử)")
    p.add_argument("--extra_csv", default=None)
    p.add_argument("--extra_repeat", type=int, default=1)
    p.add_argument("--label_fix", default=None)
    p.add_argument("--max_train", type=int, default=0, help="chỉ dùng n mẫu train (chạy thử)")
    p.add_argument("--lora_targets", default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
                   help="tên lớp Linear gắn LoRA; Qwen3.5 thêm in_proj_qkv,in_proj_z,out_proj (khối linear attention)")
    p.add_argument("--head", default="last", choices=["last", "la"], help="last = lớp score trên token cuối; la = label-attention nhân quả")
    p.add_argument("--emb_fp16", action="store_true", help="giữ bảng embedding (đóng băng) ở fp16 để tiết kiệm VRAM")
    return p.parse_args(argv)


# ---------------- dữ liệu ----------------
def encode(tok, text, max_len):
    ids = tok(PROMPT.format(text=normalize_text(text)), add_special_tokens=True, truncation=False)["input_ids"]
    if len(ids) > max_len:                       # giữ đầu + đuôi (đuôi chứa câu hướng dẫn và kết đánh giá)
        h = int(max_len * 0.6)
        ids = ids[:h] + ids[-(max_len - h):]
    if tok.eos_token_id is not None and tok.eos_token_id != tok.pad_token_id and ids[-1] != tok.eos_token_id:
        ids = ids + [tok.eos_token_id]           # token cuối cố định -> biểu diễn ổn định
    return ids


def batches(ids, bs, shuffle, seed):
    """Gom batch theo độ dài (giảm padding mạnh với LLM)."""
    order = np.argsort([len(x) for x in ids], kind="stable")
    chunks = [order[i:i + bs] for i in range(0, len(order), bs)]
    if shuffle:
        random.Random(seed).shuffle(chunks)
    return chunks


def collate(ids, idx, pad_id, y=None):
    L = max(len(ids[i]) for i in idx)
    x = torch.full((len(idx), L), pad_id, dtype=torch.long); m = torch.zeros((len(idx), L), dtype=torch.long)
    for r, i in enumerate(idx):
        x[r, :len(ids[i])] = torch.tensor(ids[i]); m[r, :len(ids[i])] = 1
    return x, m, (None if y is None else torch.tensor(y[idx], dtype=torch.float32))


# ---------------- mô hình ----------------
class CausalLAScore(torch.nn.Module):
    """Đầu label-attention cho LLM, thay lớp `score` của *ForSequenceClassification.
    Mỗi nhãn j có vector truy vấn q_j: tại vị trí t, attention trên các token 1..t (nhân quả) rồi chiếu ra 1 logit,
    cộng thêm trung bình (nhân quả) của các token. Mô hình gốc lấy logit tại token thật cuối cùng, tức attention trên
    đúng phần văn bản thật (token pad nằm sau nên không ảnh hưởng) – không cần truyền mask."""
    def __init__(self, h, n):
        super().__init__()
        self.q = torch.nn.Parameter(torch.randn(n, h) * 0.02)
        self.w1 = torch.nn.Parameter(torch.randn(n, h) * 0.02)
        self.w2 = torch.nn.Parameter(torch.randn(n, h) * 0.02)
        self.b = torch.nn.Parameter(torch.zeros(n))

    def forward(self, hs):
        x = hs.float()
        L = x.size(1)
        s = torch.einsum("blh,nh->bnl", x, self.q) / math.sqrt(x.size(-1))          # B × n × L
        v1 = torch.einsum("blh,nh->bnl", x, self.w1)
        v2 = torch.einsum("blh,nh->bnl", x, self.w2)
        causal = torch.ones(L, L, dtype=torch.bool, device=x.device).tril()        # [t, i]: i ≤ t
        A = torch.softmax(s.unsqueeze(2).expand(-1, -1, L, -1).masked_fill(~causal, float("-inf")), dim=-1)
        o = (A * v1.unsqueeze(2)).sum(-1) + v2.cumsum(-1) / torch.arange(1, L + 1, device=x.device)
        return (o + self.b[:, None]).transpose(1, 2)                                  # B × L × n


def attach_head(model, kind):
    if kind == "la":
        h = model.config.hidden_size
        dev = next(model.score.parameters()).device
        model.score = CausalLAScore(h, len(COLS)).to(dev)
    return model


def seqcls_class(name):
    """Qwen3.5 là mô hình đa phương thức: chỉ nạp phần văn bản (bỏ bộ mã hóa ảnh và lm_head) + đầu phân loại."""
    from transformers import AutoConfig, AutoModelForSequenceClassification
    if AutoConfig.from_pretrained(name).model_type == "qwen3_5":
        from transformers import Qwen3_5TextForSequenceClassification
        return Qwen3_5TextForSequenceClassification
    return AutoModelForSequenceClassification


def build_model(args, tok):
    from transformers import BitsAndBytesConfig
    AutoModelForSequenceClassification = seqcls_class(args.model)
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    kw = dict(num_labels=len(COLS), problem_type="multi_label_classification")
    if args.no_4bit or not torch.cuda.is_available():
        model = AutoModelForSequenceClassification.from_pretrained(
            args.model, torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32, **kw)
        if torch.cuda.is_available(): model = model.cuda()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    else:
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                               bnb_4bit_compute_dtype=torch.float16)
        model = AutoModelForSequenceClassification.from_pretrained(args.model, quantization_config=q,
                                                                   torch_dtype=torch.float16, device_map={"": 0}, **kw)
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                                gradient_checkpointing_kwargs={"use_reentrant": False})
        if args.emb_fp16:
            model.get_input_embeddings().weight.data = model.get_input_embeddings().weight.data.half()
    model.config.pad_token_id = tok.pad_token_id
    attach_head(model, args.head)
    cfg = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout, task_type="SEQ_CLS",
                     target_modules=args.lora_targets.split(","),
                     modules_to_save=["score"])
    model = get_peft_model(model, cfg)
    for n, p in model.named_parameters():        # tham số huấn luyện ở fp32 (ổn định với GradScaler)
        if p.requires_grad: p.data = p.data.float()
    model.print_trainable_parameters()
    return model


@torch.no_grad()
def predict(model, ids, pad_id, bs, device):
    model.eval(); out = np.zeros((len(ids), len(COLS)), np.float32)
    for idx in batches(ids, bs, False, 0):
        x, m, _ = collate(ids, idx, pad_id)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            out[idx] = torch.sigmoid(model(input_ids=x.to(device), attention_mask=m.to(device)).logits.float()).cpu().numpy()
    model.train()
    return out


def val_score(y, p):
    grid = np.arange(0.05, 0.951, 0.025)
    best = np.array([np.nanmax(np.nan_to_num([f1_bin(y[:, j].astype(bool), p[:, j] >= g) for g in grid])) for j in range(len(COLS))])
    pol = [i for i, c in enumerate(COLS) if not c.endswith("_nhac")]
    return float(np.mean(best[pol])), absa_f1(y, p >= 0.5)


def run_fold(args, k, tr, te, tok, device):
    seed_everything(args.seed + k)
    a, b = tr.fold.values != k, tr.fold.values == k
    trn = tr[a]
    if args.max_train: trn = trn.iloc[:args.max_train]
    if args.extra_csv:
        ex = pd.read_csv(args.extra_csv); trn = pd.concat([trn] + [ex] * args.extra_repeat, ignore_index=True)
    ids_tr = [encode(tok, t, args.max_len) for t in trn.text]; y_tr = trn[COLS].values
    ids_va = [encode(tok, t, args.max_len) for t in tr[b].text]; y_va = tr[b][COLS].values
    if k < 0: print("chế độ FULL: train trên toàn bộ", len(trn), "mẫu, không validation", flush=True)
    ids_te = [encode(tok, t, args.max_len) for t in te.text]
    print(f"fold {k}: train {len(ids_tr)} | val {len(ids_va)} | token TB {np.mean([len(x) for x in ids_tr]):.0f}, max {max(len(x) for x in ids_tr)}", flush=True)

    model = build_model(args, tok)
    head = [p for n, p in model.named_parameters() if p.requires_grad and "score" in n]
    lora = [p for n, p in model.named_parameters() if p.requires_grad and "score" not in n]
    opt = torch.optim.AdamW([{"params": lora, "lr": args.lr}, {"params": head, "lr": args.head_lr}], weight_decay=args.wd)
    n_b = math.ceil(len(ids_tr) / args.bs); steps = math.ceil(n_b * args.epochs / args.accum)
    from transformers import get_cosine_schedule_with_warmup
    sch = get_cosine_schedule_with_warmup(opt, int(args.warmup * steps), steps)
    fp16 = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=fp16)
    lossf = torch.nn.BCEWithLogitsLoss()
    total = int(n_b * args.epochs); eval_every = max(1, n_b // args.evals_per_epoch)
    best, best_pva, hist, it, t0 = -1, None, [], 0, time.time()
    adir = f"{args.model_dir}/fold{k}" if k >= 0 else f"{args.model_dir}/full"   # k = -1: train trên 100% dữ liệu
    model.train()
    for ep in range(math.ceil(args.epochs)):
        for idx in batches(ids_tr, args.bs, True, args.seed * 100 + k * 10 + ep):
            if it >= total: break
            x, m, y = collate(ids_tr, idx, tok.pad_token_id, y_tr)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=fp16):
                logits = model(input_ids=x.to(device), attention_mask=m.to(device)).logits
            loss = lossf(logits.float(), y.to(device)) / args.accum
            scaler.scale(loss).backward(); it += 1
            if it % args.accum == 0 or it == total:
                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(lora + head, 1.0)
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sch.step()
            if it % 50 == 0:
                print(f"  fold {k} it {it}/{total} loss {loss.item() * args.accum:.4f} | {time.time() - t0:.0f}s", flush=True)
            if k >= 0 and (it % eval_every == 0 or it == total):
                pva = predict(model, ids_va, tok.pad_token_id, args.bs * 4, device)
                s_t, s_05 = val_score(y_va, pva)
                hist.append({"epoch": it / n_b, "val_absa_f1_tuned": s_t, "val_absa_f1_05": s_05, "t": time.time() - t0})
                print(f"  fold {k} ep {it / n_b:.2f}  val ABSA-F1 tuned {s_t:.4f} | @0.5 {s_05:.4f} | {time.time() - t0:.0f}s", flush=True)
                if s_t > best:
                    best, best_pva = s_t, pva
                    model.save_pretrained(adir)          # chỉ lưu adapter LoRA + đầu score
    t_train = time.time() - t0
    if k < 0:                                    # không có validation: dùng trọng số cuối (epoch cuối ≈ đỉnh trên CV)
        model.save_pretrained(adir)
    # nạp lại adapter tốt nhất để dự đoán test
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    set_peft_model_state_dict(model, load_file(f"{adir}/adapter_model.safetensors"))
    t1 = time.time(); pte = predict(model, ids_te, tok.pad_token_id, args.bs * 4, device); t_inf = time.time() - t1
    del model, opt; torch.cuda.empty_cache()
    return best_pva, pte, {"best_val": best, "history": hist, "train_time_s": t_train, "test_infer_time_s": t_inf,
                           "n_train": len(ids_tr), "seed": args.seed + k, "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if fp16 else None}


def main(argv=None):
    args = get_args(argv)
    args.model_dir = args.model_dir or f"models/{args.tag}"
    os.makedirs(args.out_dir, exist_ok=True); os.makedirs(args.model_dir, exist_ok=True)
    from transformers import AutoTokenizer
    from train_transformer import hardware
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, hardware(), flush=True)
    tr = pd.read_csv(f"{args.data_dir}/train.csv").merge(pd.read_csv(f"{args.data_dir}/folds.csv"), on="id")
    te = pd.read_csv(f"{args.data_dir}/test_blind.csv")
    if args.label_fix:
        for r in pd.read_csv(args.label_fix).itertuples():
            m = tr.id == r.id; assert int(tr.loc[m, r.cot].iloc[0]) == r.cu; tr.loc[m, r.cot] = r.moi
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    for k in args.folds:
        pva, pte, log = run_fold(args, k, tr, te, tok, device)
        name = f"f{k}" if k >= 0 else "full"
        if k >= 0: np.save(f"{args.out_dir}/oof_{args.tag}_{name}.npy", pva)
        np.save(f"{args.out_dir}/test_{args.tag}_{name}.npy", pte)
        log.update(fold=k, args=vars(args), hardware=hardware(), prompt=PROMPT)
        json.dump(log, open(f"{args.out_dir}/log_{args.tag}_{name}.json", "w"), indent=1, ensure_ascii=False)
        print(f"{name} xong: best val {log['best_val']} | train {log['train_time_s'] / 60:.1f} phút", flush=True)


if __name__ == "__main__":
    main()
