"""Encoder + head cho 21 nhãn. Head: "cls" | "mean" | "last" (token cuối, cho LLM) | "label_attention"."""
import re

import torch
from torch import nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

from ..constants import ASPECTS, RUNS_DIR
from ..lora import inject_lora

PLACEHOLDERS = ["[ten]", "[so]", "[email]", "[url]"]  # đã qua lowercase trong normalize()
N_LABELS = 21


def resolve(name):
    """"tapt:<tên>" → checkpoint TAPT ở RUNS_DIR/<tên>/model (src/tapt.py); tên khác giữ nguyên."""
    return str(RUNS_DIR / name.removeprefix("tapt:") / "model") if name.startswith("tapt:") else name


def load_tokenizer(name, revision=None):
    """revision: ghim đúng phiên bản trên Hugging Face (config "revision"), để model gốc có đổi cũng tái lập được."""
    tok = AutoTokenizer.from_pretrained(resolve(name), **({"revision": revision} if revision else {}))
    tok.add_tokens(PLACEHOLDERS, special_tokens=True)
    return tok


class AbsaModel(nn.Module):
    def __init__(self, backbone, head="mean", vocab_size=None, dropout=0.1, pretrained=True, n_out=N_LABELS,
                 lora=None, revision=None, base_dtype=torch.float32, n_token_out=0, load_4bit=False):
        """lora: None (train toàn bộ) hoặc dict {r, alpha, dropout, targets}: đóng băng encoder, chỉ học LoRA + head.
        base_dtype: kiểu số của encoder; float16 chỉ dùng cho encoder đóng băng rất lớn (XLM-R XL) để vừa GPU 16 GB."""
        super().__init__()
        kw = {"revision": revision} if revision else {}
        if load_4bit:
            # model 7–9B (luật thầy 19/11: ≤ 8–9B): encoder đóng băng lượng tử 4-bit NF4 (QLoRA), tính bằng fp16 (T4 không có
            # bf16) — vừa 1 GPU T4 16 GB cả lúc train lẫn suy luận. Chỉ LoRA + head + vector token mới được học (fp32).
            from transformers import BitsAndBytesConfig

            q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16,
                                   bnb_4bit_use_double_quant=True)
            self.encoder = AutoModel.from_pretrained(resolve(backbone), quantization_config=q, dtype=torch.float16,
                                                     device_map={"": torch.cuda.current_device()}, **kw)
            if hasattr(self.encoder, "language_model"):
                # model đa phương thức (vd Qwen3.5: kèm bộ mã hóa ảnh): chỉ giữ phần văn bản, bỏ phần ảnh cho nhẹ VRAM
                self.encoder = self.encoder.language_model
                torch.cuda.empty_cache()
        elif pretrained:
            # mặc định nạp float32: một số checkpoint (mDeBERTa-v3) lưu ở fp16; AMP lo phần tính nửa chính xác khi train
            self.encoder = AutoModel.from_pretrained(resolve(backbone), dtype=base_dtype, **kw)
        else:
            self.encoder = AutoModel.from_config(AutoConfig.from_pretrained(resolve(backbone), **kw)).to(base_dtype)
        if vocab_size is not None:
            # LoRA: không khởi tạo ngẫu nhiên dòng mới (embedding đóng băng, không được lưu lại)
            self.encoder.resize_token_embeddings(vocab_size, **({"mean_resizing": False} if lora else {}))
        hidden = self.encoder.config.hidden_size
        self.lora = lora
        if lora:
            for p in self.encoder.parameters():
                p.requires_grad_(False)
            n_lora = inject_lora(self.encoder, lora["targets"], lora["r"], lora["alpha"], lora.get("dropout", 0.0), lora.get("fp32", False))
            if not n_lora:
                raise ValueError(f"Không tìm thấy lớp nào khớp LoRA targets {lora['targets']}")
            print(f"LoRA: gắn vào {n_lora} lớp Linear", flush=True)
            # 4 token thay thế ([ten], [so], [email], [url]) nằm ở cuối bảng từ vựng nhưng embedding bị đóng băng và
            # không được lưu: đặt dòng của chúng = 0 (cố định, tái lập được) rồi học một vector cộng thêm (khởi tạo 0)
            self.n_new = len(PLACEHOLDERS)
            emb = self.encoder.get_input_embeddings()
            with torch.no_grad():
                emb.weight[emb.num_embeddings - self.n_new:] = 0
            self.new_tok = nn.Parameter(torch.zeros(self.n_new, hidden))
            emb.register_forward_hook(self._add_new_tok)
        self.head_type = head
        self.dropout = nn.Dropout(dropout)
        if head in ("cls", "mean", "last"):
            self.classifier = nn.Linear(hidden, n_out)  # n_out = 3 ở dạng câu hỏi theo khía cạnh
        elif head == "label_attention":
            if n_out % len(ASPECTS):
                raise ValueError(f"label_attention cần n_out chia hết cho {len(ASPECTS)}, nhận {n_out}")
            self.queries = nn.Parameter(torch.empty(len(ASPECTS), hidden))
            nn.init.normal_(self.queries, std=0.02)
            # mỗi khía cạnh: 3 (nhac, khen, che) hoặc 5 lớp softmax (multiclass5, R3 plan PLAN_R1_R5)
            self.classifier = nn.Linear(hidden, n_out // len(ASPECTS))
        else:
            raise ValueError(f"Head không hỗ trợ: {head}")
        # S2b: đầu ra mức token (7 khía cạnh × khen/chê) chỉ cho loss phụ lúc train; không lưu vào weights (xem train.py)
        self.token_head = nn.Linear(hidden, n_token_out) if n_token_out else None

    def _add_new_tok(self, module, inputs, out):
        ids = inputs[0]
        n0 = module.num_embeddings - self.n_new
        mask = (ids >= n0).unsqueeze(-1)
        return out + (self.new_tok[(ids - n0).clamp(min=0)] * mask).to(out.dtype)

    def trainable_state(self):
        """Phần cần lưu: model LoRA chỉ lưu tham số được học (LoRA, head, vector token mới); model thường lưu toàn bộ."""
        if not self.lora:
            return self.state_dict()
        return {n: p for n, p in self.named_parameters() if p.requires_grad}

    def forward(self, input_ids, attention_mask, return_tokens=False):
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        if return_tokens:
            return self._head(h, attention_mask), self.token_head(self.dropout(h))
        return self._head(h, attention_mask)

    def _head(self, h, attention_mask):
        mask = attention_mask.unsqueeze(-1).to(h.dtype)
        if self.head_type == "cls":
            return self.classifier(self.dropout(h[:, 0]))
        if self.head_type == "last":
            # model đọc một chiều (LLM): chỉ token thật cuối cùng đã thấy cả chuỗi; đúng cả khi đệm trái hay phải
            last = attention_mask.size(1) - 1 - attention_mask.flip(1).float().argmax(1)
            return self.classifier(self.dropout(h[torch.arange(h.size(0), device=h.device), last]))
        if self.head_type == "mean":
            pooled = (h * mask).sum(1) / mask.sum(1).clamp(min=1)
            return self.classifier(self.dropout(pooled))
        scores = torch.einsum("bth,ah->bat", h, self.queries)  # (batch, khía cạnh, token)
        scores = scores.masked_fill(attention_mask.unsqueeze(1) == 0, torch.finfo(scores.dtype).min)
        attn = scores.softmax(dim=-1)
        pooled = torch.einsum("bat,bth->bah", attn, h)
        # (batch, 7, 3) → (batch, 21), đúng thứ tự COLS
        return self.classifier(self.dropout(pooled)).flatten(1)

    def param_groups(self, lr_encoder, lr_head, weight_decay, llrd=1.0):
        """llrd < 1: lớp càng gần đầu vào lr càng nhỏ (lr_encoder × llrd^(số lớp phía trên))."""
        no_decay = ("bias", "LayerNorm", "layer_norm")
        n_layers = self.encoder.config.num_hidden_layers
        groups = {}
        for n, p in self.named_parameters():
            if not p.requires_grad:  # encoder đóng băng (LoRA)
                continue
            decay = 0.0 if any(x in n for x in no_decay) else weight_decay
            if not n.startswith("encoder."):
                lr = lr_head
            else:
                m = re.search(r"\.layer\.(\d+)\.", n)
                depth = int(m.group(1)) + 1 if m else (0 if "embeddings" in n else n_layers)
                lr = lr_encoder * llrd ** (n_layers - depth)
            key = (lr, decay)
            groups.setdefault(key, {"params": [], "lr": lr, "weight_decay": decay})
            groups[key]["params"].append(p)
        return list(groups.values())
