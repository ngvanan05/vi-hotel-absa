"""Encoder + head cho 21 nhãn. Head: "cls" | "mean" | "label_attention"."""
import re

import torch
from torch import nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

from ..constants import ASPECTS

PLACEHOLDERS = ["[ten]", "[so]", "[email]", "[url]"]  # đã qua lowercase trong normalize()
N_LABELS = 21


def load_tokenizer(name):
    tok = AutoTokenizer.from_pretrained(name)
    tok.add_tokens(PLACEHOLDERS, special_tokens=True)
    return tok


class AbsaModel(nn.Module):
    def __init__(self, backbone, head="mean", vocab_size=None, dropout=0.1, pretrained=True, n_out=N_LABELS):
        super().__init__()
        if pretrained:
            # luôn nạp float32: một số checkpoint (mDeBERTa-v3) lưu ở fp16; AMP lo phần tính nửa chính xác khi train
            self.encoder = AutoModel.from_pretrained(backbone, dtype=torch.float32)
        else:
            self.encoder = AutoModel.from_config(AutoConfig.from_pretrained(backbone))
        if vocab_size is not None:
            self.encoder.resize_token_embeddings(vocab_size)
        hidden = self.encoder.config.hidden_size
        self.head_type = head
        self.dropout = nn.Dropout(dropout)
        if head in ("cls", "mean"):
            self.classifier = nn.Linear(hidden, n_out)  # n_out = 3 ở dạng câu hỏi theo khía cạnh
        elif head == "label_attention":
            self.queries = nn.Parameter(torch.empty(len(ASPECTS), hidden))
            nn.init.normal_(self.queries, std=0.02)
            self.classifier = nn.Linear(hidden, 3)  # mỗi khía cạnh: nhac, khen, che
        else:
            raise ValueError(f"Head không hỗ trợ: {head}")

    def forward(self, input_ids, attention_mask):
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(h.dtype)
        if self.head_type == "cls":
            return self.classifier(self.dropout(h[:, 0]))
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
