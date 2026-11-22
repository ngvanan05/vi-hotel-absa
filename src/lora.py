"""LoRA tối giản (Hu và cộng sự, 2021) cho encoder đóng băng, dùng với XLM-R XL (3,5 tỷ tham số).

Mỗi lớp Linear đích: y = W x + b + B·A·dropout(x)·(alpha / r). W, b đóng băng (fp16 khi train trên GPU); A, B được học
(fp32). B khởi tạo bằng 0 nên lúc bắt đầu model giống hệt bản gốc. Tự viết thay vì dùng thư viện peft để bớt một phụ
thuộc khi tái lập.
"""
import math
import re

import torch
import torch.nn.functional as F
from torch import nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float = 0.0, fp32: bool = False):
        super().__init__()
        self.base = base
        self.fp32 = fp32  # tính nhánh LoRA bằng fp32 kể cả trong autocast fp16 (chống tràn số với LLM lớn trên T4)
        self.scale = alpha / r
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        out = self.base(x)
        h = self.drop(x)
        if self.fp32:
            with torch.autocast(h.device.type, enabled=False):
                delta = F.linear(F.linear(h.float(), self.lora_A), self.lora_B) * self.scale
            return out + delta.clamp(-6e4, 6e4).to(out.dtype)
        if not torch.is_autocast_enabled(h.device.type):  # ngoài autocast: tính nhánh LoRA bằng fp32
            h = h.to(self.lora_A.dtype)
        delta = F.linear(F.linear(h, self.lora_A), self.lora_B) * self.scale
        return out + delta.to(out.dtype)


def inject_lora(module: nn.Module, targets, r: int, alpha: float, dropout: float = 0.0, fp32: bool = False) -> int:
    """Thay các nn.Linear nằm trong các lớp encoder (tên chứa ".layer.N." hoặc ".layers.N.") có tên kết thúc bằng một phần tử của targets
    (vd "attention.self.query", "output.dense") bằng LoRALinear. Trả về số lớp đã thay."""
    names = [
        n for n, m in module.named_modules()
        if isinstance(m, nn.Linear) and re.search(r"\.layers?\.\d+\.", f".{n}") and any(n == t or n.endswith("." + t) for t in targets)
    ]
    for n in names:
        parent_name, _, child = n.rpartition(".")
        parent = module.get_submodule(parent_name) if parent_name else module
        setattr(parent, child, LoRALinear(getattr(parent, child), r, alpha, dropout, fp32))
    return len(names)
