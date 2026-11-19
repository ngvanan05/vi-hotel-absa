"""Đọc/ghi weights gọn để nộp: fp16 + cắt bảng từ vựng.

Bảng embedding từ (XLM-R 250k dòng, PhoBERT 64k dòng) chiếm ~46% / ~36% tham số, nhưng suy luận chỉ tra các dòng của
token xuất hiện trong input. File gọn chỉ lưu các dòng đó (`<khóa>__rows`), số thứ tự dòng (`<khóa>__ids`) và kích
thước gốc (`<khóa>__shape`). Khi nạp, dựng lại ma trận đủ kích thước, dòng không lưu = 0. Với đúng các input đã dùng
để chọn dòng (test + train), mọi phép tính giống hệt nên dự đoán không đổi.
"""
import torch
from safetensors.torch import load_file, save_file

EMB_KEY = "encoder.embeddings.word_embeddings.weight"


def load_weights(path, device="cpu"):
    """Nạp file weights thường hoặc file gọn (tự nhận dạng)."""
    sd = load_file(str(path), device=str(device))
    for key in [k for k in sd if k.endswith("__ids")]:
        base = key.removesuffix("__ids")
        ids, rows = sd.pop(key), sd.pop(base + "__rows")
        shape = tuple(int(x) for x in sd.pop(base + "__shape").tolist())
        full = torch.zeros(shape, dtype=rows.dtype, device=rows.device)
        full[ids] = rows
        sd[base] = full
    return sd


def save_compact(sd, keep_ids, path, half=True):
    """Ghi file gọn: tensor số thực → fp16 (nếu half), bảng từ vựng chỉ giữ các dòng keep_ids."""
    out = {}
    for k, v in sd.items():
        v = v.half() if half and v.is_floating_point() else v
        if k == EMB_KEY:
            ids = torch.as_tensor(sorted(set(int(i) for i in keep_ids)), dtype=torch.int64)
            out[k + "__ids"] = ids
            out[k + "__rows"] = v[ids].contiguous()
            out[k + "__shape"] = torch.tensor(list(v.shape), dtype=torch.int64)
        else:
            out[k] = v.contiguous()
    save_file(out, str(path))
