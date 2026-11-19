"""S2b: đổi đoạn bằng chứng (data/du_lieu_them_bang_chung.csv) thành nhãn mức token cho loss phụ.

Không dùng offset của tokenizer (PhoBERT là tokenizer chậm, không có offset). Thay vào đó so khớp ở mức "lõi" ký tự:
bỏ mọi khoảng trắng và '_' (nối âm tiết của bước tách từ), rồi lần lượt khớp từng token (đã bỏ '@@', '▁') vào lõi của
text đã chuẩn hóa. Cụm bằng chứng được chuẩn hóa giống text rồi tìm trong text đã chuẩn hóa.

Kênh: 14 nhãn chính theo thứ tự MAIN_LABELS. Mặt nạ kênh theo từng dòng:
- dòng không có trong bộ đánh dấu (câu viết lại, câu tổng hợp, 11 id nhận dạng): che hết;
- ô âm (nhãn = 0): mọi token nhãn 0, có tính loss;
- ô dương có ≥ 1 cụm đã định vị được: token chồng lên cụm nhãn 1, còn lại 0;
- ô dương không có cụm nào định vị được: che (không biết token nào).
"""
import re

import numpy as np
import pandas as pd

from .constants import DATA_DIR, MAIN_LABELS
from .preprocess import normalize

_DROP = re.compile(r"[\s_]")


def _core(s):
    return _DROP.sub("", s)


def token_ranges(tok, ids, core):
    """Khoảng [a, b) trên lõi cho từng token; (-1, -1) cho token đặc biệt hoặc không khớp."""
    special = set(tok.all_special_ids)
    out, pos = [], 0
    for t, piece in zip(ids, tok.convert_ids_to_tokens(ids)):
        if t in special and t != tok.unk_token_id and not piece.startswith("["):
            out.append((-1, -1))
            continue
        p = _core(piece.replace("@@", "").replace("▁", "").replace("Ġ", ""))
        if not p or t == tok.unk_token_id:
            out.append((-1, -1))
            continue
        if core.startswith(p, pos):
            a = pos
        else:  # lệch (token <unk>, chuẩn hóa của tokenizer): tìm lại trong cửa sổ ngắn phía trước
            a = core.find(p, pos, pos + len(p) + 20)
            if a < 0:
                out.append((-1, -1))
                continue
        out.append((a, a + len(p)))
        pos = a + len(p)
    return out


def span_core_range(text_norm, span, approx):
    """Vị trí cụm (đã chuẩn hóa) trong text đã chuẩn hóa → khoảng trên lõi; None nếu không tìm thấy."""
    s = normalize(span).strip()
    if not s:
        return None
    a = text_norm.find(s, max(0, approx - 5))
    if a < 0:
        a = text_norm.find(s)
    if a < 0:
        return None
    a_core = len(_core(text_norm[:a]))
    return a_core, a_core + len(_core(s))


def build_targets(df, n_rows, ids, tok, path=None):
    """→ (pos, chan_mask, stats). pos[i]: mảng (k, 2) [chỉ số token, kênh] nhãn 1 của dòng i; chan_mask (n_rows, 14) bool.

    df: train gốc (các dòng 0..len(df)-1 trong ids); n_rows: tổng số dòng trong ids (gồm dữ liệu thêm).
    """
    ev = pd.read_csv(path or DATA_DIR / "du_lieu_them_bang_chung.csv")
    ev_by_id = {k: g for k, g in ev.groupby("id")}
    chan = {c: j for j, c in enumerate(MAIN_LABELS)}
    y = df[MAIN_LABELS].to_numpy()
    pos = [np.zeros((0, 2), dtype=np.int64) for _ in range(n_rows)]
    mask = np.zeros((n_rows, len(MAIN_LABELS)), dtype=bool)
    n_span, n_found, n_tok_hit = 0, 0, 0
    for i, rid in enumerate(df["id"]):
        has_pos = y[i].any()
        if has_pos and rid not in ev_by_id:
            continue  # không đánh dấu (nhận dạng) hoặc agent không trả kết quả: che hết
        mask[i] = y[i] == 0
        if not has_pos:
            continue
        text_norm = normalize(df["text"].iat[i])
        core = _core(text_norm)
        ranges = token_ranges(tok, ids[i], core)
        hits = []
        for r in ev_by_id[rid].itertuples():
            j = chan[f"{r.khia_canh}_{r.loai}"]
            n_span += 1
            approx = len(normalize(df["text"].iat[i][: int(r.bat_dau)]))
            cr = span_core_range(text_norm, r.trich, approx)
            if cr is None:
                continue
            n_found += 1
            toks = [t for t, (a, b) in enumerate(ranges) if a >= 0 and a < cr[1] and b > cr[0]]
            if toks:
                n_tok_hit += 1
                hits += [(t, j) for t in toks]
                mask[i, j] = True
        if hits:
            pos[i] = np.array(sorted(set(hits)), dtype=np.int64)
    stats = {"spans": n_span, "found": n_found, "token_hit": n_tok_hit, "rows_masked_any": int(mask[: len(df)].any(1).sum()),
             "cells_used": int(mask.sum())}
    return pos, mask, stats


def dense_batch(pos, mask, rows, seq_len):
    """Nhãn (B, T, 14) và mặt nạ kênh (B, 14) cho một batch (rows = chỉ số dòng trong ids)."""
    tgt = np.zeros((len(rows), seq_len, len(MAIN_LABELS)), dtype=np.float32)
    for b, r in enumerate(rows):
        p = pos[r]
        if len(p):
            p = p[p[:, 0] < seq_len]
            tgt[b, p[:, 0], p[:, 1]] = 1.0
    return tgt, mask[rows]
