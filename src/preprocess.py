"""Tiền xử lý văn bản. Không bỏ stopword, dấu câu hay emoji."""
import re
import unicodedata

_REPEAT = re.compile(r"(.)\1{2,}")
_REPEAT_V2 = re.compile(r"([^0-9])\1{2,}")  # v2: không gộp chữ số ("500.000" giữ nguyên, v1 thành "50.0")
_PLACEHOLDER = re.compile(r"(\[(?:ten|so|email|url)\])")

# v2: đưa dấu thanh kiểu cũ (hoà, khoẻ, thuỷ) về kiểu mới (hòa, khỏe, thủy) cho thống nhất.
# "uỳ…" chỉ đổi khi không đứng sau q ("quý" đã đúng, không thành "qúy"). Chạy sau lowercase.
_TONE_MAP = {
    "oà": "òa", "oá": "óa", "oả": "ỏa", "oã": "õa", "oạ": "ọa",
    "oè": "òe", "oé": "óe", "oẻ": "ỏe", "oẽ": "õe", "oẹ": "ọe",
    "uỳ": "ùy", "uý": "úy", "uỷ": "ủy", "uỹ": "ũy", "uỵ": "ụy",
}
_TONE_OA = re.compile("|".join(k for k in _TONE_MAP if k.startswith("o")))
_TONE_UY = re.compile("(?<!q)(" + "|".join(k for k in _TONE_MAP if k.startswith("u")) + ")")


def normalize(text, v2=False):
    """NFC, chữ thường, gộp ký tự lặp từ 3 lần trở lên về 1 ký tự.

    v2 (config norm_v2: true, R5 plan PLAN_R1_R5): không gộp chữ số + chuẩn hóa dấu kiểu cũ/mới.
    Mặc định v1 để mọi run cũ tái lập được."""
    text = unicodedata.normalize("NFC", str(text)).lower()
    if not v2:
        return _REPEAT.sub(r"\1", text)
    text = _REPEAT_V2.sub(r"\1", text)
    text = _TONE_OA.sub(lambda m: _TONE_MAP[m.group(0)], text)
    return _TONE_UY.sub(lambda m: _TONE_MAP[m.group(1)], text)


_TEEN = None


def teencode(text):
    """Thay teencode theo assets/teencode.json (vd "ko" → "không", "ks" → "khách sạn"), theo ranh giới từ.
    Gọi sau normalize(). Chỉ dùng khi config có teencode: true."""
    global _TEEN
    if _TEEN is None:
        import json
        from pathlib import Path

        d = json.loads((Path(__file__).resolve().parents[1] / "assets" / "teencode.json").read_text(encoding="utf-8"))
        d = {k: v for k, v in d.items() if not k.startswith("_")}
        keys = sorted(d, key=len, reverse=True)
        _TEEN = (re.compile(r"(?<![\w*])(" + "|".join(re.escape(k) for k in keys) + r")(?![\w*])"), d)
    pat, d = _TEEN
    return pat.sub(lambda m: d[m.group(1)], text)


def word_segment(text):
    """Tách từ cho PhoBERT (nối âm tiết bằng '_'), giữ nguyên [ten], [so], [email], [url]."""
    from underthesea import word_tokenize

    parts = []
    for piece in _PLACEHOLDER.split(text):
        if not piece.strip():
            continue
        parts.append(piece if _PLACEHOLDER.fullmatch(piece) else word_tokenize(piece, format="text"))
    return " ".join(parts)
