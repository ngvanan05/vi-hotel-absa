"""Tiền xử lý văn bản. Không bỏ stopword, dấu câu hay emoji."""
import re
import unicodedata

_REPEAT = re.compile(r"(.)\1{2,}")
_PLACEHOLDER = re.compile(r"(\[(?:ten|so|email|url)\])")


def normalize(text):
    """NFC, chữ thường, gộp ký tự lặp từ 3 lần trở lên về 1 ký tự."""
    text = unicodedata.normalize("NFC", str(text)).lower()
    return _REPEAT.sub(r"\1", text)


def word_segment(text):
    """Tách từ cho PhoBERT (nối âm tiết bằng '_'), giữ nguyên [ten], [so], [email], [url]."""
    from underthesea import word_tokenize

    parts = []
    for piece in _PLACEHOLDER.split(text):
        if not piece.strip():
            continue
        parts.append(piece if _PLACEHOLDER.fullmatch(piece) else word_tokenize(piece, format="text"))
    return " ".join(parts)
