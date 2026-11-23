"""Hàm dùng chung cho bài ABSA 7 khía cạnh (dùng ở mọi notebook).

- Danh sách cột nhãn, chia fold phân tầng đa nhãn cố định seed.
- Chuẩn hóa văn bản nhẹ.
- Đánh giá bằng đúng codebase chấm của giảng viên (score_absa.py).
- Tinh chỉnh ngưỡng theo nhãn, ràng buộc nhac, ước lượng lệch phân bố (EM, Saerens 2002).
"""
import os, random, re, sys, unicodedata
import numpy as np
import pandas as pd

ASPECTS = ["nhan_vien", "sach_se", "vi_tri", "phong", "gia_tri", "an_uong", "tien_nghi"]
COLS = [f"{a}_{s}" for a in ASPECTS for s in ("nhac", "khen", "che")]          # 21 cột, đúng thứ tự train.csv
POL_COLS = [f"{a}_{s}" for a in ASPECTS for s in ("khen", "che")]              # 14 nhãn tính điểm
NHAC_COLS = [f"{a}_nhac" for a in ASPECTS]
SEED = 42


def seed_everything(seed=SEED):
    random.seed(seed); np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def normalize_text(s: str) -> str:
    """Chuẩn hóa nhẹ: NFC unicode, gộp khoảng trắng. Không bỏ dấu, không đổi chữ hoa (mô hình tự xử lý)."""
    s = unicodedata.normalize("NFC", str(s))
    s = re.sub(r"\s+", " ", s).strip()
    return s


# ---------------- chia fold ----------------
def make_folds(df: pd.DataFrame, n_splits=5, seed=SEED) -> np.ndarray:
    """Gán fold 0..n-1 bằng MultilabelStratifiedKFold trên 21 nhãn (giữ tỉ lệ từng nhãn giữa các fold)."""
    from iterstrat.ml_stratifiers import MultilabelStratifiedKFold
    folds = np.full(len(df), -1)
    mskf = MultilabelStratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for k, (_, va) in enumerate(mskf.split(np.zeros(len(df)), df[COLS].values)):
        folds[va] = k
    return folds


# ---------------- ràng buộc & ngưỡng ----------------
def enforce_nhac(pred: pd.DataFrame) -> pd.DataFrame:
    """khen=1 hoặc che=1 thì nhac=1 (đúng quy ước đề)."""
    pred = pred.copy()
    for a in ASPECTS:
        pred[f"{a}_nhac"] = (pred[f"{a}_nhac"] | pred[f"{a}_khen"] | pred[f"{a}_che"]).astype(int)
    return pred


def f1_bin(t, p):
    tp = int((t & p).sum()); fp = int((~t & p).sum()); fn = int((t & ~p).sum())
    return 2 * tp / (2 * tp + fp + fn) if (tp + fp + fn) else np.nan


def tune_thresholds(probs: np.ndarray, y: np.ndarray, grid=None) -> np.ndarray:
    """Ngưỡng tối ưu F1 cho từng cột (probs, y: (n, 21)). Trả về mảng 21 ngưỡng."""
    grid = np.arange(0.05, 0.951, 0.01) if grid is None else grid
    th = np.full(probs.shape[1], 0.5)
    for j in range(probs.shape[1]):
        t = y[:, j].astype(bool)
        scores = [f1_bin(t, probs[:, j] >= g) for g in grid]
        # lấy trung vị của các ngưỡng đạt gần cực đại -> ổn định hơn argmax đơn lẻ
        best = np.nanmax(scores)
        good = grid[np.array(scores) >= best - 1e-3]
        th[j] = float(np.median(good))
    return th


def probs_to_df(probs: np.ndarray, th, ids) -> pd.DataFrame:
    th = np.broadcast_to(np.asarray(th, float), (probs.shape[1],))
    pred = pd.DataFrame((probs >= th).astype(int), columns=COLS)
    pred.insert(0, "id", np.asarray(ids))
    return enforce_nhac(pred)


# ---------------- lệch phân bố (prior shift) ----------------
def em_prior(p: np.ndarray, prior_train: float, n_iter=100, tol=1e-6):
    """EM của Saerens et al. (2002) cho một nhãn nhị phân.
    p: xác suất dương trên tập không nhãn (đã hiệu chỉnh theo phân bố train).
    Trả về (prior ước lượng trên tập mới, xác suất đã điều chỉnh)."""
    p = np.clip(p, 1e-6, 1 - 1e-6)
    pi = prior_train
    for _ in range(n_iter):
        w1, w0 = pi / prior_train, (1 - pi) / (1 - prior_train)
        q = w1 * p / (w1 * p + w0 * (1 - p))
        new = q.mean()
        if abs(new - pi) < tol:
            pi = new; break
        pi = new
    return pi, q


def shift_threshold(th, prior_train, prior_new):
    """Giữ nguyên quyết định trên xác suất đã điều chỉnh theo prior mới  <=>  dịch ngưỡng trên xác suất gốc."""
    logit = lambda x: np.log(x / (1 - x))
    d = logit(prior_new) - logit(prior_train)
    return 1 / (1 + np.exp(-(logit(th) - d)))


# ---------------- đánh giá bằng codebase chấm ----------------
def _score_module(data_dir):
    if data_dir not in sys.path:
        sys.path.insert(0, data_dir)
    import score_absa
    return score_absa


def evaluate(gt: pd.DataFrame, pred: pd.DataFrame, data_dir="data", n_boot=1000, train_path=None, verbose=True):
    """gt, pred: DataFrame có id + 21 cột. Trả về dict report của score_absa (ABSA-F1, CI bootstrap, kappa, MCC...)."""
    sa = _score_module(data_dir)
    gt = gt[["id"] + COLS].reset_index(drop=True)
    pred = pred.set_index("id").loc[gt["id"]].reset_index()[["id"] + COLS]
    r = sa.report(gt, pred, n_boot=n_boot, train_path=train_path)
    if verbose:
        sa.show(r)
    return r


def absa_f1(y: np.ndarray, pred: np.ndarray) -> float:
    """ABSA-F1 nhanh trên mảng (n, 21) – dùng khi dò tham số."""
    idx = [COLS.index(c) for c in POL_COLS]
    return float(np.nanmean([f1_bin(y[:, j].astype(bool), pred[:, j].astype(bool)) for j in idx]))


def per_label_f1(y: np.ndarray, pred: np.ndarray) -> pd.Series:
    return pd.Series({c: f1_bin(y[:, COLS.index(c)].astype(bool), pred[:, COLS.index(c)].astype(bool)) for c in POL_COLS})
