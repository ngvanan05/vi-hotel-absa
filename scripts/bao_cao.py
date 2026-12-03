"""Số liệu cho submission.ipynb: so sánh mô hình, chỉ số tin cậy, F1 theo khía cạnh, OOF của bản đại diện.

Mọi mô hình được chấm trên CÙNG validation: 4.688 dòng train, dự đoán out-of-fold, ngưỡng từng nhãn chọn LỒNG theo
data/folds.csv (học ngưỡng trên 4 fold, áp vào fold còn lại). Mô hình LLM của Thức train theo cách chia fold riêng
(llm_thuc/v19/folds.csv) — dự đoán OOF của chúng vẫn là out-of-fold trung thực cho từng dòng; ở đây chỉ dùng lại xác suất
OOF đó rồi chọn ngưỡng lồng theo data/folds.csv như mọi mô hình khác.
Không đọc/in text test. Chạy từ gốc repo.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.special import expit, logit

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "llm_thuc/v19"))
import final_v22 as F  # noqa: E402
from final_v19 import GROUPS, group  # noqa: E402
from absa_utils import COLS, enforce_nhac  # noqa: E402

ASPECTS = ["nhan_vien", "sach_se", "vi_tri", "phong", "gia_tri", "an_uong", "tien_nghi"]
TEN = {"nhan_vien": "Nhân viên", "sach_se": "Sạch sẽ", "vi_tri": "Vị trí", "phong": "Phòng",
       "gia_tri": "Giá trị", "an_uong": "Ăn uống", "tien_nghi": "Tiện nghi"}
MAIN = [i for i, c in enumerate(COLS) if not c.endswith("_nhac")]
O = os.path.join(ROOT, "llm_thuc/v19/outputs")

_train = pd.read_csv(os.path.join(ROOT, "data/train.csv"))
Y = _train[COLS].values.astype(int)
FO = pd.read_csv(os.path.join(ROOT, "data/folds.csv")).set_index("id").loc[_train["id"], "fold"].values  # folds nhóm
FT = pd.read_csv(os.path.join(ROOT, "llm_thuc/v19/folds.csv"))["fold"].values                          # folds Thức (đặt dòng OOF LLM)
N = len(Y)
L = lambda p: logit(np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6))  # noqa: E731


def nested(P, che_k=1.0, khen_k=1.0):
    """Dự đoán 0/1 OOF với ngưỡng lồng theo data/folds.csv (cùng thuật toán chọn ngưỡng như final_v22)."""
    pr = np.zeros_like(Y)
    for k in range(5):
        th = F.tune(P[FO != k], Y[FO != k], che_k, khen_k)
        pr[FO == k] = P[FO == k] >= th
    return enforce_nhac(pd.DataFrame(pr, columns=COLS))[COLS].values


def run_oof(name):
    return np.load(os.path.join(ROOT, "runs_nho", name, "oof.npy")).astype(float)


def llm_group(tags):
    return group(tags, O, O, FT, N)[0]


Q3 = ["qwen3_8b_v2", "qwen3_8b_v2s2", "qwen3_8b_v2s3", "qwen3_8b_v3", "qwen3_8b_v3s2"]
Q35 = ["qwen35_9b_v2", "qwen35_9b_v2s2", "qwen35_9b_v2s3", "qwen35_9b_v2s4"]
XL = ["xlmr_la", "xlmr_la_s2"]
Q35_8 = Q35 + ["qwen35_9b_v2s5", "qwen35_9b_v2s6", "qwen35_9b_v2s7", "qwen35_9b_v2s8"]
RULE = ["qwen35_9b_rule"]
# Điểm công khai (220 mẫu) đã nộp trên trang chấm, chỉ ghi các bản dựng đúng công thức ở hàng tương ứng.
PUBLIC = {"Bản 21: ensemble 12 encoder (PhoBERT, XLM-R)": "0,9335 (#24)",
          "BẢN ĐẠI DIỆN #72: Qwen3.5-9B QLoRA (20 adapter)": "0,9465 (#72, #100)",
          "v19: 0,2·Qwen3 + 0,65·Qwen3.5 + 0,15·XLM-R": "0,9389",
          "Qwen3.5 0,55 + Qwen3.5 rule 0,30 + XLM-R 0,15": "0,9388 (#99)",
          "Ghép cột 8 nguồn (#92) — không đóng gói được": "0,9567 (#92)"}


def v19_like(q35_tags=Q35, gw=(0.20, 0.65, 0.15)):
    return gw[0] * llm_group(Q3) + gw[1] * llm_group(q35_tags) + gw[2] * llm_group(XL)


def blend(w_b21, q35_tags=Q35, gw=(0.20, 0.65, 0.15)):
    return (1 - w_b21) * v19_like(q35_tags, gw) + w_b21 * run_oof("ens_19")


def f1s(y, p):
    tp = (y & p).sum(0); fp = ((1 - y) & p).sum(0); fn = (y & (1 - p)).sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), np.nan), tp, fp, fn


def tom_tat(pred, n_boot=300, seed=0):
    """ABSA-F1 (14 nhãn), F1/P/R khen và chê, KTC 95% bootstrap."""
    y, p = Y[:, MAIN], pred[:, MAIN]
    f, tp, fp, fn = f1s(y, p)
    khen = [j for j, i in enumerate(MAIN) if COLS[i].endswith("_khen")]
    che = [j for j, i in enumerate(MAIN) if COLS[i].endswith("_che")]
    pr = lambda J: tp[J].sum() / max(tp[J].sum() + fp[J].sum(), 1)  # noqa: E731 (vi mô theo cực)
    rc = lambda J: tp[J].sum() / max(tp[J].sum() + fn[J].sum(), 1)  # noqa: E731
    rng = np.random.default_rng(seed)
    bs = [np.nanmean(f1s(y[b], p[b])[0]) for b in (rng.integers(0, N, N) for _ in range(n_boot))]
    return {"ABSA-F1": np.nanmean(f), "KTC95 thấp": np.percentile(bs, 2.5), "KTC95 cao": np.percentile(bs, 97.5),
            "F1 khen": np.nanmean(f[khen]), "P khen": pr(khen), "R khen": rc(khen),
            "F1 chê": np.nanmean(f[che]), "P chê": pr(che), "R chê": rc(che)}


def ung_vien():
    """Các mô hình/hướng để so sánh (tên → hàm trả dự đoán OOF 0/1)."""
    return {
        "TF-IDF + LogisticRegression": lambda: nested(run_oof("tfidf_lr")),
        "TF-IDF + LinearSVC": lambda: nested(run_oof("tfidf_svm")),
        "PhoBERT-base + label-attention": lambda: nested(run_oof("phobert_la_e10")),
        "ViSoBERT + label-attention + câu viết lại": lambda: nested(run_oof("visobert_la_e15_aug")),
        "XLM-R-large + label-attention": lambda: nested(run_oof("xlmr_large_la_e10")),
        "Bản 21: ensemble 12 encoder (PhoBERT, XLM-R)": lambda: nested(run_oof("ens_19"), 0.7),
        "XLM-R-large LA, FGM (Thức, 2 seed)": lambda: nested(llm_group(XL)),
        "Qwen3-8B QLoRA (25 adapter)": lambda: nested(llm_group(Q3)),
        "BẢN ĐẠI DIỆN #72: Qwen3.5-9B QLoRA (20 adapter)": lambda: oof_dai_dien(),
        "v19: 0,2·Qwen3 + 0,65·Qwen3.5 + 0,15·XLM-R": lambda: nested(v19_like()),
        "v21: 0,5·v19 + 0,5·bản 21": lambda: nested(blend(0.5)),
        "Qwen3.5 0,55 + Qwen3.5 rule 0,30 + XLM-R 0,15": lambda: nested(0.55 * llm_group(Q35_8) + 0.30 * llm_group(RULE)
                                                                         + 0.15 * llm_group(XL)),
        "Ghép cột 8 nguồn (#92) — không đóng gói được": lambda: oof_92(),
    }


def nguon_oof():
    """Dự đoán OOF 0/1 của các nguồn trong chuỗi ghép tạo bản đại diện (cùng tham số như scripts/reproduce_best.py)."""
    # Lưu ý: final_v22 tự thêm seed Qwen3.5 mới (s7, s8) khi đủ 5 fold; #92 dựng TRƯỚC khi có chúng → ở đây cố định 4 seed v19.
    B21 = run_oof("ens_19")
    q = np.zeros_like(B21)
    for k in range(5):
        d = np.load(os.path.join(ROOT, f"dl_tmp/thuc/thuc_f{k}.npz"))
        q[d["va"]] = d["oof"]
    lq = L(q)
    aug = Q35 + ["qwen35_9b_aug"]
    S = {
        "A": nested(blend(0.4)), "W73": nested(blend(0.4), 1.0, 1.15), "W75": nested(blend(0.4), 0.7, 1.27),
        "C": nested(llm_group(Q35)), "C2": nested(llm_group(Q35), 1.0, 1.27), "Y62": nested(blend(0.45)),
        "F50": nested(blend(0.5)),  # model FULL không có OOF → OOF như bản không FULL
        "X01": nested(blend(0.7)), "X03": nested(blend(0.6), 0.85), "X07": nested(blend(0.4), 0.85),
        "AUG30": nested(blend(0.3, aug)),
        "D": nested(B21, 0.7, 1.27), "D2": nested(B21, 0.5, 1.5),
        "E": nested(expit(0.3 * L(B21) + 0.7 * (lq - lq.mean(0)) / lq.std(0)), 0.7),
    }
    return S


def oof_dai_dien():
    """Bản đại diện #72 (submissions/v21w_02_q35, = KPW2.18.pkl): TB 4 seed Qwen3.5-9B, ngưỡng lồng."""
    return nested(llm_group(Q35))


def oof_92():
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    S = nguon_oof()
    from reproduce_chain import CHAIN  # noqa: E402
    sub = S["A"].copy()
    for step in CHAIN:
        for col, k in step.items():
            sub[:, COLS.index(col)] = S[k][:, COLS.index(col)]
        sub = enforce_nhac(pd.DataFrame(sub, columns=COLS))[COLS].values
    return sub


def bang_so_sanh(n_boot=300):
    rows = []
    for ten, fn in ung_vien().items():
        r = tom_tat(fn(), n_boot)
        r = {"Mô hình / hướng": ten, **{k: round(v, 4) for k, v in r.items()}, "Public (220 mẫu)": PUBLIC.get(ten, "")}
        rows.append(r)
    return pd.DataFrame(rows)


def bang_khia_canh(pred):
    f = f1s(Y, pred)[0]
    rows = [{"Khía cạnh": TEN[a], "F1 khen": f[COLS.index(f"{a}_khen")], "F1 chê": f[COLS.index(f"{a}_che")],
             "F1 nhắc": f[COLS.index(f"{a}_nhac")]} for a in ASPECTS]
    d = pd.DataFrame(rows)
    d["TB khen+chê"] = (d["F1 khen"] + d["F1 chê"]) / 2
    return d.round(4).sort_values("TB khen+chê")


def ghi_oof_csv(pred, path):
    df = pd.DataFrame(pred, columns=COLS)
    df.insert(0, "id", _train["id"].values)
    df.to_csv(path, index=False)
    return path
