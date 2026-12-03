"""Chấm lại ứng viên dưới phân bố nhãn GIỐNG TEST (label shift), chọn fold 0-2 / báo cáo fold 3-4.

Tỷ lệ dương của test = số dương trên public suy từ P/R đã công bố (docs/KET_QUA.md mục 1.2, không đọc test).
Trọng số dòng OOF tìm bằng IPF (raking) cho khớp 14 tỷ lệ biên; F1 tính có trọng số.
So 2 cách chọn ngưỡng: thường (không trọng số) vs có trọng số (ngưỡng hợp test).

  python scripts/scan_shift.py
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts")); sys.path.insert(0, str(REPO / "llm_thuc/v19"))
from scan_pkl_combo import oof_of, Q35, Q3, XLMR, RULE, AUG, SEL_FOLDS, REP_FOLDS   # noqa: E402
from absa_utils import COLS                                                          # noqa: E402

MAIN = [c for c in COLS if not c.endswith("_nhac")]
PUB_POS = dict(nhan_vien_khen=123, nhan_vien_che=23, sach_se_khen=76, sach_se_che=14, vi_tri_khen=79, vi_tri_che=11,
               phong_khen=80, phong_che=39, gia_tri_khen=42, gia_tri_che=8, an_uong_khen=51, an_uong_che=23,
               tien_nghi_khen=46, tien_nghi_che=25)
N_PUB = 220
GRID = np.arange(0.05, 0.951, 0.01)


def ipf(Y, target, iters=200):
    w = np.ones(len(Y))
    J = [COLS.index(c) for c in MAIN]
    for _ in range(iters):
        for j, c in zip(J, MAIN):
            t = Y[:, j].astype(bool); cur = w[t].sum() / w.sum(); tg = target[c]
            w[t] *= tg / cur; w[~t] *= (1 - tg) / (1 - cur)
    return w / w.mean()


def wf1(t, p, w):
    tp, fp, fn = w[t & p].sum(), w[~t & p].sum(), w[t & ~p].sum()
    return 2 * tp / (2 * tp + fp + fn) if (tp + fp + fn) > 0 else np.nan


def tune(P, Y, w):
    th = np.full(len(COLS), 0.5)
    for c in MAIN:
        j = COLS.index(c); t = Y[:, j].astype(bool)
        s = np.array([wf1(t, P[:, j] >= g, w) for g in GRID])
        th[j] = float(np.median(GRID[s >= np.nanmax(s) - 1e-3]))
    return th


def score(P, Y, w, th):
    return float(np.nanmean([wf1(Y[:, COLS.index(c)].astype(bool), P[:, COLS.index(c)] >= th[COLS.index(c)], w) for c in MAIN]))


def rep(P, Y, fold, w_eval, w_tune):
    s, r = np.isin(fold, list(SEL_FOLDS)), np.isin(fold, list(REP_FOLDS))
    th = tune(P[s], Y[s], w_tune[s])
    return score(P[r], Y[r], w_eval[r], th)


def main():
    tr = pd.read_csv(REPO / "data/train.csv"); fold = pd.read_csv(REPO / "llm_thuc/v19/folds.csv")["fold"].values
    Y = tr[COLS].values; n = len(tr)
    target = {c: PUB_POS[c] / N_PUB for c in MAIN}
    w = ipf(Y, target); one = np.ones(n)
    ess = w.sum() ** 2 / (w ** 2).sum()
    print("ty le duong  train -> test (sau IPF):")
    for c in MAIN:
        j = COLS.index(c)
        print(f"  {c:16s} {Y[:, j].mean():.3f} -> {(w * Y[:, j]).sum() / w.sum():.3f} (dich {target[c]:.3f})")
    print(f"co mau hieu dung: {ess:.0f}/{n}\n")

    q35, _ = oof_of(Q35, fold, n); rule, _ = oof_of([RULE], fold, n); xl, _ = oof_of(XLMR, fold, n)
    q3, _ = oof_of(Q3, fold, n); aug, _ = oof_of([AUG], fold, n)
    b21 = np.load(REPO / "runs_nho/ens_19/oof.npy")
    v19 = .2 * q3 + .65 * q35 + .15 * xl
    C = {
        "Q35 x8": q35,
        "Q35 .55 rule .30 XL .15 (chot)": .55 * q35 + .3 * rule + .15 * xl,
        "Q35 .70 rule .30": .7 * q35 + .3 * rule,
        "Q35 .85 XL .15": .85 * q35 + .15 * xl,
        "v19": v19,
        "moc A v19 .6 b21 .4 (#55)": .6 * v19 + .4 * b21,
        "v19 .5 b21 .5": .5 * v19 + .5 * b21,
        "v19 .3 b21 .7": .3 * v19 + .3 * 0 + .7 * b21,
        "b21 rieng": b21,
        "XLM-R rieng": xl,
    }
    print(f"{'ung vien':34s} {'rep thuong':>10s} {'rep~test':>9s} {'rep~test+nguong test':>21s}")
    rows = []
    for k, P in C.items():
        a = rep(P, Y, fold, one, one); b = rep(P, Y, fold, w, one); c_ = rep(P, Y, fold, w, w)
        rows.append((k, a, b, c_))
        print(f"{k:34s} {a:10.4f} {b:9.4f} {c_:21.4f}")
    pd.DataFrame(rows, columns=["ung_vien", "rep_train", "rep_test_shift", "rep_test_shift_nguong_w"]).to_csv(
        REPO / "docs/scan_shift.csv", index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
