"""Quét tổ hợp model vừa ngân sách pickle: chọn trên fold 0-2, báo cáo trên fold 3-4.

Dùng OOF đã lưu (llm_thuc/v19/outputs + runs_nho), không chạy lại model nào.

  - sel  = OOF lồng trên fold {0,1,2}        -> dùng để CHỌN
  - rep  = ngưỡng dò trên fold {0,1,2}, chấm trên fold {3,4} -> ước lượng KHÔNG thiên lệch
  - full = OOF lồng trên cả 5 fold           -> chỉ để so với mốc cũ (0,9302), đã dính chọn lọc

Dung lượng ước tính khi đóng gói bản _full (train 100% dữ liệu), đơn vị GB.

  python scripts/scan_pkl_combo.py
"""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd

REPO = Path(__file__).resolve().parents[1]
V19 = REPO / "llm_thuc/v19"
sys.path.insert(0, str(V19))
from absa_utils import COLS, tune_thresholds, enforce_nhac, absa_f1   # noqa: E402

OOF_DIR = V19 / "outputs"
SEL_FOLDS, REP_FOLDS = {0, 1, 2}, {3, 4}

# ---- chi phí đóng gói (GB), ước tính; base chỉ tính 1 lần cho mỗi kiến trúc ----
BASE_Q35, BASE_Q3 = 6.0, 5.2      # base 4-bit nhúng kèm (không Internet)
LORA = 0.32                        # 1 adapter FULL  (qwen35_9b_full_x2.zip = 0,64 GB / 2)
XLMR_FULL = 0.587                  # 1 model XLM-R-large bản _full
B21_FOLD = 35.0                    # ens_19 = 12 run x 5 fold, KHÔNG có bản _full -> không shippable

Q35 = ["qwen35_9b_v2"] + [f"qwen35_9b_v2s{i}" for i in range(2, 9)]
Q3 = ["qwen3_8b_v2", "qwen3_8b_v2s2", "qwen3_8b_v2s3", "qwen3_8b_v3", "qwen3_8b_v3s2"]
XLMR = ["xlmr_la", "xlmr_la_s2"]
RULE, AUG = "qwen35_9b_rule", "qwen35_9b_aug"


def has5(tag):
    return all((OOF_DIR / f"oof_{tag}_f{k}.npy").exists() for k in range(5))


def oof_of(tags, fold, n):
    """Trung bình OOF của các tag, ghép theo fold -> (n, 21)."""
    tags = [t for t in tags if has5(t)]
    assert tags, "không tag nào đủ 5 fold"
    o = np.zeros((n, len(COLS)), dtype=np.float64)
    for k in range(5):
        o[fold == k] = np.mean([np.load(OOF_DIR / f"oof_{t}_f{k}.npy") for t in tags], 0)
    return o, len(tags)


def score_sel(P, Y, fold):
    """OOF lồng chỉ trong fold 0-2: ngưỡng dò trên 2 fold, chấm fold còn lại."""
    m = np.isin(fold, list(SEL_FOLDS))
    pred = np.zeros((m.sum(), len(COLS)), dtype=int)
    Pm, Ym, fm = P[m], Y[m], fold[m]
    for k in SEL_FOLDS:
        th = tune_thresholds(Pm[fm != k], Ym[fm != k])
        pred[fm == k] = Pm[fm == k] >= th
    return absa_f1(Ym, enforce_nhac(pd.DataFrame(pred, columns=COLS))[COLS].values)


def score_rep(P, Y, fold):
    """Ngưỡng dò trên fold 0-2, chấm trên fold 3-4 (chưa bao giờ dùng để chọn)."""
    s, r = np.isin(fold, list(SEL_FOLDS)), np.isin(fold, list(REP_FOLDS))
    th = tune_thresholds(P[s], Y[s])
    pred = (P[r] >= th).astype(int)
    return absa_f1(Y[r], enforce_nhac(pd.DataFrame(pred, columns=COLS))[COLS].values)


def score_full(P, Y, fold):
    pred = np.zeros_like(Y)
    for k in range(5):
        th = tune_thresholds(P[fold != k], Y[fold != k])
        pred[fold == k] = P[fold == k] >= th
    return absa_f1(Y, enforce_nhac(pd.DataFrame(pred, columns=COLS))[COLS].values)



def paired_boot(Pa, Pb, Y, fold, n_boot=2000, seed=0):
    """Bootstrap ghep cap tren fold 3-4: P(A > B). Nguong deu do tren fold 0-2."""
    s, r = np.isin(fold, list(SEL_FOLDS)), np.isin(fold, list(REP_FOLDS))
    tha, thb = tune_thresholds(Pa[s], Y[s]), tune_thresholds(Pb[s], Y[s])
    Yr = Y[r]
    pa = enforce_nhac(pd.DataFrame((Pa[r] >= tha).astype(int), columns=COLS))[COLS].values
    pb = enforce_nhac(pd.DataFrame((Pb[r] >= thb).astype(int), columns=COLS))[COLS].values
    rng = np.random.default_rng(seed)
    n = len(Yr); d = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        d.append(absa_f1(Yr[i], pa[i]) - absa_f1(Yr[i], pb[i]))
    d = np.array(d)
    return float((d > 0).mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def main():
    tr = pd.read_csv(REPO / "data/train.csv")
    fold = pd.read_csv(V19 / "folds.csv")["fold"].values
    Y = tr[COLS].values
    n = len(tr)

    q35_all, n35 = oof_of(Q35, fold, n)
    q35_1, _ = oof_of(Q35[:1], fold, n)
    q35_2, _ = oof_of(Q35[:2], fold, n)
    q35_4, _ = oof_of(Q35[:4], fold, n)
    q3_all, n3 = oof_of(Q3, fold, n)
    xl, nxl = oof_of(XLMR, fold, n)
    rule, _ = oof_of([RULE], fold, n) if has5(RULE) else (None, 0)
    aug, _ = oof_of([AUG], fold, n) if has5(AUG) else (None, 0)
    b21 = np.load(REPO / "runs_nho/ens_19/oof.npy")
    print(f"thanh phan: Q35 {n35} seed | Q3-8B {n3} | XLM-R LA {nxl} | rule {rule is not None} | aug {aug is not None}")

    C = []   # (ten, P, GB, shippable)
    C.append(("Q35 x1 seed",            q35_1, BASE_Q35 + 1 * LORA, True))
    C.append(("Q35 x2 seed",            q35_2, BASE_Q35 + 2 * LORA, True))
    C.append(("Q35 x4 seed",            q35_4, BASE_Q35 + 4 * LORA, True))
    C.append(("Q35 x8 seed",            q35_all, BASE_Q35 + 8 * LORA, True))
    C.append(("XLM-R LA x2 (rieng)",    xl, 2 * XLMR_FULL, True))
    C.append(("ban 21 ens_19 (rieng)",  b21, B21_FOLD, False))
    C.append(("Q3-8B x5 (rieng)",       q3_all, BASE_Q3 + 5 * LORA, True))

    def mix(parts):
        return sum(w * P for w, P in parts)

    C.append(("Q35x8 .85 + XLMR .15",   mix([(.85, q35_all), (.15, xl)]), BASE_Q35 + 8 * LORA + 2 * XLMR_FULL, True))
    C.append(("Q35x4 .85 + XLMR .15",   mix([(.85, q35_4), (.15, xl)]), BASE_Q35 + 4 * LORA + 2 * XLMR_FULL, True))
    C.append(("Q35x2 .85 + XLMR .15",   mix([(.85, q35_2), (.15, xl)]), BASE_Q35 + 2 * LORA + 2 * XLMR_FULL, True))
    C.append(("Q35x8 .7 + XLMR .3",     mix([(.7, q35_all), (.3, xl)]), BASE_Q35 + 8 * LORA + 2 * XLMR_FULL, True))
    v19 = mix([(.20, q3_all), (.65, q35_all), (.15, xl)])
    C.append(("v19 (Q3 .2/Q35 .65/XL .15)", v19, BASE_Q35 + 8 * LORA + BASE_Q3 + 5 * LORA + 2 * XLMR_FULL, True))
    C.append(("moc A: v19 .6 + b21 .4",  mix([(.6, v19), (.4, b21)]), 99.0, False))
    C.append(("v19 .8 + b21 .2",         mix([(.8, v19), (.2, b21)]), 99.0, False))
    if rule is not None:
        q35r = .7 * q35_all + .3 * rule
        C.append(("Q35x8 .7+rule .3",    q35r, BASE_Q35 + 9 * LORA, True))
        C.append(("(Q35+rule) .85 + XLMR .15", mix([(.85, q35r), (.15, xl)]), BASE_Q35 + 9 * LORA + 2 * XLMR_FULL, True))
    if aug is not None:
        q35a = .8 * q35_all + .2 * aug
        C.append(("Q35x8 .8+aug .2",     q35a, BASE_Q35 + 9 * LORA, True))
        C.append(("(Q35+aug) .85 + XLMR .15", mix([(.85, q35a), (.15, xl)]), BASE_Q35 + 9 * LORA + 2 * XLMR_FULL, True))

    rows = []
    for name, P, gb, ship in C:
        rows.append(dict(ten=name, sel=score_sel(P, Y, fold), rep=score_rep(P, Y, fold),
                         full=score_full(P, Y, fold), GB=gb, ship="co" if ship else "KHONG"))
        print(f"  {name:38s} sel {rows[-1]['sel']:.4f}  rep {rows[-1]['rep']:.4f}  full {rows[-1]['full']:.4f}  {gb:5.1f} GB  {rows[-1]['ship']}")
    df = pd.DataFrame(rows).sort_values("sel", ascending=False)
    out = REPO / "docs/scan_pkl_combo.csv"
    df.to_csv(out, index=False, float_format="%.4f")
    print(f"\n{df.to_string(index=False)}\nDa ghi {out}")

    best = {n: P for n, P, g, sh in C}
    top = [t for t in df["ten"].tolist() if t in best][:5]
    base = "moc A: v19 .6 + b21 .4"
    print(f"\nBootstrap ghep cap tren fold 3-4 (2000 lan), so voi '{base}':")
    for t in top:
        if t == base:
            continue
        p, lo, hi = paired_boot(best[t], best[base], Y, fold)
        print(f"  {t:34s} P(hon moc A) {p:.3f}   hieu CI95 [{lo:+.4f}; {hi:+.4f}]")
    print("\nSo cap trong nhom ung vien shippable:")
    ship = [t for t in df[df["ship"] == "co"]["ten"].tolist()][:4]
    for t in ship[1:]:
        p, lo, hi = paired_boot(best[ship[0]], best[t], Y, fold)
        print(f"  {ship[0]:30s} vs {t:30s} P(1>2) {p:.3f}  CI95 [{lo:+.4f}; {hi:+.4f}]")


if __name__ == "__main__":
    main()
