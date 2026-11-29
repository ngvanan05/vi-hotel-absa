"""Bản v22 = v21 + seed Qwen3.5-9B v2 mới (s5–s8) + tùy chọn model FULL, model prompt quy ước (rule), hệ số ngưỡng chê.

  Q35_oof  = (1 − rule_w) × TB(seed v2 có đủ 5 fold) + rule_w × rule                 (rule_w = 0: không dùng rule)
  Q35_test = như trên, phần seed v2: (1 − w_full) × TB(model fold) + w_full × TB(model FULL) nếu --full
  P_v19'   = 0,20 × Qwen3-8B + 0,65 × Q35 + 0,15 × XLM-R LA          P = (1 − w_b21) × P_v19' + w_b21 × bản 21
  Ngưỡng riêng từng nhãn trên OOF (như absa_utils.tune_thresholds); nhãn _che có thể nhân hệ số che_k
  (F1 có trọng số 2k·TP / (2k·TP + FP + k·FN), k < 1 → ngưỡng chê cao hơn, hợp test ít lời chê hơn train). k = 1 → đúng v21.

  python final_v22.py --out sub.csv [--w_b21 0.5] [--full --w_full 0.5] [--rule_w 0.3] [--che_k 0.85]
  Đã kiểm: mặc định + chưa có seed mới → đúng submission_v21.csv (0 ô lệch).
"""
import argparse, json, os
from pathlib import Path
import numpy as np, pandas as pd
from absa_utils import COLS, tune_thresholds, enforce_nhac, absa_f1
from final_v19 import GROUPS, group

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
NEW_SEEDS = ["qwen35_9b_v2s5", "qwen35_9b_v2s6", "qwen35_9b_v2s7", "qwen35_9b_v2s8"]
FULL_TAGS = ["qwen35_9b_full", "qwen35_9b_fulls2", "qwen35_9b_fulls3", "qwen35_9b_fulls4"]
RULE_TAG = "qwen35_9b_rule"


def has5(d, t):
    return all(os.path.exists(f"{d}/oof_{t}_f{k}.npy") and os.path.exists(f"{d}/test_{t}_f{k}.npy") for k in range(5))


def tune(P, Y, che_k, khen_k=1.0):
    th = tune_thresholds(P, Y)
    if che_k == 1.0 and khen_k == 1.0:
        return th
    grid = np.arange(0.05, 0.951, 0.01)
    for j, c in enumerate(COLS):
        k = che_k if c.endswith("_che") else khen_k if c.endswith("_khen") else 1.0
        if k == 1.0:
            continue
        che_k_ = k
        t = Y[:, j].astype(bool)
        sc = []
        for g in grid:
            p = P[:, j] >= g
            tp, fp, fn = (t & p).sum(), (~t & p).sum(), (t & ~p).sum()
            sc.append(2 * che_k_ * tp / max(2 * che_k_ * tp + fp + che_k_ * fn, 1e-9))
        sc = np.array(sc)
        th[j] = float(np.median(grid[sc >= sc.max() - 1e-3]))
    return th


def nested(P, Y, fold, che_k, khen_k=1.0):
    pred = np.zeros_like(Y)
    for k in range(5):
        th = tune(P[fold != k], Y[fold != k], che_k, khen_k)
        pred[fold == k] = P[fold == k] >= th
    return absa_f1(Y, enforce_nhac(pd.DataFrame(pred, columns=COLS))[COLS].values)


def blend(a, verbose=True):
    tr = pd.read_csv(a.train)
    fold = pd.read_csv(a.folds)["fold"].values
    Y = tr[COLS].values
    n = len(tr)
    seeds = ([t for t in NEW_SEEDS if has5(a.oof_dir, t)] if a.new_seeds == "auto"
             else [t for t in a.new_seeds.split(",") if t])
    Po, Pt, info = 0, 0, {"seed_moi": seeds}
    gw = dict(zip(GROUPS, map(float, a.gw.split(",")))) if a.gw else {}
    for name, (w, tags) in GROUPS.items():
        w = gw.get(name, w)
        if w == 0:
            continue
        extra = [x for x in a.extra_q35.split(",") if x] if name == "qwen35" else []
        tags = list(tags) + (seeds + extra if name == "qwen35" else [])
        o, t, m = group(tags, a.oof_dir, a.test_dir, fold, n)
        if name == "qwen35":
            if a.full:
                tags_full = FULL_TAGS if a.full_tags == "auto" else [t for t in a.full_tags.split(",") if t]
                fulls = [f"{a.test_dir}/test_{x}_full.npy" for x in tags_full if os.path.exists(f"{a.test_dir}/test_{x}_full.npy")]
                assert a.full_tags == "auto" or len(fulls) == len(tags_full), "thiếu test_*_full.npy"
                assert fulls, "không có test_*_full.npy"
                t = (1 - a.w_full) * t + a.w_full * np.mean([np.load(f) for f in fulls], 0)
                info["full"] = len(fulls)
            if a.rule_w > 0:
                assert has5(a.oof_dir, RULE_TAG), "rule chưa đủ 5 fold"
                ro, rt, _ = group([RULE_TAG], a.oof_dir, a.test_dir, fold, n)
                o, t = (1 - a.rule_w) * o + a.rule_w * ro, (1 - a.rule_w) * t + a.rule_w * rt
        Po, Pt = Po + w * o, Pt + w * t
        info[name] = m
    Bo, Bt = np.load(a.b21_oof), np.load(a.b21_test)
    Po = (1 - a.w_b21) * Po + a.w_b21 * Bo
    Pt = (1 - a.w_b21) * Pt + a.w_b21 * Bt
    cv = nested(Po, Y, fold, a.che_k, a.khen_k)
    th = tune(Po, Y, a.che_k, a.khen_k)
    te = pd.read_csv(a.test, usecols=["id"])
    sub = enforce_nhac(pd.DataFrame((Pt >= th).astype(int), columns=COLS))[COLS]
    sub.insert(0, "id", te["id"].values)
    if verbose:
        print(f"seed Qwen3.5 mới: {seeds} | model test: {info} | OOF lồng {cv:.4f}")
    return cv, sub, th, info


def get_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=str(REPO / "data/train.csv"))
    ap.add_argument("--test", default=str(REPO / "data/test_blind.csv"))
    ap.add_argument("--folds", default=str(HERE / "folds.csv"))   # cách chia của Thức
    ap.add_argument("--oof_dir", default=str(HERE / "outputs"))
    ap.add_argument("--test_dir", default=str(HERE / "outputs"))
    ap.add_argument("--b21_oof", default=str(REPO / "runs_nho/ens_19/oof.npy"))
    ap.add_argument("--b21_test", default=str(REPO / "runs_nho/ens_19/test_probs.npy"))
    ap.add_argument("--w_b21", type=float, default=0.5)
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--w_full", type=float, default=0.5)
    ap.add_argument("--rule_w", type=float, default=0.0)
    ap.add_argument("--che_k", type=float, default=1.0)
    ap.add_argument("--khen_k", type=float, default=1.0, help="trọng số mẫu dương _khen khi chọn ngưỡng (>1: dự đoán khen nhiều hơn)")
    ap.add_argument("--gw", default="", help="trọng số nhóm qwen3,qwen35,xlmr_la thay cho 0,20,0,65,0,15 (vd 0,1,0 = chỉ Qwen3.5)")
    ap.add_argument("--new_seeds", default="auto", help='seed Qwen3.5 thêm vào nhóm: "auto" (mọi seed s5–s8 đủ 5 fold) hoặc danh sách tag, "" = không thêm')
    ap.add_argument("--full_tags", default="auto", help='model FULL dùng với --full: "auto" (mọi file có sẵn) hoặc danh sách tag')
    ap.add_argument("--extra_q35", default="", help="tag thêm vào nhóm Qwen3.5 như 1 seed, vd qwen35_9b_aug (Qwen3.5 + câu viết lại)")
    ap.add_argument("--out", default="submission.csv")
    return ap.parse_args(argv)


if __name__ == "__main__":
    a = get_args()
    cv, sub, th, _ = blend(a)
    sub.to_csv(a.out, index=False)
    json.dump(dict(zip(COLS, map(float, th))), open(os.path.splitext(a.out)[0] + "_thresholds.json", "w"), indent=1)
    print(f"Đã ghi {a.out} ({len(sub)} dòng)")
