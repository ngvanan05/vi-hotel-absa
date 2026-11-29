#!/usr/bin/env bash
# Dựng thư mục nộp giảng viên nop_thay/KPW2.18/ và file nop_thay/KPW2.18.zip từ repo (chạy lại được sau khi đổi bản cuối).
# KHÔNG chép train.csv, test_blind.csv, notebook Kaggle đã dựng (có nhúng dữ liệu), weights (để link Drive, xem WEIGHTS.md).
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=nop_thay/KPW2.18
rm -rf "$OUT" nop_thay/KPW2.18.zip
mkdir -p "$OUT"
EX=(--exclude __pycache__ --exclude '*.pyc' --exclude '.ipynb_checkpoints')
cp submission.ipynb submission.csv HUONG_DAN.md cau_hinh_may.md requirements.txt requirements_llm_gpu.txt WEIGHTS.md "$OUT/"
rsync -aL "${EX[@]}" src scripts configs assets "$OUT/"
rm -f "$OUT/scripts/kaggle"[0-9]* "$OUT/scripts/fetch_q35_jobs.sh" "$OUT/scripts/push_q35_job.sh"   # tiện ích tài khoản Kaggle, không cần
mkdir -p "$OUT/llm_thuc"
rsync -aL "${EX[@]}" --exclude 'outputs_infer*' llm_thuc/v19 "$OUT/llm_thuc/"
mkdir -p "$OUT/runs/ens_19" "$OUT/runs_nho/ens_19" "$OUT/dl_tmp/thuc"
cp runs_nho/ens_19/{oof.npy,test_probs.npy,config.json} "$OUT/runs/ens_19/"
cp runs_nho/ens_19/{oof.npy,test_probs.npy,config.json} "$OUT/runs_nho/ens_19/"
for r in tfidf_lr tfidf_svm phobert_la_e10 phobert_la_e10_aug visobert_la_e15_aug xlmr_large_la_e10 xlmr_large_la_e15 xlmr_large_la_e15_aug xlmr_large_la_e15_aug_synthABD_w; do
  mkdir -p "$OUT/runs_nho/$r"; cp runs_nho/$r/oof.npy "$OUT/runs_nho/$r/"            # OOF cho bảng so sánh trong notebook
done
cp dl_tmp/thuc/thuc_f{0,1,2,3,4}.npz "$OUT/dl_tmp/thuc/"
mkdir -p "$OUT/submissions"
for s in v21z_07_splice_oof 21_ens12_Xavg_che07; do rsync -a "submissions/$s" "$OUT/submissions/"; done
mkdir -p "$OUT/data/aug" "$OUT/docs"
cp data/folds.csv data/score_absa.py data/du_lieu_them.csv data/du_lieu_them_v12.csv data/du_lieu_them_tonghop_abd.csv data/du_lieu_them_bang_chung.csv "$OUT/data/"
cp data/aug/prompt.md data/aug/prompt_v2.md "$OUT/data/aug/"
cp docs/prompt_bang_chung.md docs/prompt_tong_hop.md docs/quy_uoc_nhan.md docs/vi_du_loi.csv "$OUT/docs/"
# an toàn: không được có dữ liệu gốc của giảng viên trong gói
test ! -e "$OUT/data/train.csv" && test ! -e "$OUT/data/test_blind.csv"
! grep -rl --include='*.ipynb' -e 'B64 = ' "$OUT" >/dev/null
(cd nop_thay && zip -q -r KPW2.18.zip KPW2.18)
du -sh "$OUT" nop_thay/KPW2.18.zip
