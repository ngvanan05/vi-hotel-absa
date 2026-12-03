#!/usr/bin/env bash
# Dựng nop/dist/KPW2.18.zip theo thông báo nộp bài cập nhật. KHÔNG kèm pkl (link trong docx), train.csv, test_blind.csv.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=nop/dist/KPW2.18; rm -rf nop/dist; mkdir -p "$OUT/ma_nguon/llm_thuc/v19/logs" "$OUT/ma_nguon/scripts" "$OUT/ma_nguon/data"
cp nop/KPW2.18.docx nop/KPW2.18.py nop/requirements.txt nop/HUONG_DAN.md submission.ipynb "$OUT/"
cp submissions/v21w_02_q35/submission.csv "$OUT/submission.csv"
cp llm_thuc/v19/{train_llm.py,infer_llm.py,absa_utils.py,folds.csv} "$OUT/ma_nguon/llm_thuc/v19/"
for t in qwen35_9b_v2 qwen35_9b_v2s2 qwen35_9b_v2s3 qwen35_9b_v2s4; do cp llm_thuc/v19/logs/log_${t}_f[0-4].json "$OUT/ma_nguon/llm_thuc/v19/logs/"; done
cp scripts/{build_pkl.py,make_notebook.py,bao_cao.py} "$OUT/ma_nguon/scripts/"
cp submissions/v21w_02_q35/thresholds.json "$OUT/ma_nguon/data/nguong_21_cot.json"
cp data/folds.csv "$OUT/ma_nguon/data/folds.csv"
# kiểm an toàn
! find "$OUT" -iname "train.csv" -o -iname "test_blind.csv" -o -iname "*.pkl" | grep -q .
! grep -rIlE "(hf_[A-Za-z0-9]{20,}|KGAT_|ghp_[A-Za-z0-9]{20,}|\"key\"\s*:\s*\"[0-9a-f]{20,}|api[_-]?key\s*=)" "$OUT" | grep -q .
(cd nop/dist && zip -qr KPW2.18.zip KPW2.18)
unzip -l nop/dist/KPW2.18.zip | tail -n +4 | head -n -2 | awk '{printf "%8d  %s\n", $1, $4}'
ls -la nop/dist/KPW2.18.zip | awk '{print "ZIP:", $5, "byte"}'
