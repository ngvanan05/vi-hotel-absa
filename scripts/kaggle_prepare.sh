#!/usr/bin/env bash
# Tạo thư mục dist/ để upload lên Kaggle. Không upload gì. Dùng: bash scripts/kaggle_prepare.sh <kaggle_username>
set -euo pipefail
USER_NAME="${1:?Thiếu tên tài khoản Kaggle}"
cd "$(dirname "$0")/.."
DATA=dist/kaggle_data; CODE=dist/kaggle_code; KERNEL=dist/kaggle_kernel
rm -rf dist && mkdir -p "$DATA" "$CODE" "$KERNEL"

cp data/train.csv data/test_blind.csv data/folds.csv data/score_absa.py "$DATA"/
cat > "$DATA/dataset-metadata.json" <<EOF
{"title": "absa-kpw218-data", "id": "$USER_NAME/absa-kpw218-data", "licenses": [{"name": "other"}]}
EOF

tar --exclude='__pycache__' -czf "$CODE/code.tgz" src scripts configs
cat > "$CODE/dataset-metadata.json" <<EOF
{"title": "absa-kpw218-code", "id": "$USER_NAME/absa-kpw218-code", "licenses": [{"name": "other"}]}
EOF

cp kaggle/run_train.py "$KERNEL"/
cat > "$KERNEL/kernel-metadata.json" <<EOF
{
  "id": "$USER_NAME/absa-kpw218-train",
  "title": "absa-kpw218-train",
  "code_file": "run_train.py",
  "language": "python",
  "kernel_type": "script",
  "is_private": true,
  "enable_gpu": true,
  "enable_internet": true,
  "dataset_sources": ["$USER_NAME/absa-kpw218-data", "$USER_NAME/absa-kpw218-code"],
  "competition_sources": [],
  "kernel_sources": []
}
EOF
find dist -type f -printf '%s\t%p\n'
