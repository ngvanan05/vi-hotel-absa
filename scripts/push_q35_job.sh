#!/usr/bin/env bash
# Đẩy 1 job Qwen3.5 (dựng bởi scripts/make_q35_jobs.py) lên 1 tài khoản Kaggle.
# Dùng: scripts/push_q35_job.sh <tài khoản> <job>      vd: scripts/push_q35_job.sh anhxuntrn q35-v2s6-f01
#       KAGGLE=<lệnh kaggle> scripts/push_q35_job.sh <tài khoản> <job>   (tài khoản khác: haozuize, huynhbango…)
set -euo pipefail
cd "$(dirname "$0")/.."
acc=$1; job=$2
case "$acc" in
  andrew1805) K=${KAGGLE:-.venv/bin/kaggle} ;;
  huynhtun812) K=${KAGGLE:-scripts/kaggle3} ;;
  anhxuntrn) K=${KAGGLE:-scripts/kaggle4} ;;
  xuantrananh) K=${KAGGLE:-scripts/kaggle5} ;;
  anhsun) K=${KAGGLE:-scripts/kaggle6} ;;
  sanhhong) K=${KAGGLE:-scripts/kaggle7} ;;
  hoitrnth) K=${KAGGLE:-scripts/kaggle8} ;;
  *) K=${KAGGLE:?đặt KAGGLE=<lệnh kaggle của tài khoản $acc>} ;;
esac
src=dl_tmp/thuc/jobs/$job
[ -f "$src/kernel-metadata.json" ] || { echo "chưa có $src (chạy python scripts/make_q35_jobs.py)"; exit 1; }
tmp=$(mktemp -d)
cp "$src"/* "$tmp"/
sed -i "s#\"OWNER/#\"$acc/#" "$tmp/kernel-metadata.json"
grep -q "\"$acc/absa-$job\"" "$tmp/kernel-metadata.json"
$K kernels push -p "$tmp"
rm -rf "$tmp"
echo "$(date '+%d/%m %H:%M') $acc $job" >> dl_tmp/thuc/jobs/pushed.log
