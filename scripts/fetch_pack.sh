#!/usr/bin/env bash
# Tải weights 5 fold của một run từ output kernel Kaggle, đóng gói gọn (fp16 + cắt từ vựng) vào PACK, rồi xóa bản thô.
# Dùng: bash scripts/fetch_pack.sh <lệnh kaggle> <kernel> <run> [PACK]
#   vd: bash scripts/fetch_pack.sh .venv/bin/kaggle andrew1805/absa-kpw218-train21 xlmr_large_la_e15_aug_synthABD_w_320
# Bản thô (~10 GB/run XLM-R) để tạm ở dl_tmp/w trên /home; chỉ xóa khi bản gói có đủ 5 fold.
set -euo pipefail
CLI="$1"; KERNEL="$2"; RUN="$3"; PACK="${4:-/mnt/dual/vi-hotel-absa/pack21}"
cd "$(dirname "$0")/.."
RAW="dl_tmp/w/${KERNEL##*/}_$RUN"
mkdir -p "$RAW" "$PACK"
if [ -f "$PACK/$RUN/weights/fold4.safetensors" ]; then echo "$RUN: đã có trong $PACK, bỏ qua"; exit 0; fi
"$CLI" kernels output "$KERNEL" -p "$RAW" --file-pattern "$RUN/weights/" >/dev/null
SRC=$(find "$RAW" -type d -path "*$RUN/weights" | head -1)
n=$(ls "$SRC"/fold[0-4].safetensors 2>/dev/null | wc -l)
[ "$n" -eq 5 ] || { echo "$RUN: chỉ tải được $n/5 fold trong $RAW — dừng, KHÔNG xóa gì"; exit 1; }
[ -e "runs/$RUN/weights" ] && { echo "runs/$RUN/weights đã tồn tại — dừng"; exit 1; }
ln -s "$(realpath "$SRC")" "runs/$RUN/weights"
.venv/bin/python scripts/pack_weights.py --runs "$RUN" --out "$PACK"
m=$(ls "$PACK/$RUN/weights"/fold[0-4].safetensors 2>/dev/null | wc -l)
rm "runs/$RUN/weights"
[ "$m" -eq 5 ] || { echo "$RUN: gói chỉ có $m/5 fold — giữ bản thô ở $RAW"; exit 1; }
rm -rf "$RAW"
echo "$RUN: xong, $(du -sh "$PACK/$RUN" | cut -f1) trong $PACK"
