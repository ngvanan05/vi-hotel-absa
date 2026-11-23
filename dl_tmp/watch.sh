#!/usr/bin/env bash
# Canh việc dài: thoát (để báo) khi có kernel đổi trạng thái, tải Qwen3.5-0.8B xong, hoặc chuỗi tái lập bản 21 xong.
cd /home/an/Workspace/Learning/KPW/vi-hotel-absa
K=".venv/bin/kaggle:andrew1805/absa-kpw218-train36 .venv/bin/kaggle:andrew1805/absa-kpw218-train37 scripts/kaggle4:anhxuntrn/absa-kpw218-train24 scripts/kaggle3:huynhtun812/absa-kpw218-train23 ${EXTRA_K:-}"
st() { for x in $K; do c=${x%%:*}; k=${x#*:}; s=""; for t in 1 2 3; do s=$(timeout 60 $c kernels status $k 2>&1 | grep -o "KernelWorkerStatus\.[A-Z]*" | cut -d. -f2); [ -n "$s" ] && break; sleep 20; done; echo "$k ${s:-?}"; done; }
base=$(st); echo "$(date '+%d/%m %H:%M') bắt đầu canh:"; echo "$base"
hf0=$(ls /mnt/dual/hf_cache/hub/models--Qwen--Qwen3.5-0.8B/snapshots/*/model*.safetensors 2>/dev/null | wc -l)
for i in $(seq 1 72); do
  sleep 600
  now=$(st)
  if [ "$now" != "$base" ]; then
    ch=$(diff <(echo "$base") <(echo "$now") | grep '^>')
    if echo "$ch" | grep -qE 'COMPLETE|ERROR|CANCEL'; then echo "=== $(date '+%d/%m %H:%M') KERNEL ĐỔI TRẠNG THÁI:"; echo "$ch"; exit 0; fi
    echo "$(date '+%d/%m %H:%M') (chưa xong) $ch"; base=$now
  fi
  if ! pgrep -f repro21.sh >/dev/null && ! grep -q "ĐÃ BÁO" dl_tmp/repro21.log; then echo "=== $(date '+%d/%m %H:%M') TÁI LẬP BẢN 21 XONG"; tail -6 dl_tmp/repro21.log; echo "ĐÃ BÁO" >> dl_tmp/repro21.log; exit 0; fi
  hf=$(ls /mnt/dual/hf_cache/hub/models--Qwen--Qwen3.5-0.8B/snapshots/*/model*.safetensors 2>/dev/null | wc -l)
  if [ "$hf" != "$hf0" ]; then echo "=== $(date '+%d/%m %H:%M') TẢI QWEN3.5-0.8B XONG"; exit 0; fi
done
echo "=== hết 12 giờ canh"
