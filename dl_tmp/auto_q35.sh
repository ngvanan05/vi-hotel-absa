#!/usr/bin/env bash
# Treo máy: chạy độc lập với phiên Claude (setsid nohup). Canh 4 kernel Qwen3.5-9B fold 1–4; kernel nào xong thì tải
# log + fold npz; đủ 5 fold thì gộp runs/qwen35_9b_r3, chấm ghép vào bản 21 và dựng sẵn bản nộp (CHƯA NỘP).
# Log: dl_tmp/auto_q35.log
cd /home/an/Workspace/Learning/KPW/vi-hotel-absa
LOG=dl_tmp/auto_q35.log
PY=.venv/bin/python
K=".venv/bin/kaggle|andrew1805/absa-kpw218-train36|1 scripts/kaggle4|anhxuntrn/absa-kpw218-train25|2 scripts/kaggle4|anhxuntrn/absa-kpw218-train24|3 scripts/kaggle3|huynhtun812/absa-kpw218-train23|4"
log() { echo "$(date '+%d/%m %H:%M') $*" >> $LOG; }
log "bắt đầu canh Qwen3.5 fold 1–4"
for i in $(seq 1 360); do   # tối đa 60 giờ
  left=0
  for x in $K; do
    IFS='|' read cli k f <<< "$x"
    D=$PWD/dl_tmp/q35_f$f
    [ -f $D/done ] && continue
    st=""; for t in 1 2 3; do st=$(timeout 60 $cli kernels status $k 2>&1 | grep -o 'KernelWorkerStatus\.[A-Z]*' | cut -d. -f2); [ -n "$st" ] && break; sleep 20; done
    case "$st" in
      COMPLETE|ERROR|CANCEL*)
        mkdir -p $D
        timeout 1800 $cli kernels output $k -p $D --force --file-pattern '.*\.(log|json|npz)$' >/dev/null 2>&1
        res=$(grep -h "tốt nhất\|Error\|hết giờ\|tràn" $D/logs/*.log 2>/dev/null | tail -2 | tr '\n' ' ')
        log "fold $f ($k) $st: $res"
        touch $D/done ;;
      *) left=$((left + 1)) ;;
    esac
  done
  [ $left -eq 0 ] && break
  sleep 600
done
n=$(ls dl_tmp/q35_f{0,1,2,3,4}/runs/qwen35_9b_r3/fold*.npz 2>/dev/null | wc -l)
log "kết thúc canh: có $n/5 fold"
[ "$n" -lt 5 ] && { log "THIẾU FOLD → chờ Claude xử lý"; echo "CHỜ CLAUDE" >> $LOG; exit 0; }
R=runs/qwen35_9b_r3; mkdir -p $R
cp dl_tmp/q35_f0/runs/qwen35_9b_r3/config.json $R/
for f in 0 1 2 3 4; do cp dl_tmp/q35_f$f/runs/qwen35_9b_r3/fold$f.{npz,json} $R/; done
$PY - >> $LOG 2>&1 <<'EOF'
import numpy as np
from pathlib import Path
R = Path('runs/qwen35_9b_r3'); oof = np.zeros((4688, 21), np.float32); te = 0
for k in range(5):
    d = np.load(R / f'fold{k}.npz'); oof[d['va']] = d['oof']; te = te + d['test'] / 5
assert (oof.sum(1) != 0).all(), "OOF thiếu dòng"
np.save(R / 'oof.npy', oof); np.save(R / 'test_probs.npy', te.astype(np.float32)); print("gộp 5 fold xong")
EOF
{ echo "== chấm ghép Qwen3.5 vào bản 21 (5 fold)"; $PY scripts/part_eval.py $R/fold{0,1,2,3,4}.npz 2>&1 | grep -v Warn; } >> $LOG
for w in 1 2 3; do
  $PY scripts/ens_add.py --base ens_19 --k 12 --add qwen35_9b_r3:$w --save ens_21_q35w$w >> $LOG 2>&1
  $PY scripts/make_submission.py --run ens_21_q35w$w --name 4$((2 + w))_ens21_qwen35x${w}_che07 --che-weight 0.7 2>&1 | tail -2 >> $LOG
done
$PY scripts/ens_add.py --base ens_19 --k 12 --add qwen35_9b_r3:2 --add qwen3_8b_last_v2:1 --save ens_21_q35w2_q3 >> $LOG 2>&1
$PY scripts/make_submission.py --run ens_21_q35w2_q3 --name 46_ens21_qwen35x2_qwen3_che07 --che-weight 0.7 2>&1 | tail -2 >> $LOG
log "XONG: bản 43–46 dựng sẵn trong submissions/ (chưa nộp)"
