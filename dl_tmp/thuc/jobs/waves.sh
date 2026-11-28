#!/usr/bin/env bash
# Mỗi tài khoản chạy tuần tự các đợt (≤2 kernel/đợt): khi mọi kernel của đợt hiện tại xong thì đẩy đợt kế. Thoát khi hết.
cd "$(dirname "$0")/../../.."
declare -A K=([andrew1805]=.venv/bin/kaggle [huynhtun812]=scripts/kaggle3 [anhxuntrn]=scripts/kaggle4 [anhsun]=scripts/kaggle6 [hoitrnth]=scripts/kaggle8)
declare -A Q=(
  [andrew1805]="q35-full-a,q35-v2s5-f23|q35-v2s8-f01"
  [huynhtun812]="q35-full-b,q35-v2s6-f01|q35-v2s6-f23,q35-v2s8-f23"
  [anhxuntrn]="q35-v2s7-f01,q35-v2s7-f23|q35-v2s78-f4"
  [anhsun]="q35-rule-f01,q35-rule-f23|q35-v2s5-f23,q35-full-b"
  [hoitrnth]="q35-rule-f4,q35-v2s56-f4|q35-v2s6-f01,q35-v2s7-f23")
# 28/11 23:25: rule-f01, rule-f23 → xuantrananh; rule-f4, v2s56-f4 → anhsun (đẩy tay)
declare -A IDX=([andrew1805]=0 [huynhtun812]=0 [anhxuntrn]=0 [anhsun]=0 [hoitrnth]=0)   # đợt 1 (chỉ số 0) đã đẩy lúc 22:04 28/11
st() { ${K[$1]} kernels status $1/absa-$2 2>&1 | tail -1 | sed 's/.*KernelWorkerStatus\.//; s/"//g'; }
while true; do
  alldone=1
  for a in andrew1805 huynhtun812 anhxuntrn anhsun hoitrnth; do
    IFS='|' read -ra W <<< "${Q[$a]}"; i=${IDX[$a]}
    [ "$i" -ge "${#W[@]}" ] && continue
    alldone=0; s=""
    for j in ${W[$i]//,/ }; do s+="$j=$(st $a $j) "; done
    echo "$(date '+%d/%m %H:%M') $a đợt$((i+1)): $s"
    if ! echo "$s" | grep -qE "RUNNING|QUEUED"; then
      i=$((i+1)); IDX[$a]=$i
      if [ "$i" -lt "${#W[@]}" ]; then for j in ${W[$i]//,/ }; do scripts/push_q35_job.sh $a $j 2>&1 | tail -1; done; fi
    fi
  done
  [ $alldone = 1 ] && break
  sleep 600
done
echo XONG
