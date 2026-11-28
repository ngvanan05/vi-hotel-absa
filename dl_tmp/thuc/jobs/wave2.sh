#!/usr/bin/env bash
# Tài khoản nào xong cả 2 kernel đợt 1 thì đẩy đợt 2 của tài khoản đó; thoát khi mọi kernel (11) xong.
cd "$(dirname "$0")/../../.."
declare -A K=([andrew1805]=.venv/bin/kaggle [huynhtun812]=scripts/kaggle3 [anhxuntrn]=scripts/kaggle4)
declare -A W1=([andrew1805]="q35-full-a q35-v2s5-f23" [huynhtun812]="q35-full-b q35-v2s6-f01" [anhxuntrn]="q35-v2s7-f01 q35-v2s7-f23")
declare -A W2=([andrew1805]="q35-v2s56-f4 q35-v2s8-f01" [huynhtun812]="q35-v2s6-f23 q35-v2s8-f23" [anhxuntrn]="q35-v2s78-f4")
declare -A done2
st() { ${K[$1]} kernels status $1/absa-$2 2>&1 | tail -1 | sed 's/.*KernelWorkerStatus\.//; s/"//g'; }
while true; do
  alldone=1
  for a in andrew1805 huynhtun812 anhxuntrn; do
    s1=""; for j in ${W1[$a]}; do s1+="$j=$(st $a $j) "; done
    echo "$(date +%H:%M) $a đợt1: $s1"
    if [ -z "${done2[$a]}" ]; then
      alldone=0
      if ! echo "$s1" | grep -qE "RUNNING|QUEUED"; then
        for j in ${W2[$a]}; do scripts/push_q35_job.sh $a $j 2>&1 | tail -1; done; done2[$a]=1
      fi
    else
      s2=""; for j in ${W2[$a]}; do s2+="$j=$(st $a $j) "; done; echo "      $a đợt2: $s2"
      echo "$s2" | grep -qE "RUNNING|QUEUED" && alldone=0
    fi
  done
  [ $alldone = 1 ] && break
  sleep 900
done
echo XONG
