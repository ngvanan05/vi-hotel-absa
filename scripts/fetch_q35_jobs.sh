#!/usr/bin/env bash
# Tải oof/test/log của các job Qwen3.5 đã COMPLETE (theo dl_tmp/thuc/jobs/pushed.log) vào llm_thuc/v19/outputs + logs.
# Dùng: scripts/fetch_q35_jobs.sh      (bỏ qua job đã tải; job chưa xong thì báo trạng thái)
cd "$(dirname "$0")/.."
declare -A K=([andrew1805]=.venv/bin/kaggle [huynhtun812]=scripts/kaggle3 [anhxuntrn]=scripts/kaggle4 [xuantrananh]=scripts/kaggle5 [anhsun]=scripts/kaggle6 [sanhhong]=scripts/kaggle7 [hoitrnth]=scripts/kaggle8)
R=$PWD
while read -r _ _ acc job; do
  [ -n "${K[$acc]}" ] || continue
  d=$R/dl_tmp/thuc/out_$job
  [ -f "$d/.done" ] && continue
  s=$(${K[$acc]} kernels status $acc/absa-$job 2>&1 | tail -1 | sed 's/.*KernelWorkerStatus\.//; s/"//g')
  if [ "$s" != "COMPLETE" ]; then echo "$acc/$job: $s"; continue; fi
  mkdir -p "$d"
  ${K[$acc]} kernels output $acc/absa-$job -p "$d" --file-pattern '.*(oof|test|log)_.*\.(npy|json)$' >/dev/null 2>&1
  n=$(find "$d" -name 'test_*.npy' | wc -l)
  find "$d" -name '*.npy' -exec cp {} llm_thuc/v19/outputs/ \;
  find "$d" -name 'log_*.json' -exec cp {} llm_thuc/v19/logs/ \;
  echo "$acc/$job: COMPLETE, $n file test"; [ "$n" -gt 0 ] && touch "$d/.done"
done < dl_tmp/thuc/jobs/pushed.log
