#!/usr/bin/env bash
cd /home/an/Workspace/Learning/KPW/vi-hotel-absa
for x in ".venv/bin/kaggle andrew1805/absa-kpw218-train21 xlmr_large_la_e15_aug_synthABD_w_320" ".venv/bin/kaggle andrew1805/absa-kpw218-train22 xlmr_large_la_e15_aug_synthABD_w_s7_320" "scripts/kaggle4 anhxuntrn/absa-kpw218-train12 xlmr_large_la_e15_aug_synthABD_w_s13_320" "scripts/kaggle3 huynhtun812/absa-kpw218-train15 xlmr_large_la_e10_clause" "scripts/kaggle4 anhxuntrn/absa-kpw218-train14 xlmr_large_la_e10_clause_s7"; do
  echo "=== $(date '+%d/%m %H:%M') $x"; bash scripts/fetch_pack.sh $x 2>&1 | grep -v -i warning | tail -3
  df -h /home /mnt/dual | tail -2 | awk '{print $6, "trống", $4}'
done
echo "=== $(date '+%d/%m %H:%M') HẾT"; du -sh /mnt/dual/vi-hotel-absa/pack21/*
