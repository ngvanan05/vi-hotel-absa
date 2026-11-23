#!/usr/bin/env bash
cd /home/an/Workspace/Learning/KPW/vi-hotel-absa
echo "=== $(date '+%d/%m %H:%M') tải lại run cuối"
timeout 7200 bash scripts/fetch_pack.sh scripts/kaggle4 anhxuntrn/absa-kpw218-train14 xlmr_large_la_e10_clause_s7 2>&1 | grep -a -v -i "warning" | tr '\r' '\n' | grep -a -v "%|" | tail -5
echo "=== $(date '+%d/%m %H:%M') HẾT (mã $?)"; du -sh /mnt/dual/vi-hotel-absa/pack21/*
