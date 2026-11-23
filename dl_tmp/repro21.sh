#!/usr/bin/env bash
# Tái lập bản 21: chờ tải run cuối → đóng gói 3 run thô → gói tổng pack_b21 → reproduce.py --ref
cd /home/an/Workspace/Learning/KPW/vi-hotel-absa
R=/home/an/Workspace/Learning/KPW/vi-hotel-absa
echo "=== $(date '+%d/%m %H:%M') chờ tải run cuối"
while pgrep -f fetch_last.sh >/dev/null; do sleep 60; done
ls /mnt/dual/vi-hotel-absa/pack21/xlmr_large_la_e10_clause_s7/weights/fold4.safetensors >/dev/null 2>&1 || { echo "!! run cuối chưa đóng gói được — dừng"; exit 1; }
echo "=== $(date '+%d/%m %H:%M') đóng gói 3 run thô vào dl_tmp/pack21b"
.venv/bin/python scripts/pack_weights.py --runs xlmr_large_la_e15_aug_synthABD_w xlmr_large_la_e15_aug_synthABD_w_full \
  xlmr_large_aq2_e5_aug_w xlmr_large_aq2_e5_aug_w_full xlmr_large_la_e15_aug12_v2 xlmr_large_la_e15_aug12_v2_full \
  --out $R/dl_tmp/pack21b 2>&1 | grep -a -v -i warn | grep -a "giữ" || { echo "!! đóng gói lỗi"; exit 1; }
echo "=== $(date '+%d/%m %H:%M') dựng gói tổng dl_tmp/pack_b21"
P=$R/dl_tmp/pack_b21; rm -rf $P; mkdir -p $P
for n in phobert_la_e10_aug xlmr_large_mean_e10 xlmr_large_la_e10 xlmr_large_la_e15_s7; do
  ln -s /mnt/dual/vi-hotel-absa/pack05/$n $P/$n; ln -s /mnt/dual/vi-hotel-absa/pack05/${n}_full $P/${n}_full; done
for n in xlmr_large_la_e15_aug_synthABD_w_320 xlmr_large_la_e15_aug_synthABD_w_s7_320 xlmr_large_la_e15_aug_synthABD_w_s13_320 \
         phobert_la_e10_clause xlmr_large_la_e10_clause xlmr_large_la_e10_clause_s7; do ln -s /mnt/dual/vi-hotel-absa/pack21/$n $P/$n; done
for n in xlmr_large_la_e15_aug_synthABD_w xlmr_large_aq2_e5_aug_w xlmr_large_la_e15_aug12_v2; do
  ln -s $R/dl_tmp/pack21b/$n $P/$n; ln -s $R/dl_tmp/pack21b/${n}_full $P/${n}_full; done
mkdir -p $P/xlmr_large_la_e10_clause_avg2; cp runs/xlmr_large_la_e10_clause_avg2/{oof.npy,config.json} $P/xlmr_large_la_e10_clause_avg2/
ls $P | wc -l
echo "=== $(date '+%d/%m %H:%M') chạy reproduce.py (GPU laptop)"
.venv/bin/python scripts/reproduce.py --pack $P --ensemble submissions/21_ens12_Xavg_che07/ensemble.json \
  --ref submissions/21_ens12_Xavg_che07/submission.csv --out $R/dl_tmp/repro21_out 2>&1 | grep -a -v -i "warn\|Loading weights"
echo "=== $(date '+%d/%m %H:%M') HẾT (mã ${PIPESTATUS[0]})"; du -sh $R/dl_tmp/pack21b
