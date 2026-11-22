# Nhật ký kết quả — KPW2.18 ABSA

Một chỗ gom mọi kết quả: các lần nộp, từng run train, các lần ghép ensemble và kết luận. Các bảng có cặp
`<!-- AUTO:... -->` do `python scripts/ket_qua.py` sinh lại. Nguồn số liệu: `submissions/public_summary.csv`,
`submissions/public_scores.csv` (chép tay từ trang chấm sau mỗi lần nộp), `runs/*/oof.npy`, `runs/*/fold*.json`,
`experiments.csv`. Phần viết tay (mục 0, 1.4, 3, 4) cập nhật khi có kết quả mới. Kế hoạch: `docs/PLAN.md`; log theo giờ: `docs/overnight.md`.

**Cách thêm kết quả mới:**
- Sau mỗi lần nộp: thêm 1 dòng vào `public_summary.csv` và 7 dòng vào `public_scores.csv`, ghi điểm vào `submissions/<NN>/NOTE.md`, rồi chạy `python scripts/ket_qua.py`.
- Sau mỗi run train: thêm 1 dòng vào `experiments.csv`, rồi chạy lại script.

## 0. Tóm tắt (cập nhật 19/11/2026)

| | Giá trị |
|---|---|
| Bản đại diện (public cao nhất) | **`21_ens12_Xavg_che07`: public 0,9335** (lần #24, 19/11), CV nested 0,9221 = ens_17 + R4 XLM-R mệnh đề 2 seed + chê ×0,7. Tái lập: **ĐÃ, 0/10.248 ô lệch** (22/11, gói dl_tmp/pack_b21, GPU laptop) |
| CV cao nhất đã nộp | `07_ens4_greedy`: CV 0,9218, public 0,9180 · `06_ens6_abd_aq2w`: CV 0,9216, public 0,9208 · bản cũ 05: 0,9187/0,9210 |
| Model đơn tốt nhất | `xlmr_large_la_e15_aug_synthABD(_w)`: CV 0,9144–0,9148 |
| Trần ước tính | ~0,922 (ensemble), ~0,925–0,93 (giới hạn do nhãn train không nhất quán) |
| Số lần nộp | 11 (không giới hạn — user xác nhận 16/11). #9 = 10_ens7_aug12v2 0,9240; #11 = 08_ens10_che07 0,9260. #8 (0,8999, 14/11) và #10 (0,9240, 16/11) do THÀNH VIÊN KHÁC nộp, file không nằm trong repo — không được để lần nộp ngoài repo vượt bản đại diện (sẽ không tái lập được) |

## 1. Các lần nộp

<!-- AUTO:public -->
| Lần | Bản | Thời gian | Public | CV nested | Public − CV | F1 khen | F1 chê | P | R | Acc | Kappa |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `02_ens_phobertla_xlmrlarge` | 2026-11-10 07:43:36 | **0,9102** | 0,9098 | +0,0004 | 0,950 | 0,870 | 0,916 | 0,908 | 0,974 | 0,893 |
| 2 | `04_ens6` | 2026-11-10 13:57:49 | **0,9199** | 0,9173 | +0,0026 | 0,951 | 0,889 | 0,911 | 0,931 | 0,978 | 0,905 |
| 3 | `05_ens6_full` | 2026-11-11 00:22:43 | **0,9210** | 0,9187 | +0,0023 | 0,953 | 0,889 | 0,912 | 0,933 | 0,978 | 0,906 |
| 4 | `06_ens6_abd_aq2w` | 2026-11-12 10:36:09 | **0,9208** | 0,9216 | -0,0008 | 0,949 | 0,893 | 0,915 | 0,930 | 0,977 | 0,905 |
| 5 | `07_ens4_greedy` | 2026-11-12 14:28:50 | **0,9180** | 0,9218 | -0,0038 | 0,949 | 0,887 | 0,924 | 0,918 | 0,976 | 0,902 |
| 6 | `05_ens6_full (tái lập từ pack05)` | 2026-11-12 23:21:39 | **0,9210** | 0,9187 | +0,0023 | 0,953 | 0,889 | 0,912 | 0,933 | 0,978 | 0,906 |
| 7 | `09_v4_ens8` | 2026-11-14 11:12:24 | **0,9175** | 0,9214 | -0,0039 | 0,947 | 0,887 | 0,909 | 0,930 | 0,976 | 0,901 |
| 9 | `10_ens7_aug12v2` | 2026-11-16 23:50:22 | **0,9240** | 0,9210 | +0,0030 | 0,950 | 0,898 | 0,927 | 0,925 | 0,977 | 0,908 |
| 11 | `08_ens10_che07` | 2026-11-16 23:51:36 | **0,9260** | 0,9188 | +0,0072 | 0,949 | 0,903 | 0,933 | 0,923 | 0,977 | 0,911 |
| 12 | `11_ens12_che07` | 2026-11-16 23:54:29 | **0,9240** | 0,9201 | +0,0039 | 0,950 | 0,898 | 0,927 | 0,925 | 0,977 | 0,908 |
| 13 | `12_ens10_che05` | 2026-11-16 23:59:10 | **0,9178** | 0,9164 | +0,0014 | 0,949 | 0,887 | 0,942 | 0,899 | 0,977 | 0,902 |
| 14 | `13_ens8_aug12v2_320` | 2026-11-17 09:11:58 | **0,9194** | 0,9214 | -0,0020 | 0,951 | 0,888 | 0,918 | 0,925 | 0,977 | 0,904 |
| 17 | `14_ens9_tripple320` | 2026-11-17 09:14:00 | **0,9195** | 0,9213 | -0,0018 | 0,949 | 0,890 | 0,917 | 0,926 | 0,977 | 0,904 |
| 18 | `17_ens8_s7A` | 2026-11-17 21:41:12 | **0,9170** | 0,9225 | -0,0055 | 0,952 | 0,882 | 0,907 | 0,931 | 0,976 | 0,901 |
| 19 | `16_ens10_abd3v_che07` | 2026-11-17 21:41:58 | **0,9151** | 0,9218 | -0,0067 | 0,948 | 0,882 | 0,910 | 0,923 | 0,976 | 0,899 |
| 20 | `15_ens10_abd3v` | 2026-11-17 21:42:30 | **0,9137** | 0,9230 | -0,0093 | 0,948 | 0,879 | 0,907 | 0,923 | 0,975 | 0,897 |
| 21 | `18_ens11_clause` | 2026-11-18 00:36:38 | **0,9251** | 0,9237 | +0,0014 | 0,948 | 0,902 | 0,923 | 0,931 | 0,977 | 0,909 |
| 22 | `19_ens11_clause_che07` | 2026-11-18 00:38:25 | **0,9308** | 0,9235 | +0,0073 | 0,948 | 0,913 | 0,934 | 0,931 | 0,978 | 0,916 |
| 23 | `20_ens11_Xavg_che07` | 2026-11-19 16:31:54 | **0,9288** | 0,9219 | +0,0069 |  |  |  |  |  |  |
| 24 | `21_ens12_Xavg_che07` | 2026-11-19 16:32:25 | **0,9335** | 0,9221 | +0,0114 | 0,949 | 0,918 | 0,938 | 0,932 | 0,979 | 0,919 |
| 25 | `22_ens12_sent_che07` | 2026-11-19 16:33:54 | **0,9282** | 0,9210 | +0,0072 | 0,950 | 0,906 | 0,926 | 0,932 | 0,978 | 0,913 |
| 26 | `23_ens13_R4x3_che07` | 2026-11-19 16:43:11 | **0,9322** | 0,9216 | +0,0106 | 0,949 | 0,915 | 0,936 | 0,931 | 0,979 | 0,918 |
| 27 | `24_ens12_cl3_Xavg_che07` | 2026-11-19 16:43:34 | **0,9307** | 0,9226 | +0,0081 | 0,952 | 0,909 | 0,934 | 0,930 | 0,980 | 0,917 |
| 28 | `25_ens13_cl3_Xavg_sent_che07` | 2026-11-19 16:43:54 | **0,9270** | 0,9216 | +0,0054 | 0,949 | 0,905 | 0,927 | 0,929 | 0,978 | 0,912 |
| 29 | `26_ens13_viso_che07` | 2026-11-20 00:07:18 | **0,9257** | 0,9201 | +0,0056 |  |  |  |  |  |  |
| 30 | `27_ens12_syn_che07` | 2026-11-20 00:07:39 | **0,9300** | 0,9212 | +0,0088 | 0,951 | 0,909 | 0,930 | 0,932 | 0,979 | 0,916 |
| 31 | `29_ens13_qwen_che07` | 2026-11-20 22:05:06 | **0,9318** | 0,9239 | +0,0079 | 0,952 | 0,912 | 0,938 | 0,930 | 0,980 | 0,918 |
| 32 | `30_ens12_Xavg_che07_khen127` | 2026-11-20 22:22:39 | **0,9328** | 0,9225 | +0,0103 | 0,948 | 0,918 | 0,929 | 0,940 | 0,979 | 0,918 |
| 33 | `31_ens12_Xavg_che07_khen14` | 2026-11-20 22:23:02 | **0,9316** | 0,9222 | +0,0094 | 0,945 | 0,918 | 0,927 | 0,940 | 0,978 | 0,917 |
| 34 | `28_ens12_mdeb_che07` | 2026-11-20 22:36:18 | **0,9274** | 0,9214 | +0,0060 | 0,949 | 0,905 | 0,936 | 0,922 | 0,978 | 0,913 |
| 35 | `32_ens12_Xavg_full_che07` | 2026-11-21 00:21 | **0,9294** | 0,9221 | +0,0073 | 0,949 | 0,909 | 0,928 | 0,933 | 0,979 | 0,915 |
| 36 | `(thành viên khác nộp — file ngoài repo)` | 2026-11-21 10:54:49 | **0,9304** |  | +nan |  |  |  |  |  |  |
| 37 | `(thành viên khác nộp — file ngoài repo)` | 2026-11-21 13:33:14 | **0,9303** |  | +nan |  |  |  |  |  |  |
| 38 | `(thành viên khác nộp — file ngoài repo)` | 2026-11-21 15:16:14 | **0,9217** |  | +nan |  |  |  |  |  |  |
| 39 | `(thành viên khác nộp — file ngoài repo)` | 2026-11-21 18:27:54 | **0,9062** |  | +nan |  |  |  |  |  |  |
| 40 | `33_ens13_hybcl_che07` | 2026-11-21 19:44:50 | **0,9292** | 0,9215 | +0,0077 | 0,949 | 0,909 | 0,928 | 0,932 | 0,979 | 0,915 |
| 41 | `34_ens13_hybrv_che07` | 2026-11-21 ~19:45 | **0,9295** | 0,9229 | +0,0066 | 0,951 | 0,908 | 0,932 | 0,929 | 0,979 | 0,915 |
<!-- /AUTO:public -->

Thành phần từng bản:

| Bản | Model (trộn đều logit chuẩn hóa, ngưỡng nested theo 14 nhãn) |
|---|---|
| 02 | PhoBERT LA e10 + XLM-R large mean e10 |
| 04 | 02 + XLM-R large LA e10, XLM-R LA e15, XLM-R LA e15 seed 7, PhoBERT câu hỏi e5 |
| **05** | 6 model của 04 dùng dữ liệu viết lại (`_aug`), test = 0,5 × 5 fold + 0,5 × bản train toàn bộ dữ liệu (`_full`) |
| 06 | 05, thay XLM-R aug → XLM-R aug + 333 câu tổng hợp A/B/D; PhoBERT câu hỏi → XLM-R câu hỏi v2 |
| 07 | 4 model chọn tham lam: XLM-R synthABD_w, XLM-R aug12_v2, XLM-R s7, PhoBERT câu hỏi (+ bản full). CV 0,9218, verify 0 ô lệch, ~11 GB |

### 1.1. F1 theo khía cạnh trên public (220 mẫu)

<!-- AUTO:public_asp -->
| Khía cạnh | khen #1 | khen #2 | khen #3 | khen #4 | khen #5 | khen #6 | khen #7 | khen #9 | khen #11 | khen #12 | khen #13 | khen #14 | khen #17 | khen #18 | khen #19 | khen #20 | khen #21 | khen #22 | khen #24 | khen #25 | khen #26 | khen #27 | khen #28 | khen #30 | khen #31 | khen #32 | khen #33 | khen #34 | khen #35 | khen #40 | khen #41 | chê #1 | chê #2 | chê #3 | chê #4 | chê #5 | chê #6 | chê #7 | chê #9 | chê #11 | chê #12 | chê #13 | chê #14 | chê #17 | chê #18 | chê #19 | chê #20 | chê #21 | chê #22 | chê #24 | chê #25 | chê #26 | chê #27 | chê #28 | chê #30 | chê #31 | chê #32 | chê #33 | chê #34 | chê #35 | chê #40 | chê #41 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Nhân viên | 0,980 | 0,992 | 0,988 | 0,984 | 0,988 | 0,988 | 0,984 | 0,984 | 0,984 | 0,984 | 0,984 | 0,984 | 0,984 | 0,984 | 0,984 | 0,984 | 0,984 | 0,984 | 0,984 | 0,984 | 0,988 | 0,992 | 0,984 | 0,984 | 0,992 | 0,992 | 0,992 | 0,984 | 0,984 | 0,988 | 0,988 | 0,913 | 0,913 | 0,913 | 0,955 | 0,955 | 0,913 | 0,955 | 0,930 | 0,905 | 0,930 | 0,905 | 0,930 | 0,930 | 0,930 | 0,930 | 0,930 | 0,955 | 0,955 | 0,955 | 0,933 | 0,955 | 0,955 | 0,955 | 0,955 | 0,955 | 0,955 | 0,955 | 0,955 | 0,955 | 0,955 | 0,955 |
| Sạch sẽ | 0,993 | 0,993 | 0,993 | 0,993 | 0,993 | 0,993 | 0,993 | 0,993 | 0,993 | 0,993 | 0,993 | 0,993 | 0,993 | 0,993 | 0,987 | 0,987 | 0,993 | 0,993 | 0,987 | 0,993 | 0,987 | 0,987 | 0,987 | 0,987 | 0,993 | 0,993 | 0,993 | 0,987 | 0,993 | 0,987 | 0,993 | 0,897 | 0,875 | 0,875 | 0,903 | 0,875 | 0,875 | 0,875 | 0,875 | 0,903 | 0,875 | 0,857 | 0,875 | 0,903 | 0,903 | 0,867 | 0,867 | 0,903 | 0,903 | 0,933 | 0,933 | 0,933 | 0,933 | 0,933 | 0,933 | 0,903 | 0,933 | 0,933 | 0,903 | 0,933 | 0,933 | 0,933 |
| Vị trí | 0,951 | 0,969 | 0,963 | 0,952 | 0,958 | 0,963 | 0,952 | 0,945 | 0,952 | 0,945 | 0,952 | 0,945 | 0,952 | 0,952 | 0,945 | 0,945 | 0,952 | 0,952 | 0,952 | 0,952 | 0,952 | 0,952 | 0,952 | 0,952 | 0,952 | 0,952 | 0,952 | 0,952 | 0,952 | 0,952 | 0,952 | 0,818 | 0,818 | 0,818 | 0,818 | 0,818 | 0,818 | 0,818 | 0,818 | 0,818 | 0,818 | 0,818 | 0,818 | 0,818 | 0,818 | 0,818 | 0,818 | 0,818 | 0,818 | 0,818 | 0,818 | 0,818 | 0,818 | 0,818 | 0,818 | 0,818 | 0,818 | 0,818 | 0,762 | 0,818 | 0,818 | 0,818 |
| Phòng | 0,916 | 0,930 | 0,923 | 0,908 | 0,909 | 0,923 | 0,908 | 0,923 | 0,908 | 0,923 | 0,908 | 0,923 | 0,915 | 0,917 | 0,917 | 0,917 | 0,917 | 0,917 | 0,931 | 0,917 | 0,924 | 0,924 | 0,924 | 0,931 | 0,930 | 0,925 | 0,925 | 0,922 | 0,925 | 0,925 | 0,930 | 0,937 | 0,933 | 0,947 | 0,947 | 0,935 | 0,947 | 0,947 | 0,947 | 0,960 | 0,947 | 0,960 | 0,947 | 0,947 | 0,947 | 0,947 | 0,947 | 0,935 | 0,960 | 0,960 | 0,960 | 0,960 | 0,960 | 0,947 | 0,960 | 0,947 | 0,960 | 0,960 | 0,960 | 0,960 | 0,960 | 0,947 |
| Giá trị | 0,964 | 0,940 | 0,964 | 0,951 | 0,951 | 0,964 | 0,951 | 0,951 | 0,951 | 0,951 | 0,951 | 0,951 | 0,951 | 0,964 | 0,951 | 0,951 | 0,951 | 0,951 | 0,951 | 0,951 | 0,951 | 0,951 | 0,951 | 0,951 | 0,951 | 0,951 | 0,951 | 0,951 | 0,951 | 0,951 | 0,951 | 0,857 | 0,875 | 0,875 | 0,824 | 0,857 | 0,875 | 0,824 | 0,933 | 0,933 | 0,933 | 0,857 | 0,875 | 0,824 | 0,824 | 0,824 | 0,824 | 0,933 | 0,933 | 0,933 | 0,875 | 0,933 | 0,875 | 0,875 | 0,875 | 0,933 | 0,933 | 0,933 | 0,933 | 0,875 | 0,875 | 0,875 |
| Ăn uống | 0,962 | 0,962 | 0,951 | 0,951 | 0,941 | 0,951 | 0,941 | 0,951 | 0,951 | 0,951 | 0,951 | 0,950 | 0,951 | 0,951 | 0,962 | 0,962 | 0,951 | 0,951 | 0,951 | 0,951 | 0,951 | 0,951 | 0,951 | 0,951 | 0,951 | 0,962 | 0,962 | 0,951 | 0,951 | 0,951 | 0,951 | 0,864 | 0,979 | 0,979 | 0,958 | 0,979 | 0,979 | 0,979 | 0,958 | 0,958 | 0,958 | 0,979 | 0,939 | 0,958 | 0,939 | 0,958 | 0,939 | 0,939 | 0,979 | 0,979 | 0,979 | 0,979 | 0,979 | 0,958 | 0,979 | 0,979 | 0,979 | 0,979 | 0,979 | 0,979 | 0,979 | 0,979 |
| Tiện nghi | 0,884 | 0,870 | 0,889 | 0,901 | 0,901 | 0,889 | 0,903 | 0,901 | 0,901 | 0,901 | 0,901 | 0,909 | 0,899 | 0,901 | 0,891 | 0,891 | 0,889 | 0,889 | 0,889 | 0,901 | 0,889 | 0,907 | 0,897 | 0,899 | 0,894 | 0,860 | 0,843 | 0,899 | 0,889 | 0,889 | 0,894 | 0,808 | 0,830 | 0,815 | 0,846 | 0,792 | 0,815 | 0,815 | 0,824 | 0,846 | 0,824 | 0,833 | 0,830 | 0,846 | 0,815 | 0,830 | 0,830 | 0,830 | 0,846 | 0,846 | 0,846 | 0,830 | 0,846 | 0,846 | 0,846 | 0,846 | 0,846 | 0,846 | 0,846 | 0,846 | 0,846 | 0,846 |
<!-- /AUTO:public_asp -->

### 1.2. Số mẫu dương trên public (suy ra từ P/R đã công bố, không đọc test)

<!-- AUTO:public_n -->
| Nhãn | Dương trên public (suy ra) | Kỳ vọng theo tỷ lệ train | Tỷ lệ public/train | Số bị sót (FN) lần 1/2/3/4 | 1 ô sai ≈ đổi điểm public |
|---|---|---|---|---|---|
| nhan_vien_khen | 123 | 115,9 | 1,06 | 3 / 1 / 2 / 3 / 2 / 2 / 3 / 3 / 3 / 3 / 3 / 3 / 3 / 3 / 3 / 3 / 3 / 3 / 3 / 3 / 2 / 1 / 3 / 3 / 1 / 1 / 1 / 3 / 3 / 2 / 2 | ±0,0003 |
| nhan_vien_che | 23 | 28,1 | 0,82 | 2 / 2 / 2 / 2 / 2 / 2 / 2 / 3 / 4 / 3 / 4 / 3 / 3 / 3 / 3 / 3 / 2 / 2 / 2 / 2 / 2 / 2 / 2 / 2 / 2 / 2 / 2 / 2 / 2 / 2 / 2 | ±0,0016 |
| sach_se_khen | 76 | 70,7 | 1,08 | 1 / 1 / 1 / 1 / 1 / 1 / 1 / 1 / 1 / 1 / 1 / 1 / 1 / 1 / 2 / 2 / 1 / 1 / 2 / 1 / 2 / 2 / 2 / 2 / 1 / 1 / 1 / 2 / 1 / 2 / 1 | ±0,0005 |
| sach_se_che | 14 | 20,8 | 0,67 | 1 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 2 / 0 / 0 / 0 / 1 / 1 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 | ±0,0026 |
| vi_tri_khen | 79 | 72,1 | 1,10 | 1 / 1 / 0 / 0 / 0 / 0 / 0 / 1 / 0 / 1 / 0 / 1 / 0 / 0 / 2 / 2 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 | ±0,0005 |
| vi_tri_che | 11 | 12,4 | 0,89 | 2 / 2 / 2 / 2 / 2 / 2 / 2 / 2 / 2 / 2 / 2 / 2 / 2 / 2 / 2 / 2 / 2 / 2 / 2 / 2 / 2 / 2 / 2 / 2 / 2 / 2 / 2 / 3 / 2 / 2 / 2 | ±0,0032 |
| phong_khen | 80 | 73,0 | 1,10 | 9 / 7 / 8 / 11 / 10 / 8 / 11 / 8 / 11 / 8 / 11 / 8 / 10 / 8 / 8 / 8 / 8 / 8 / 6 / 8 / 7 / 7 / 7 / 6 / 7 / 6 / 6 / 9 / 6 / 6 / 7 | ±0,0004 |
| phong_che | 39 | 59,6 | 0,65 | 2 / 4 / 3 / 3 / 3 / 3 / 3 / 3 / 3 / 3 / 3 / 3 / 3 / 3 / 3 / 3 / 3 / 3 / 3 / 3 / 3 / 3 / 3 / 3 / 3 / 3 / 3 / 3 / 3 / 3 / 3 | ±0,0009 |
| gia_tri_khen | 42 | 30,8 | 1,36 | 2 / 3 / 2 / 3 / 3 / 2 / 3 / 3 / 3 / 3 / 3 / 3 / 3 / 2 / 3 / 3 / 3 / 3 / 3 / 3 / 3 / 3 / 3 / 3 / 3 / 3 / 3 / 3 / 3 / 3 / 3 | ±0,0009 |
| gia_tri_che | 8 | 12,1 | 0,66 | 2 / 1 / 1 / 1 / 2 / 1 / 1 / 1 / 1 / 1 / 2 / 1 / 1 / 1 / 1 / 1 / 1 / 1 / 1 / 1 / 1 / 1 / 1 / 1 / 1 / 1 / 1 / 1 / 1 / 1 / 1 | ±0,0045 |
| an_uong_khen | 51 | 40,7 | 1,25 | 1 / 1 / 2 / 2 / 3 / 2 / 3 / 2 / 2 / 2 / 2 / 3 / 2 / 2 / 1 / 1 / 2 / 2 / 2 / 2 / 2 / 2 / 2 / 2 / 2 / 1 / 1 / 2 / 2 / 2 / 2 | ±0,0007 |
| an_uong_che | 23 | 30,6 | 0,75 | 4 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 | ±0,0016 |
| tien_nghi_khen | 46 | 37,1 | 1,24 | 4 / 6 / 6 / 5 / 5 / 6 / 4 / 5 / 5 / 5 / 5 / 6 / 6 / 5 / 5 / 5 / 6 / 6 / 6 / 5 / 6 / 7 / 7 / 6 / 8 / 3 / 3 / 6 / 6 / 6 / 8 | ±0,0008 |
| tien_nghi_che | 25 | 30,4 | 0,82 | 4 / 3 / 3 / 3 / 4 / 3 / 3 / 4 / 3 / 4 / 5 / 3 / 3 / 3 / 3 / 3 / 3 / 3 / 3 / 3 / 3 / 3 / 3 / 3 / 3 / 3 / 3 / 3 / 3 / 3 / 3 | ±0,0014 |
<!-- /AUTO:public_n -->

### 1.3. Điều rút ra từ 4 lần nộp

1. **CV đáng tin.** Public − CV nằm trong khoảng −0,001 đến +0,003; thứ tự CV và thứ tự public khớp nhau ở 3 lần đầu. Không cần hiệu chỉnh lệch phân bố.
2. **Test có ít lời chê hơn train**, đúng như đề nói "lời chê được lấy dư": public có 143 nhãn chê, so với ~214 nếu theo tỷ lệ train (≈ 0,67 lần; phong_che chỉ 0,65 lần). Ngược lại khen nhiều hơn khoảng 1,1–1,4 lần. Dù vậy P chê ở public vẫn cao (0,89–0,92), nên ngưỡng không bị lệch về phía chê thừa.
3. **Public 220 mẫu rất nhạy với vài review:** `gia_tri_che` chỉ có 8 mẫu dương, `vi_tri_che` 11, `sach_se_che` 14. Một ô sai ở `gia_tri_che` đổi điểm public khoảng ±0,0045, lớn hơn cả mức chênh giữa bản 05 và 06 (0,0002). Ví dụ bản 06 so với 05: tốt hơn ở `nhan_vien_che` (+0,042), `sach_se_che` (+0,028), `tien_nghi_che` (+0,031), `tien_nghi_khen` (+0,012), nhưng thêm đúng 1 lỗi ở `gia_tri_che` (−0,051) và vài lỗi `phong_khen` → tổng −0,0002.
4. **`vi_tri_che` sai y hệt ở cả 4 bản** (2 sót, 2 thừa, F1 0,818): đây là các review khó mà mọi model đều sai, khớp chẩn đoán "31% ô sai là ô cả 8 model đều sai" trên OOF.
5. **`phong_khen` là điểm yếu riêng của public:** F1 0,908–0,930, thấp hơn OOF của bản 05 (F1 0,950, P 0,96, R 0,94); recall public chỉ 0,86–0,91 (sót 7–11/80 review, kỳ vọng theo OOF ~5). Lệch khoảng 1,5–3 độ lệch chuẩn nhị thức: có thể là nhiễu hoặc review phòng ở test khen gián tiếp hơn. Các nhãn chê khớp OOF (vd. vi_tri_che OOF 0,824 / public 0,818; gia_tri_che 0,866 / 0,875). Không chỉnh theo public (sẽ là học vẹt 220 mẫu); ghi nhận để phân tích lỗi trong báo cáo.
6. **Bản 07 (CV cao nhất 0,9218) lại có public thấp nhất trong 4 bản gần đây (0,9180).** So với 05: hơn ở `nhan_vien_che` (+0,042) nhưng thêm 1 lỗi sót `gia_tri_che` (−0,018), 1–2 lỗi `tien_nghi_che` (−0,023), vài lỗi khen ở `an_uong`, `phong`. Thứ tự theo CV (07 > 06 > 05 > 04) và theo public (05 > 06 > 04 > 07) gần như ngược nhau ở nhóm ~0,92 → public 220 mẫu chỉ phản ánh vài review rơi vào đâu.
7. **Hệ quả cho chiến lược nộp:** public không phân biệt được các bản quanh 0,92. Thứ hạng cuối theo private (512 mẫu), nhiễu ghép cặp giữa các bản/nhóm khoảng ±0,003.

## 2. Kết quả từng run (OOF 5 fold, `data/folds.csv`)

CV nested = ngưỡng mỗi fold học trên 4 fold còn lại (con số dùng để so sánh). Thời gian = tổng 5 fold trên 1 GPU.

<!-- AUTO:runs -->
| Run | Mô hình | CV ngưỡng 0,5 | CV nested | F1 khen | F1 chê | Train (phút, 5 fold) | VRAM đỉnh (GB) | GPU | Best epoch từng fold | Weights trên laptop (W) / có bản full (F) | Ghi chú (experiments.csv) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bge_m3_la_e15_aug | bge-m3 · label_attention · +dlt · e15 · seed 42 | 0,9023 | **0,9009** | 0,9414 | 0,8603 | 168 | 11,1 | Tesla T4 | 15,14,11,12,8 | +F | BAAI/bge-m3; đơn yếu; ens06+bge+xaug12 0.9212 P0.99; chưa có weights |
| bge_m3_la_e15_aug_v2 | bge-m3 · label_attention · +dlt · e15 · seed 42 | 0,9025 | **0,8992** | 0,9369 | 0,8615 | 161 | 11,1 | Tesla T4 | 4,11,14,14,15 |  | chạy lại có weights (acc3) |
| cafebert_la_e15_aug | CafeBERT · label_attention · +dlt · e15 · seed 42 | 0,9090 | **0,9076** | 0,9422 | 0,8729 | 152 | 11,0 | Tesla T4 | 9,8,10,11,9 | +F | uitnlp/CafeBERT; làm ens giảm (0.9183 vs 0.9201); loại |
| e5_large_la_e15_aug | multilingual-e5-large · label_attention · +dlt · e15 · seed 42 | 0,9049 | **0,9042** | 0,9401 | 0,8683 | 182 | 11,0 | Tesla T4 | 14,15,14,14,14 |  | multilingual-e5-large; loại |
| ens_01 | ensemble: phobert_mean_e10 + xlmr_base_mean_e10 | 0,6863 | **0,8941** | 0,9342 | 0,8539 |  |  |  |  |  |  |
| ens_02 | ensemble: phobert_la_e10 + xlmr_large_mean_e10 | 0,7187 | **0,9098** | 0,9454 | 0,8742 |  |  |  |  |  |  |
| ens_03 | ensemble: phobert_la_e10 + xlmr_large_mean_e10 + xlmr_large_la_e10 | 0,7271 | **0,9138** | 0,9477 | 0,8798 |  |  |  |  |  |  |
| ens_04 | ensemble: phobert_la_e10 + xlmr_large_mean_e10 + xlmr_large_la_e10 + xlmr_large_la_e15 + xlmr_large_la_e15_s7 + phobert_aq_e5 | 0,7497 | **0,9173** | 0,9481 | 0,8864 |  |  |  |  |  |  |
| ens_05 | ensemble: phobert_la_e10 + xlmr_large_mean_e10 + xlmr_large_la_e10 + xlmr_large_la_e15 + xlmr_large_la_e15_s7 + phobert_aq_e5 + phobert_aq_e8 + xlmr_large_mean_e15 | 0,7546 | **0,9168** | 0,9475 | 0,8861 |  |  |  |  |  |  |
| ens_06 | ensemble: phobert_la_e10_aug + xlmr_large_mean_e10 + xlmr_large_la_e10 + xlmr_large_la_e15_aug + xlmr_large_la_e15_s7 + phobert_aq_e5_aug | 0,7640 | **0,9187** | 0,9508 | 0,8866 |  |  |  |  |  |  |
| ens_07 | ensemble: phobert_la_e10 + xlmr_large_mean_e10 + xlmr_large_la_e10 + xlmr_large_la_e15 + xlmr_large_la_e15_s7 + phobert_aq_e5 + phobert_la_e10_aug + phobert_aq_e5_aug + xlmr_large_la_e15_aug | 0,7620 | **0,9173** | 0,9489 | 0,8857 |  |  |  |  |  |  |
| ens_08 | ensemble: phobert_la_e10_aug12 + xlmr_large_mean_e10 + xlmr_large_la_e10 + xlmr_large_la_e15_aug + xlmr_large_la_e15_s7 + phobert_aq_e5_aug + mdeberta_la_e10_aug | 0,7600 | **0,9179** | 0,9505 | 0,8853 |  |  |  |  |  |  |
| ens_09 | ensemble: phobert_la_e10_aug + xlmr_large_mean_e10 + xlmr_large_la_e10 + xlmr_large_la_e15_aug + xlmr_large_la_e15_s7 + phobert_aq_e5_aug (test trộn bản _full) | 0,7640 | **0,9187** | 0,9508 | 0,8866 |  |  |  |  |  | nested CV (ngưỡng từ OOF 5 fold); submissions/05_ens6_full |
| ens_10 | ensemble: phobert_la_e10_aug + xlmr_large_mean_e10 + xlmr_large_la_e10 + xlmr_large_la_e15_aug_synthABD_w + xlmr_large_la_e15_s7 + xlmr_large_aq2_e5_aug_w (test trộn bản _full) | 0,7663 | **0,9216** | 0,9530 | 0,8902 |  |  |  |  |  |  |
| ens_11 | ensemble: xlmr_large_la_e15_aug_synthABD_w + xlmr_large_la_e15_aug12_v2 + xlmr_large_la_e15_s7 + phobert_aq_e5_aug (test trộn bản _full) | 0,7898 | **0,9218** | 0,9511 | 0,8924 |  |  |  |  |  |  |
| ens_12 | ensemble: phobert_la_e10_aug + xlmr_large_mean_e10 + xlmr_large_la_e10 + xlmr_large_la_e15_aug_synthABD_w + xlmr_large_la_e15_s7 + xlmr_large_aq2_e5_aug_w + xlmr_large_la_e15_aug12_v2 (test trộn bản _full) | 0,7719 | **0,9210** | 0,9513 | 0,8907 |  |  |  |  |  |  |
| ens_13 | ensemble: phobert_la_e10_aug + xlmr_large_mean_e10 + xlmr_large_la_e10 + xlmr_large_la_e15_aug_synthABD_w + xlmr_large_la_e15_s7 + xlmr_large_aq2_e5_aug_w + xlmr_large_la_e15_aug12_v2 + xlmr_large_la_e15_aug_synthABD_w_320 | 0,7735 | **0,9214** | 0,9508 | 0,8919 |  |  |  |  |  | = ens_10 + aug12_v2 + synthABD_w_320 (8 model); bản nộp 13_ens8_aug12v2_320 |
| ens_14 | ensemble: phobert_la_e10_aug + xlmr_large_mean_e10 + xlmr_large_la_e10 + xlmr_large_la_e15_aug_synthABD_w + xlmr_large_la_e15_s7 + xlmr_large_aq2_e5_aug_w + xlmr_large_la_e15_aug_synthABD_w_320 + xlmr_large_la_e15_aug_synthABD_w_s13_320 + xlmr_large_la_e15_aug_320 | 0,7766 | **0,9213** | 0,9512 | 0,8914 |  |  |  |  |  | = ens_10 + 3 run 320 (9 model); bản nộp 14_ens9_tripple320 |
| ens_15 | ensemble: phobert_la_e10_aug + xlmr_large_mean_e10 + xlmr_large_la_e10 + xlmr_large_la_e15_aug_synthABD_w + xlmr_large_la_e15_s7 + xlmr_large_aq2_e5_aug_w + xlmr_large_la_e15_aug_synthABD_w_320 + xlmr_large_la_e15_aug_synthABD_w_s7_320 + xlmr_large_la_e15_aug_synthABD_w_s13_320 + xlmr_large_la_e15_aug12_v2 | 0,7777 | **0,9230** | 0,9500 | 0,8960 |  |  |  |  |  | = ens_10 + 3 seed synthABD_w_320 (42/7/13) + aug12_v2 (10 model); P(> ens_10) 0,92; CV CAO NHẤT TỪ TRƯỚC; chọn trong 8 tổ hợp → có thiên lệch chọn nhẹ |
| ens_16 | ensemble: phobert_la_e10_aug + xlmr_large_mean_e10 + xlmr_large_la_e10 + xlmr_large_la_e15_aug_synthABD_w + xlmr_large_la_e15_s7 + xlmr_large_aq2_e5_aug_w + xlmr_large_la_e15_aug_synthABD_w_s7_320 + xlmr_large_la_e15_aug_synthABD_w_320 | 0,7745 | **0,9225** | 0,9524 | 0,8926 |  |  |  |  |  | = ens_10 + synthABD_w_s7_320 + synthABD_w_320 (8 model); P 0,83 |
| ens_17 | ensemble: phobert_la_e10_aug + xlmr_large_mean_e10 + xlmr_large_la_e10 + xlmr_large_la_e15_aug_synthABD_w + xlmr_large_la_e15_s7 + xlmr_large_aq2_e5_aug_w + xlmr_large_la_e15_aug_synthABD_w_320 + xlmr_large_la_e15_aug_synthABD_w_s7_320 + xlmr_large_la_e15_aug_synthABD_w_s13_320 + xlmr_large_la_e15_aug12_v2 + phobert_la_e10_clause | 0,7739 | **0,9237** | 0,9509 | 0,8966 |  |  |  |  |  | = ens_15 + phobert_la_e10_clause (11 model); P(> ens_15) 0,87 < cổng 0,9; chọn 1 trong 6 tổ hợp; bản nộp 18_ens11_clause (chưa nộp) |
| ens_18 | ensemble: phobert_la_e10_aug + xlmr_large_mean_e10 + xlmr_large_la_e10 + xlmr_large_la_e15_aug_synthABD_w + xlmr_large_la_e15_s7 + xlmr_large_aq2_e5_aug_w + xlmr_large_la_e15_aug_synthABD_w_320 + xlmr_large_la_e15_aug_synthABD_w_s7_320 + xlmr_large_la_e15_aug_synthABD_w_s13_320 + xlmr_large_la_e15_aug12_v2 + xlmr_large_la_e10_clause_avg2 | 0,7743 | **0,9236** | 0,9503 | 0,8969 |  |  |  |  |  |  |
| ens_19 | ensemble: phobert_la_e10_aug + xlmr_large_mean_e10 + xlmr_large_la_e10 + xlmr_large_la_e15_aug_synthABD_w + xlmr_large_la_e15_s7 + xlmr_large_aq2_e5_aug_w + xlmr_large_la_e15_aug_synthABD_w_320 + xlmr_large_la_e15_aug_synthABD_w_s7_320 + xlmr_large_la_e15_aug_synthABD_w_s13_320 + xlmr_large_la_e15_aug12_v2 + phobert_la_e10_clause + xlmr_large_la_e10_clause_avg2 | 0,7700 | **0,9232** | 0,9502 | 0,8962 |  |  |  |  |  |  |
| ens_20 | ensemble: phobert_la_e10_aug + xlmr_large_mean_e10 + xlmr_large_la_e10 + xlmr_large_la_e15_aug_synthABD_w + xlmr_large_la_e15_s7 + xlmr_large_aq2_e5_aug_w + xlmr_large_la_e15_aug_synthABD_w_320 + xlmr_large_la_e15_aug_synthABD_w_s7_320 + xlmr_large_la_e15_aug_synthABD_w_s13_320 + xlmr_large_la_e15_aug12_v2 + phobert_la_e10_clause + phobert_la_e10_sent_s7 | 0,7690 | **0,9228** | 0,9507 | 0,8949 |  |  |  |  |  |  |
| ens_21 | ensemble: phobert_la_e10_aug + xlmr_large_mean_e10 + xlmr_large_la_e10 + xlmr_large_la_e15_aug_synthABD_w + xlmr_large_la_e15_s7 + xlmr_large_aq2_e5_aug_w + xlmr_large_la_e15_aug_synthABD_w_320 + xlmr_large_la_e15_aug_synthABD_w_s7_320 + xlmr_large_la_e15_aug_synthABD_w_s13_320 + xlmr_large_la_e15_aug12_v2 + phobert_la_e10_clause + xlmr_large_la_e10_clause_avg2 + phobert_la_e10_sent_avg2 | 0,7639 | **0,9229** | 0,9513 | 0,8944 |  |  |  |  |  |  |
| ens_22 | ensemble: phobert_la_e10_aug + xlmr_large_mean_e10 + xlmr_large_la_e10 + xlmr_large_la_e15_aug_synthABD_w + xlmr_large_la_e15_s7 + xlmr_large_aq2_e5_aug_w + xlmr_large_la_e15_aug_synthABD_w_320 + xlmr_large_la_e15_aug_synthABD_w_s7_320 + xlmr_large_la_e15_aug_synthABD_w_s13_320 + xlmr_large_la_e15_aug12_v2 + xlmr_large_la_e10_clause_avg2 + phobert_la_e10_clause_avg3 | 0,7705 | **0,9229** | 0,9509 | 0,8948 |  |  |  |  |  |  |
| ens_23 | ensemble: phobert_la_e10_aug + xlmr_large_mean_e10 + xlmr_large_la_e10 + xlmr_large_la_e15_aug_synthABD_w + xlmr_large_la_e15_s7 + xlmr_large_aq2_e5_aug_w + xlmr_large_la_e15_aug_synthABD_w_320 + xlmr_large_la_e15_aug_synthABD_w_s7_320 + xlmr_large_la_e15_aug_synthABD_w_s13_320 + xlmr_large_la_e15_aug12_v2 + xlmr_large_la_e10_clause_avg2 + phobert_la_e10_clause_avg3 + phobert_la_e10_sent_avg2 | 0,7635 | **0,9226** | 0,9527 | 0,8925 |  |  |  |  |  |  |
| ens_24 | ensemble: phobert_la_e10_aug + xlmr_large_mean_e10 + xlmr_large_la_e10 + xlmr_large_la_e15_aug_synthABD_w + xlmr_large_la_e15_s7 + xlmr_large_aq2_e5_aug_w + xlmr_large_la_e15_aug_synthABD_w_320 + xlmr_large_la_e15_aug_synthABD_w_s7_320 + xlmr_large_la_e15_aug_synthABD_w_s13_320 + xlmr_large_la_e15_aug12_v2 + phobert_la_e10_clause + xlmr_large_la_e10_clause_avg2 + visobert_la_e10_clause | 0,7671 | **0,9223** | 0,9509 | 0,8937 |  |  |  |  |  |  |
| ens_25 | ensemble: phobert_la_e10_aug + xlmr_large_mean_e10 + xlmr_large_la_e10 + xlmr_large_la_e15_aug_synthABD_w + xlmr_large_la_e15_s7 + xlmr_large_aq2_e5_aug_w + xlmr_large_la_e15_aug_synthABD_w_320 + xlmr_large_la_e15_aug_synthABD_w_s7_320 + xlmr_large_la_e15_aug_synthABD_w_s13_320 + xlmr_large_la_e15_aug12_v2 + xlmr_large_la_e10_clause_avg2 + phobert_la_e10_clause_syn | 0,7717 | **0,9221** | 0,9508 | 0,8935 |  |  |  |  |  |  |
| ens_26 | ensemble: phobert_la_e10_aug + xlmr_large_mean_e10 + xlmr_large_la_e10 + xlmr_large_la_e15_aug_synthABD_w + xlmr_large_la_e15_s7 + xlmr_large_aq2_e5_aug_w + xlmr_large_la_e15_aug_synthABD_w_320 + xlmr_large_la_e15_aug_synthABD_w_s7_320 + xlmr_large_la_e15_aug_synthABD_w_s13_320 + xlmr_large_la_e15_aug12_v2 + xlmr_large_la_e10_clause_avg2 + mdeberta_la_e10_clause | 0,7707 | **0,9233** | 0,9510 | 0,8956 |  |  |  |  |  |  |
| ens_27 | ensemble: phobert_la_e10_aug + xlmr_large_mean_e10 + xlmr_large_la_e10 + xlmr_large_la_e15_aug_synthABD_w + xlmr_large_la_e15_s7 + xlmr_large_aq2_e5_aug_w + xlmr_large_la_e15_aug_synthABD_w_320 + xlmr_large_la_e15_aug_synthABD_w_s7_320 + xlmr_large_la_e15_aug_synthABD_w_s13_320 + xlmr_large_la_e15_aug12_v2 + phobert_la_e10_clause + xlmr_large_la_e10_clause_avg2 + qwen25_7b_lora_la_e7 | 0,7712 | **0,9239** | 0,9524 | 0,8955 |  |  |  |  |  |  |
| ens_28 | ensemble: phobert_la_e10_aug + xlmr_large_mean_e10 + xlmr_large_la_e10 + xlmr_large_la_e15_aug_synthABD_w + xlmr_large_la_e15_s7 + xlmr_large_aq2_e5_aug_w + xlmr_large_la_e15_aug_synthABD_w_320 + xlmr_large_la_e15_aug_synthABD_w_s7_320 + xlmr_large_la_e15_aug_synthABD_w_s13_320 + xlmr_large_la_e15_aug12_v2 + phobert_la_e10_clause + xlmr_large_la_e10_clause_avg2 (test trộn bản _full) | 0,7700 | **0,9232** | 0,9502 | 0,8962 |  |  |  |  |  | = bản 21 với ĐỦ 12 bản _full (6 _full mới: 3 × synthABD_w*_320, R4 PhoBERT, 2 × R4 XLM-R; epoch = trung vị best epoch). _full ~ 5 fold: tương quan 0,975–0,983. Bản nộp 32_ens12_Xavg_full_che07 (khác 21: 12 ô) |
| ens_29 | ensemble: phobert_la_e10_aug + xlmr_large_mean_e10 + xlmr_large_la_e10 + xlmr_large_la_e15_aug_synthABD_w + xlmr_large_la_e15_s7 + xlmr_large_aq2_e5_aug_w + xlmr_large_la_e15_aug_synthABD_w_320 + xlmr_large_la_e15_aug_synthABD_w_s7_320 + xlmr_large_la_e15_aug_synthABD_w_s13_320 + xlmr_large_la_e15_aug12_v2 + phobert_la_e10_clause + xlmr_large_la_e10_clause_avg2 + xlmr_large_hybrid_e10_cl | 0,7691 | **0,9234** | 0,9514 | 0,8954 |  |  |  |  |  |  |
| ens_30 | ensemble: phobert_la_e10_aug + xlmr_large_mean_e10 + xlmr_large_la_e10 + xlmr_large_la_e15_aug_synthABD_w + xlmr_large_la_e15_s7 + xlmr_large_aq2_e5_aug_w + xlmr_large_la_e15_aug_synthABD_w_320 + xlmr_large_la_e15_aug_synthABD_w_s7_320 + xlmr_large_la_e15_aug_synthABD_w_s13_320 + xlmr_large_la_e15_aug12_v2 + phobert_la_e10_clause + xlmr_large_la_e10_clause_avg2 + xlmr_large_hybrid_e10_rv | 0,7697 | **0,9235** | 0,9509 | 0,8961 |  |  |  |  |  |  |
| ens_v4 | ensemble: phobert_la_e10_aug + xlmr_large_mean_e10 + xlmr_large_la_e10 + xlmr_large_la_e15_aug + xlmr_large_la_e15_s7 + phobert_aq_e5_aug + xlmr_large_la_e15_aug_synthABD_w + xlmr_large_la_e15_aug12_v2 (test trộn bản _full) | 0,7759 | **0,9214** | 0,9513 | 0,8915 |  |  |  |  |  |  |
| mdeberta_la_e10_aug | mdeberta-v3-base · label_attention · +dlt · e10 · seed 42 | 0,8892 | **0,8898** | 0,9321 | 0,8476 | 67 | 7,5 | Tesla T4 | 10,10,8,10,10 |  |  |
| mdeberta_la_e10_clause | mdeberta-v3-base · label_attention · e10 · seed 42 | 0,8746 | **0,8786** | 0,9186 | 0,8385 | 168 | 5,3 |  | 9,10,10,9,9 |  | ngưỡng 0,5: 0,8746 (R4 mạnh nhất cỡ base); xem dòng nested ở PLAN 20/11 |
| phobert_aq2_e5_aug | phobert-base-v2 · mean · câu hỏiv2 · +dlt · e5 · seed 42 | 0,8970 | **0,8955** | 0,9334 | 0,8576 | 103 | 3,3 | Tesla T4 | 4,5,5,5,5 |  | câu hỏi v2 có ranh giới; kém v1; loại |
| phobert_aq_e5 | phobert-base-v2 · mean · câu hỏi · e5 · seed 42 | 0,8940 | **0,8933** | 0,9322 | 0,8545 | 74 | 3,3 | Tesla T4 | 5,5,5,5,4 |  |  |
| phobert_aq_e5_aug | phobert-base-v2 · mean · câu hỏi · +dlt · e5 · seed 42 | 0,8993 | **0,8976** | 0,9346 | 0,8605 | 103 | 3,3 | Tesla T4 | 5,5,4,5,4 | W+F |  |
| phobert_aq_e8 | phobert-base-v2 · mean · câu hỏi · e8 · seed 42 | 0,8952 | **0,8947** | 0,9348 | 0,8546 | 120 | 3,3 | Tesla T4 | 8,5,5,7,6 |  |  |
| phobert_la_asl | phobert-base-v2 · label_attention · e10 · seed 42 | 0,8932 | **0,8986** | 0,9403 | 0,8569 | 21 | 3,3 | Tesla T4 | 8,8,8,9,10 |  |  |
| phobert_la_chepw07 | phobert-base-v2 · label_attention · e10 · seed 42 | 0,8982 | **0,8963** | 0,9365 | 0,8562 | 19 | 3,3 | Tesla T4 | 6,10,4,6,9 |  |  |
| phobert_la_e10 | phobert-base-v2 · label_attention · e10 · seed 42 | 0,9009 | **0,8983** | 0,9366 | 0,8601 | 21 | 3,3 | Tesla T4 | 10,7,9,10,9 |  |  |
| phobert_la_e10_aug | phobert-base-v2 · label_attention · +dlt · e10 · seed 42 | 0,9015 | **0,9003** | 0,9398 | 0,8608 | 26 | 3,3 | Tesla T4 | 8,4,5,10,9 | W+F |  |
| phobert_la_e10_aug12 | phobert-base-v2 · label_attention · +dlt_v12 · e10 · seed 42 | 0,9041 | **0,9033** | 0,9404 | 0,8661 | 35 | 3,3 | Tesla T4 | 7,8,8,9,8 |  |  |
| phobert_la_e10_aug12_fgm | phobert-base-v2 · label_attention · +dlt_v12 · e10 · seed 42 | 0,9067 | **0,9052** | 0,9415 | 0,8690 | 54 | 4,0 | Tesla T4 | 7,7,10,7,9 |  | FGM eps1; nested; P>aug12 0.85 |
| phobert_la_e10_aug12_kd03 | phobert-base-v2 · label_attention · +dlt_v12 · e10 · seed 42 | 0,9026 | **0,9027** | 0,9399 | 0,8655 | 32 | 3,3 | Tesla T4 | 10,8,9,7,4 |  | distill alpha0.3 teacher pairs; loại |
| phobert_la_e10_aug12_kd05 | phobert-base-v2 · label_attention · +dlt_v12 · e10 · seed 42 | 0,9005 | **0,9013** | 0,9394 | 0,8632 | 29 | 3,3 | Tesla T4 | 4,5,6,5,8 |  | distill alpha0.5; loại |
| phobert_la_e10_aug12_s7 | phobert-base-v2 · label_attention · +dlt_v12 · e10 · seed 7 | 0,9052 | **0,9039** | 0,9403 | 0,8676 | 33 | 3,3 | Tesla T4 | 10,7,8,5,6 |  | bản gốc seed 7 |
| phobert_la_e10_aug12_synth | phobert-base-v2 · label_attention · +dlt_v12+dlt_tonghop · e10 · seed 42 | 0,9071 | **0,9067** | 0,9424 | 0,8710 | 35 | 3,3 | Tesla T4 | 9,10,7,10,4 |  | +456 câu tổng hợp; seed42 P0.97 |
| phobert_la_e10_aug12_synth_s7 | phobert-base-v2 · label_attention · +dlt_v12+dlt_tonghop · e10 · seed 7 | 0,9049 | **0,9036** | 0,9397 | 0,8676 | 34 | 3,3 | Tesla T4 | 8,9,4,5,9 |  | tổng hợp seed7; bản gốc s7 0.9039 |
| phobert_la_e10_aug_abd_w | phobert-base-v2 · label_attention · +dlt+dlt_tonghop_abd · e10 · seed 42 | 0,9025 | **0,9015** | 0,9416 | 0,8614 | 29 | 3,3 | Tesla T4 | 7,8,10,9,9 | +F | nested; G1 PhoBERT + A/B/D: đơn +0,0012 (P 0,73); thay PhoBERT LA trong ens_10: 0,9206 (P 0,13) → G1 thua, dừng G2 |
| phobert_la_e10_aug_cat | phobert-base-v2 · label_attention · +dlt · e10 · seed 42 | 0,9074 | **0,9057** | 0,9417 | 0,8698 | 27 | 3,3 | Tesla T4 | 10,9,6,9,6 | +F |  |
| phobert_la_e10_aug_cat15 | phobert-base-v2 · label_attention · +dlt · e10 · seed 42 | 0,9061 | **0,9069** | 0,9426 | 0,8712 | 27 | 3,3 | Tesla T4 | 8,9,6,6,6 | +F |  |
| phobert_la_e10_aug_r1 | phobert-base-v2 · label_attention · +dlt · e10 · seed 42 | 0,9040 | **0,9019** | 0,9371 | 0,8667 | 26 | 3,3 |  | 5,10,4,9,8 |  |  |
| phobert_la_e10_aug_r2 | phobert-base-v2 · label_attention · +dlt · e10 · seed 42 | 0,8977 | **0,8971** | 0,9354 | 0,8587 | 23 | 3,3 | Tesla T4 | 9,5,5,5,4 |  |  |
| phobert_la_e10_aug_r2b | phobert-base-v2 · label_attention · +dlt · e10 · seed 42 | 0,9013 | **0,8994** | 0,9369 | 0,8620 | 25 | 3,3 | Tesla T4 | 5,9,9,10,4 |  |  |
| phobert_la_e10_aug_r3 | phobert-base-v2 · label_attention · +dlt · e10 · seed 42 | 0,8989 | **0,8991** | 0,9383 | 0,8599 | 27 | 3,3 | Tesla T4 | 8,6,9,10,9 |  |  |
| phobert_la_e10_aug_r3b | phobert-base-v2 · label_attention · +dlt · e10 · seed 42 | 0,9008 | **0,8990** | 0,9389 | 0,8592 | 26 | 3,3 | Tesla T4 | 10,10,4,9,7 |  |  |
| phobert_la_e10_aug_r5 | phobert-base-v2 · label_attention · +dlt · e10 · seed 42 | 0,8957 | **0,8952** | 0,9364 | 0,8540 | 22 | 3,3 | Tesla T4 | 10,4,6,5,3 |  |  |
| phobert_la_e10_aug_r5b | phobert-base-v2 · label_attention · +dlt · e10 · seed 42 | 0,9038 | **0,9019** | 0,9404 | 0,8635 |  |  |  |  |  |  |
| phobert_la_e10_aug_r5pw | phobert-base-v2 · label_attention · +dlt · e10 · seed 42 | 0,8950 | **0,8941** | 0,9362 | 0,8521 | 23 | 3,3 | Tesla T4 | 10,5,5,5,4 |  |  |
| phobert_la_e10_aug_rerun | phobert-base-v2 · label_attention · +dlt · e10 · seed 42 | 0,9029 | **0,9013** | 0,9396 | 0,8629 | 29 | 3,3 | Tesla T4 | 9,8,10,7,9 |  |  |
| phobert_la_e10_aug_span | phobert-base-v2 · label_attention · +dlt · e10 · seed 42 | 0,9016 | **0,9008** | 0,9384 | 0,8633 | 29 | 3,3 | Tesla T4 | 9,10,7,10,9 | +F |  |
| phobert_la_e10_aug_teen | phobert-base-v2 · label_attention · +dlt · e10 · seed 42 | 0,9040 | **0,9003** | 0,9406 | 0,8600 | 28 | 3,3 | Tesla T4 | 6,9,6,9,8 | +F |  |
| phobert_la_e10_clause | phobert-base-v2 · label_attention · e10 · seed 42 | 0,8418 | **0,8560** | 0,9048 | 0,8073 | 76 | 2,6 |  | 5,10,6,8,7 | +F | nested; ngưỡng 0,5: 0,8418. Đơn yếu (PhoBERT thường 0,9003); tương quan OOF với phobert_la_e10_aug 0,859 (đa dạng nhất từ trước). ens_10 +này 0,9203 (P 0,08); ens_15 +này 0,9237 (P 0,87) → dưới cổng |
| phobert_la_e10_clause_avg3 | TF-IDF (word 1–2 + char_wb 2–5) + AVG3 | 0,8505 | **0,8665** | 0,9116 | 0,8214 |  |  |  |  |  |  |
| phobert_la_e10_clause_ctx | phobert-base-v2 · label_attention · e10 · seed 42 | 0,8614 | **0,8735** | 0,9215 | 0,8255 | 108 | 3,3 |  | 10,10,10,9,10 |  | nested; ngưỡng 0,5: 0,8614. ens_10 +này 0,9204 (P 0,11); ens_15 +này 0,9219 (P 0,08); cả 2 R4: giảm → LOẠI |
| phobert_la_e10_clause_s13 | phobert-base-v2 · label_attention · e10 · seed 13 | 0,8425 | **0,8582** | 0,9040 | 0,8124 | 72 | 2,6 |  | 8,4,10,10,4 |  | nested; ngưỡng 0,5: 0,8425. ens_17 + 2 seed PhoBERT mệnh đề: 0,9209 (P 0,00) → R4 nặng hơn trong trộn đều làm giảm, đúng như thử trọng số ×2/×3 |
| phobert_la_e10_clause_s7 | phobert-base-v2 · label_attention · e10 · seed 7 | 0,8506 | **0,8663** | 0,9091 | 0,8235 | 82 | 2,6 |  | 10,10,10,10,10 |  | nested; ngưỡng 0,5: 0,8506 |
| phobert_la_e10_clause_syn | phobert-base-v2 · label_attention · e10 · seed 42 | 0,8441 | **0,8605** | 0,9029 | 0,8182 | 83 | 2,6 |  | 6,10,10,9,8 |  | nested; ngưỡng 0,5: 0,8441. Tương quan với R4 PhoBERT gốc 0,966 (gần trùng). Thay R4 PhoBERT trong bản 21: OOF 0,9221 (base 0,9232) → bản nộp 27_ens12_syn_che07 |
| phobert_la_e10_s7 | phobert-base-v2 · label_attention · e10 · seed 7 | 0,9003 | **0,8987** | 0,9363 | 0,8611 | 20 | 3,3 | Tesla T4 | 4,10,9,10,10 |  |  |
| phobert_la_e10_sent | phobert-base-v2 · label_attention · e10 · seed 42 | 0,8394 | **0,8556** | 0,9080 | 0,8033 | 51 | 2,9 |  | 10,8,10,7,10 |  | nested; 2,74 câu/review. Tương quan với XLM-R synthABD_w 0,887 (mệnh đề 0,860). ens_17 +này 0,9216 (P 0,01), thay PhoBERT mệnh đề 0,9223 → LOẠI |
| phobert_la_e10_sent_avg2 | TF-IDF (word 1–2 + char_wb 2–5) + AVG2 | 0,8679 | **0,8728** | 0,9209 | 0,8247 |  |  |  |  |  |  |
| phobert_la_e10_sent_s7 | phobert-base-v2 · label_attention · e10 · seed 7 | 0,8482 | **0,8571** | 0,9120 | 0,8022 | 49 | 2,9 |  | 8,6,8,10,6 |  | nested; ens_17 +này 0,9228 (P 0,08); +cả 2 seed 0,9196 |
| phobert_la_e15 | phobert-base-v2 · label_attention · e15 · seed 42 | 0,8999 | **0,8994** | 0,9378 | 0,8609 | 28 | 3,3 | Tesla T4 | 6,12,10,11,14 |  |  |
| phobert_la_ema | phobert-base-v2 · label_attention · e10 · seed 42 | 0,8952 | **0,8932** | 0,9373 | 0,8491 | 24 | 4,3 | Tesla T4 | 10,10,10,10,10 |  |  |
| phobert_la_llrd | phobert-base-v2 · label_attention · e10 · seed 42 | 0,8991 | **0,8976** | 0,9380 | 0,8572 | 21 | 3,3 | Tesla T4 | 10,9,7,9,7 |  |  |
| phobert_large_la_e10 | phobert-large · label_attention · e10 · seed 42 | 0,8848 | **0,8837** | 0,9257 | 0,8416 | 66 | 8,2 | Tesla T4 | 7,8,10,10,9 |  |  |
| phobert_mean_e10 | phobert-base-v2 · mean · e10 · seed 42 | 0,8868 | **0,8881** | 0,9333 | 0,8429 | 20 | 3,3 | Tesla T4 | 6,10,8,9,10 |  |  |
| qwen25_7b_lora_la_e7 | Qwen/Qwen2.5-7B · label_attention · +dlt · e7 · seed 42 | 0,9026 | **0,8993** | 0,9331 | 0,8655 | 640 | 6,1 |  | 7,4,7,6,7 |  |  |
| tfidf_lr | TF-IDF (word 1–2 + char_wb 2–5) + LR | 0,7539 | **0,7525** | 0,8259 | 0,6790 |  |  |  |  |  |  |
| tfidf_nb | TF-IDF (word 1–2 + char_wb 2–5) + NB | 0,2934 | **0,3952** | 0,5419 | 0,2486 |  |  |  |  |  |  |
| tfidf_svm | TF-IDF (word 1–2 + char_wb 2–5) + SVM | 0,7565 | **0,7596** | 0,8271 | 0,6920 |  |  |  |  |  |  |
| visobert_la_e10_clause | visobert · label_attention · e10 · seed 42 | 0,8474 | **0,8450** | 0,9008 | 0,7893 | 65 | 2,3 |  | 6,8,8,5,10 |  | nested; ngưỡng 0,5: 0,8474. Tương quan 0,860 với cả XLM-R synthABD_w và R4 PhoBERT (đa dạng như R4 PhoBERT ban đầu). Thêm vào bản 21: OOF 0,9223 → bản nộp 26_ens13_viso_che07 |
| visobert_la_e15_aug | visobert · label_attention · +dlt · e15 · seed 42 | 0,8275 | **0,8228** | 0,8913 | 0,7544 | 32 | 3,3 | Tesla T4 | 6,7,15,5,15 |  | ngưỡng 0,5; chạy lại ViSoBERT công bằng (LA, aug, e15, lr 3e-5, max_len 320): train loss xuống 0,02 nhưng F1 kẹt 0,81–0,84 (PhoBERT 0,90); ens bản 05 +visobert 0,9174 (P 0,11) → loại hẳn |
| visobert_mean | visobert · mean · e5 · seed 42 | 0,7663 | **0,7678** | 0,8509 | 0,6848 | 10 | 2,9 | Tesla T4 | 5,5,5,5,5 |  |  |
| xlmr_base_mean_e10 | xlm-roberta-base · mean · e10 · seed 42 | 0,8812 | **0,8828** | 0,9280 | 0,8375 | 33 | 5,3 | Tesla T4 | 8,10,6,10,10 |  |  |
| xlmr_large_aq2_e5_aug | xlm-roberta-large · mean · câu hỏiv2 · +dlt · e5 · seed 42 | 0,9077 | **0,9062** | 0,9436 | 0,8688 | 468 | 11,0 | Tesla T4 | 5,5,5,4,4 |  | XLM-R aq câu hỏi v2; ens 8 model +này 0.9210 P0.91; giữ, chạy lại có weights |
| xlmr_large_aq2_e5_aug_w | xlm-roberta-large · mean · câu hỏiv2 · +dlt · e5 · seed 42 | 0,9098 | **0,9080** | 0,9436 | 0,8723 | 463 | 11,0 | Tesla T4 | 4,5,5,5,4 | W+F | nested; chạy lại aq2 có weights (0,5: 0,9098); ens base8 +aq2w 0,9206 P 0,72 |
| xlmr_large_hybrid_e10 | xlm-roberta-large · label_attention · +dlt+dlt_tonghop_abd · e10 · seed 42 | 0,9135 | **0,9125** | 0,9455 | 0,8795 | 404 | 11,0 |  | 3,9,10,6,5 |  | nested; ngưỡng 0,5: 0,9135. Nửa _rv 0,9056, nửa _cl 0,8977; tương quan _rv ~ XLM-R synthABD_w 0,895, _cl ~ synthABD_w 0,862. Thêm vào bản 21: TB 0,9226, _rv 0,9235 (P 0,69), _cl 0,9234 (P 0,64). Lỗi: khóa folds không được đọc (hook lai đặt trước) → mỗi kernel chạy cả 5 fold; dùng bộ của huynhtun812/train18 (1 tiến trình). Đã sửa src/train.py |
| xlmr_large_hybrid_e10_cl | TF-IDF (word 1–2 + char_wb 2–5) + CL | 0,8961 | **0,8977** | 0,9323 | 0,8631 |  |  |  |  |  |  |
| xlmr_large_hybrid_e10_rv | TF-IDF (word 1–2 + char_wb 2–5) + RV | 0,9096 | **0,9056** | 0,9443 | 0,8670 |  |  |  |  |  |  |
| xlmr_large_la_e10 | xlm-roberta-large · label_attention · e10 · seed 42 | 0,9062 | **0,9055** | 0,9434 | 0,8677 | 92 | 11,0 | Tesla T4 | 10,8,10,10,9 | W+F |  |
| xlmr_large_la_e10_clause | xlm-roberta-large · label_attention · e10 · seed 42 | 0,8902 | **0,8903** | 0,9281 | 0,8525 | 348 | 10,4 |  | 10,10,10,8,10 | +F | nested; trung bình với seed 7 (xlmr_large_la_e10_clause_avg2) 0,8932. ens_17 +s42 0,9224, +avg2 0,9232 (P 0,23), thay PhoBERT mệnh đề bằng avg2 0,9236 (P 0,37) → không hơn |
| xlmr_large_la_e10_clause_avg2 | TF-IDF (word 1–2 + char_wb 2–5) + AVG2 | 0,8944 | **0,8932** | 0,9312 | 0,8553 |  |  |  |  | +F |  |
| xlmr_large_la_e10_clause_s7 | xlm-roberta-large · label_attention · e10 · seed 7 | 0,8888 | **0,8897** | 0,9256 | 0,8538 | 350 | 10,4 |  | 10,9,9,10,10 | +F | nested; ngưỡng 0,5: 0,8888 (mạnh hơn PhoBERT mệnh đề +0,03) nhưng tương quan với synthABD_w 0,907 (PhoBERT mệnh đề 0,860). ens_17 +này 0,9232 (P 0,23), thay PhoBERT mệnh đề 0,9227 (P 0,06), +cả 3 R4 0,9216 → không vào. Bản seed 42 (acc3) lỗi: dataset acc3 thiếu du_lieu_them_bang_chung.csv |
| xlmr_large_la_e15 | xlm-roberta-large · label_attention · e15 · seed 42 | 0,9088 | **0,9100** | 0,9415 | 0,8785 | 107 | 11,0 | Tesla T4 | 11,6,6,15,10 |  |  |
| xlmr_large_la_e15_aug | xlm-roberta-large · label_attention · +dlt · e15 · seed 42 | 0,9120 | **0,9116** | 0,9459 | 0,8772 | 171 | 11,0 | Tesla T4 | 9,12,11,11,14 | W+F |  |
| xlmr_large_la_e15_aug12 | xlm-roberta-large · label_attention · +dlt_v12 · e15 · seed 42 | 0,9128 | **0,9113** | 0,9437 | 0,8789 | 184 | 11,0 | Tesla T4 | 8,14,8,9,10 | +F | aug v12; ens06+này 0.9202 P0.94; chưa có weights |
| xlmr_large_la_e15_aug12_320 | xlm-roberta-large · label_attention · +dlt_v12 · e15 · seed 42 | 0,9103 | **0,9092** | 0,9450 | 0,8734 | 186 | 11,6 |  | 5,12,8,15,12 |  | nested; chạy lại (train13) |
| xlmr_large_la_e15_aug12_v2 | xlm-roberta-large · label_attention · +dlt_v12 · e15 · seed 42 | 0,9137 | **0,9128** | 0,9453 | 0,8803 | 189 | 11,0 | Tesla T4 | 8,7,10,11,14 | W+F | chạy lại có weights (train14) |
| xlmr_large_la_e15_aug_320 | xlm-roberta-large · label_attention · +dlt · e15 · seed 42 | 0,9108 | **0,9086** | 0,9441 | 0,8731 | 164 | 11,6 |  | 5,13,12,12,14 |  | nested; max_len 320 seed 42 vs 256 ~0,9101 → kém nhẹ |
| xlmr_large_la_e15_aug_s13 | xlm-roberta-large · label_attention · +dlt · e15 · seed 13 | 0,9120 | **0,9105** | 0,9436 | 0,8774 | 159 | 11,0 | Tesla T4 | 11,11,10,7,14 | +F | seed 13 có weights; làm ens giảm |
| xlmr_large_la_e15_aug_s21_320 | xlm-roberta-large · label_attention · +dlt · e15 · seed 21 | 0,9102 | **0,9098** | 0,9438 | 0,8757 | 166 | 11,6 |  | 15,9,15,15,9 |  | nested; chạy lại (train11) |
| xlmr_large_la_e15_aug_seg | xlm-roberta-large · label_attention · +dlt · e15 · seed 42 | 0,9088 | **0,9080** | 0,9399 | 0,8760 | 167 | 11,0 | Tesla T4 | 15,10,7,9,12 |  | XLM-R trên text tách từ; ens +0.0005 P0.76 |
| xlmr_large_la_e15_aug_synth | xlm-roberta-large · label_attention · +dlt+dlt_tonghop · e15 · seed 42 | 0,9117 | **0,9116** | 0,9449 | 0,8782 | 179 | 11,0 | Tesla T4 | 8,12,10,11,14 |  | +456 câu tổng hợp trên XLM-R; = không synth; ens giảm |
| xlmr_large_la_e15_aug_synthABD | xlm-roberta-large · label_attention · +dlt+dlt_tonghop_abd · e15 · seed 42 | 0,9153 | **0,9144** | 0,9456 | 0,8832 | 164 | 11,0 | Tesla T4 | 10,13,9,15,7 |  | +333 câu tổng hợp A/B/D; model đơn tốt nhất; ens không tăng |
| xlmr_large_la_e15_aug_synthABD_w | xlm-roberta-large · label_attention · +dlt+dlt_tonghop_abd · e15 · seed 42 | 0,9150 | **0,9148** | 0,9476 | 0,8820 | 178 | 11,0 | Tesla T4 | 14,10,14,9,13 | W+F | ngưỡng 0,5; chạy lại synthABD có weights; ens thay aug 0,9207 P 0,76, +aq2w 0,9210 P 0,83 |
| xlmr_large_la_e15_aug_synthABD_w_320 | xlm-roberta-large · label_attention · +dlt+dlt_tonghop_abd · e15 · seed 42 | 0,9133 | **0,9124** | 0,9456 | 0,8792 | 163 | 11,6 |  | 9,8,14,7,14 | +F | nested; max_len 320 seed 42: KÉM bản 256 (0,9150) −0,0026 → 320 không giúp, giả thuyết cắt cụt không trả tiền |
| xlmr_large_la_e15_aug_synthABD_w_r1 | xlm-roberta-large · label_attention · +dlt+dlt_tonghop_abd · e15 · seed 42 | 0,9116 | **0,9099** | 0,9438 | 0,8760 | 138 | 11,0 |  | 9,5,15,5,7 |  |  |
| xlmr_large_la_e15_aug_synthABD_w_s13_320 | xlm-roberta-large · label_attention · +dlt+dlt_tonghop_abd · e15 · seed 13 | 0,9112 | **0,9104** | 0,9443 | 0,8765 | 161 | 11,6 |  | 12,6,9,9,13 | +F | nested; seed 13 + 320; ens: mọi tổ hợp thêm run 320 vào ens_10 đều ≤ base 0,9216 (P ≤ 0,42) |
| xlmr_large_la_e15_aug_synthABD_w_s7_320 | xlm-roberta-large · label_attention · +dlt+dlt_tonghop_abd · e15 · seed 7 | 0,9147 | **0,9139** | 0,9471 | 0,8807 | 173 | 11,6 |  | 6,14,12,10,14 | +F | nested; chạy lại (train22, 1 run/kernel); đơn tốt nhất trong 6 run 320; ens_10 +này 0,9221 (P 0,75) |
| xlmr_large_la_e15_aug_teen | xlm-roberta-large · label_attention · +dlt · e15 · seed 42 | 0,9133 | **0,9101** | 0,9456 | 0,8746 | 163 | 11,0 | Tesla T4 | 12,9,10,14,9 | +F |  |
| xlmr_large_la_e15_s7 | xlm-roberta-large · label_attention · e15 · seed 7 | 0,9081 | **0,9062** | 0,9417 | 0,8707 | 122 | 11,0 | Tesla T4 | 15,14,10,10,9 | W+F |  |
| xlmr_large_mean_e10 | xlm-roberta-large · mean · e10 · seed 42 | 0,9048 | **0,9042** | 0,9388 | 0,8696 | 91 | 11,0 | Tesla T4 | 7,10,8,10,10 | W+F |  |
| xlmr_large_mean_e15 | xlm-roberta-large · mean · e15 · seed 42 | 0,9068 | **0,9053** | 0,9432 | 0,8674 | 119 | 11,0 | Tesla T4 | 9,6,14,12,14 |  |  |
| xlmr_large_tapt_la_e15_aug | tapt:tapt_xlmr_large · label_attention · +dlt · e15 · seed 42 | 0,9130 | **0,9121** | 0,9425 | 0,8817 | 155 | 11,0 | Tesla T4 | 10,9,13,9,8 |  | nested; TAPT 4 epoch MLM 1,72→1,39 (70 phút); không hơn XLM-R aug (P 0,62), ens +tapt 0,9206 P 0,79 → loại |
<!-- /AUTO:runs -->

### 2.1. F1 theo khía cạnh (trung bình khen + chê, ngưỡng nested)

<!-- AUTO:runs_asp -->
| Run | Nhân viên | Sạch sẽ | Vị trí | Phòng | Giá trị | Ăn uống | Tiện nghi | Nhãn thấp nhất |
|---|---|---|---|---|---|---|---|---|
| bge_m3_la_e15_aug | 0,921 | 0,940 | 0,876 | 0,924 | 0,890 | 0,927 | 0,828 | 0,796 |
| bge_m3_la_e15_aug_v2 | 0,921 | 0,942 | 0,868 | 0,923 | 0,894 | 0,929 | 0,816 | 0,780 |
| cafebert_la_e15_aug | 0,920 | 0,952 | 0,875 | 0,933 | 0,898 | 0,937 | 0,839 | 0,795 |
| e5_large_la_e15_aug | 0,917 | 0,946 | 0,877 | 0,927 | 0,897 | 0,933 | 0,833 | 0,800 |
| ens_01 | 0,912 | 0,943 | 0,868 | 0,917 | 0,869 | 0,934 | 0,815 | 0,787 |
| ens_02 | 0,933 | 0,947 | 0,879 | 0,933 | 0,887 | 0,945 | 0,846 | 0,805 |
| ens_03 | 0,934 | 0,948 | 0,887 | 0,936 | 0,894 | 0,945 | 0,852 | 0,817 |
| ens_04 | 0,934 | 0,953 | 0,895 | 0,937 | 0,907 | 0,944 | 0,853 | 0,830 |
| ens_05 | 0,930 | 0,954 | 0,890 | 0,937 | 0,905 | 0,947 | 0,855 | 0,826 |
| ens_06 | 0,935 | 0,949 | 0,892 | 0,940 | 0,911 | 0,943 | 0,859 | 0,824 |
| ens_07 | 0,933 | 0,952 | 0,890 | 0,941 | 0,902 | 0,943 | 0,859 | 0,821 |
| ens_08 | 0,934 | 0,957 | 0,894 | 0,938 | 0,901 | 0,945 | 0,856 | 0,827 |
| ens_09 | 0,935 | 0,949 | 0,892 | 0,940 | 0,911 | 0,943 | 0,859 | 0,824 |
| ens_10 | 0,935 | 0,955 | 0,897 | 0,940 | 0,910 | 0,950 | 0,863 | 0,831 |
| ens_11 | 0,935 | 0,957 | 0,901 | 0,943 | 0,910 | 0,948 | 0,858 | 0,838 |
| ens_12 | 0,935 | 0,959 | 0,900 | 0,942 | 0,901 | 0,949 | 0,862 | 0,839 |
| ens_13 | 0,936 | 0,958 | 0,901 | 0,942 | 0,907 | 0,949 | 0,857 | 0,841 |
| ens_14 | 0,933 | 0,956 | 0,902 | 0,940 | 0,909 | 0,951 | 0,858 | 0,843 |
| ens_15 | 0,936 | 0,958 | 0,906 | 0,941 | 0,914 | 0,949 | 0,857 | 0,848 |
| ens_16 | 0,935 | 0,957 | 0,902 | 0,941 | 0,912 | 0,951 | 0,860 | 0,842 |
| ens_17 | 0,937 | 0,957 | 0,906 | 0,941 | 0,916 | 0,951 | 0,858 | 0,849 |
| ens_18 | 0,938 | 0,958 | 0,902 | 0,942 | 0,914 | 0,953 | 0,857 | 0,843 |
| ens_19 | 0,939 | 0,958 | 0,899 | 0,944 | 0,913 | 0,952 | 0,858 | 0,837 |
| ens_20 | 0,939 | 0,956 | 0,903 | 0,940 | 0,910 | 0,951 | 0,859 | 0,845 |
| ens_21 | 0,938 | 0,958 | 0,897 | 0,943 | 0,909 | 0,953 | 0,862 | 0,833 |
| ens_22 | 0,939 | 0,958 | 0,897 | 0,943 | 0,914 | 0,952 | 0,857 | 0,835 |
| ens_23 | 0,939 | 0,958 | 0,898 | 0,943 | 0,908 | 0,951 | 0,861 | 0,833 |
| ens_24 | 0,938 | 0,957 | 0,894 | 0,943 | 0,912 | 0,951 | 0,861 | 0,829 |
| ens_25 | 0,940 | 0,958 | 0,896 | 0,943 | 0,913 | 0,951 | 0,855 | 0,831 |
| ens_26 | 0,939 | 0,960 | 0,899 | 0,943 | 0,912 | 0,950 | 0,861 | 0,836 |
| ens_27 | 0,938 | 0,960 | 0,897 | 0,944 | 0,914 | 0,954 | 0,860 | 0,831 |
| ens_28 | 0,939 | 0,958 | 0,899 | 0,944 | 0,913 | 0,952 | 0,858 | 0,837 |
| ens_29 | 0,940 | 0,958 | 0,900 | 0,944 | 0,912 | 0,952 | 0,858 | 0,839 |
| ens_30 | 0,940 | 0,960 | 0,897 | 0,944 | 0,915 | 0,953 | 0,857 | 0,835 |
| ens_v4 | 0,936 | 0,953 | 0,902 | 0,943 | 0,912 | 0,945 | 0,858 | 0,843 |
| mdeberta_la_e10_aug | 0,910 | 0,932 | 0,862 | 0,922 | 0,865 | 0,918 | 0,820 | 0,776 |
| mdeberta_la_e10_clause | 0,909 | 0,931 | 0,863 | 0,900 | 0,842 | 0,917 | 0,788 | 0,764 |
| phobert_aq2_e5_aug | 0,913 | 0,942 | 0,879 | 0,920 | 0,864 | 0,932 | 0,819 | 0,797 |
| phobert_aq_e5 | 0,912 | 0,938 | 0,872 | 0,918 | 0,870 | 0,928 | 0,816 | 0,794 |
| phobert_aq_e5_aug | 0,914 | 0,939 | 0,874 | 0,926 | 0,872 | 0,931 | 0,826 | 0,797 |
| phobert_aq_e8 | 0,904 | 0,943 | 0,876 | 0,921 | 0,868 | 0,932 | 0,818 | 0,799 |
| phobert_la_asl | 0,912 | 0,931 | 0,883 | 0,924 | 0,876 | 0,938 | 0,826 | 0,812 |
| phobert_la_chepw07 | 0,912 | 0,931 | 0,883 | 0,918 | 0,879 | 0,923 | 0,829 | 0,813 |
| phobert_la_e10 | 0,914 | 0,941 | 0,883 | 0,921 | 0,871 | 0,932 | 0,827 | 0,810 |
| phobert_la_e10_aug | 0,914 | 0,933 | 0,888 | 0,925 | 0,870 | 0,936 | 0,835 | 0,797 |
| phobert_la_e10_aug12 | 0,922 | 0,937 | 0,878 | 0,927 | 0,881 | 0,939 | 0,839 | 0,801 |
| phobert_la_e10_aug12_fgm | 0,926 | 0,940 | 0,883 | 0,931 | 0,888 | 0,944 | 0,826 | 0,807 |
| phobert_la_e10_aug12_kd03 | 0,918 | 0,940 | 0,881 | 0,926 | 0,879 | 0,939 | 0,836 | 0,807 |
| phobert_la_e10_aug12_kd05 | 0,912 | 0,941 | 0,883 | 0,923 | 0,878 | 0,940 | 0,832 | 0,812 |
| phobert_la_e10_aug12_s7 | 0,915 | 0,938 | 0,892 | 0,925 | 0,877 | 0,941 | 0,840 | 0,814 |
| phobert_la_e10_aug12_synth | 0,923 | 0,938 | 0,889 | 0,928 | 0,884 | 0,942 | 0,843 | 0,825 |
| phobert_la_e10_aug12_synth_s7 | 0,919 | 0,941 | 0,891 | 0,927 | 0,874 | 0,941 | 0,834 | 0,812 |
| phobert_la_e10_aug_abd_w | 0,914 | 0,932 | 0,890 | 0,927 | 0,874 | 0,934 | 0,840 | 0,813 |
| phobert_la_e10_aug_cat | 0,917 | 0,943 | 0,886 | 0,924 | 0,891 | 0,936 | 0,842 | 0,814 |
| phobert_la_e10_aug_cat15 | 0,924 | 0,938 | 0,896 | 0,927 | 0,881 | 0,936 | 0,845 | 0,820 |
| phobert_la_e10_aug_r1 | 0,918 | 0,936 | 0,891 | 0,925 | 0,881 | 0,926 | 0,837 | 0,827 |
| phobert_la_e10_aug_r2 | 0,911 | 0,942 | 0,879 | 0,923 | 0,879 | 0,924 | 0,820 | 0,808 |
| phobert_la_e10_aug_r2b | 0,921 | 0,941 | 0,882 | 0,926 | 0,868 | 0,931 | 0,827 | 0,802 |
| phobert_la_e10_aug_r3 | 0,924 | 0,927 | 0,884 | 0,928 | 0,870 | 0,932 | 0,829 | 0,802 |
| phobert_la_e10_aug_r3b | 0,918 | 0,930 | 0,886 | 0,926 | 0,878 | 0,930 | 0,824 | 0,814 |
| phobert_la_e10_aug_r5 | 0,908 | 0,940 | 0,882 | 0,919 | 0,866 | 0,925 | 0,826 | 0,807 |
| phobert_la_e10_aug_r5b | 0,919 | 0,936 | 0,890 | 0,927 | 0,881 | 0,934 | 0,826 | 0,809 |
| phobert_la_e10_aug_r5pw | 0,914 | 0,926 | 0,874 | 0,920 | 0,876 | 0,925 | 0,825 | 0,791 |
| phobert_la_e10_aug_rerun | 0,920 | 0,938 | 0,887 | 0,929 | 0,866 | 0,930 | 0,839 | 0,797 |
| phobert_la_e10_aug_span | 0,917 | 0,938 | 0,881 | 0,927 | 0,877 | 0,933 | 0,833 | 0,810 |
| phobert_la_e10_aug_teen | 0,918 | 0,935 | 0,883 | 0,924 | 0,871 | 0,936 | 0,835 | 0,802 |
| phobert_la_e10_clause | 0,876 | 0,905 | 0,835 | 0,874 | 0,824 | 0,899 | 0,780 | 0,730 |
| phobert_la_e10_clause_avg3 | 0,888 | 0,914 | 0,845 | 0,885 | 0,829 | 0,906 | 0,799 | 0,739 |
| phobert_la_e10_clause_ctx | 0,897 | 0,917 | 0,848 | 0,897 | 0,837 | 0,910 | 0,809 | 0,749 |
| phobert_la_e10_clause_s13 | 0,885 | 0,914 | 0,835 | 0,866 | 0,818 | 0,900 | 0,789 | 0,722 |
| phobert_la_e10_clause_s7 | 0,887 | 0,910 | 0,853 | 0,884 | 0,833 | 0,904 | 0,793 | 0,756 |
| phobert_la_e10_clause_syn | 0,892 | 0,918 | 0,834 | 0,879 | 0,821 | 0,907 | 0,773 | 0,739 |
| phobert_la_e10_s7 | 0,917 | 0,939 | 0,880 | 0,921 | 0,872 | 0,932 | 0,829 | 0,811 |
| phobert_la_e10_sent | 0,883 | 0,899 | 0,821 | 0,882 | 0,821 | 0,894 | 0,788 | 0,713 |
| phobert_la_e10_sent_avg2 | 0,882 | 0,912 | 0,849 | 0,902 | 0,837 | 0,915 | 0,812 | 0,759 |
| phobert_la_e10_sent_s7 | 0,877 | 0,899 | 0,823 | 0,897 | 0,815 | 0,898 | 0,791 | 0,711 |
| phobert_la_e15 | 0,911 | 0,937 | 0,886 | 0,920 | 0,878 | 0,939 | 0,824 | 0,815 |
| phobert_la_ema | 0,909 | 0,926 | 0,877 | 0,914 | 0,870 | 0,929 | 0,828 | 0,796 |
| phobert_la_llrd | 0,910 | 0,933 | 0,881 | 0,919 | 0,870 | 0,935 | 0,835 | 0,807 |
| phobert_large_la_e10 | 0,906 | 0,932 | 0,856 | 0,899 | 0,869 | 0,918 | 0,806 | 0,770 |
| phobert_mean_e10 | 0,913 | 0,932 | 0,865 | 0,910 | 0,862 | 0,927 | 0,807 | 0,779 |
| qwen25_7b_lora_la_e7 | 0,923 | 0,938 | 0,869 | 0,922 | 0,886 | 0,933 | 0,824 | 0,792 |
| tfidf_lr | 0,811 | 0,835 | 0,734 | 0,787 | 0,700 | 0,771 | 0,629 | 0,578 |
| tfidf_nb | 0,624 | 0,453 | 0,384 | 0,653 | 0,146 | 0,330 | 0,178 | 0,000 |
| tfidf_svm | 0,807 | 0,855 | 0,754 | 0,789 | 0,706 | 0,779 | 0,627 | 0,599 |
| visobert_la_e10_clause | 0,870 | 0,912 | 0,827 | 0,866 | 0,803 | 0,896 | 0,742 | 0,706 |
| visobert_la_e15_aug | 0,855 | 0,862 | 0,788 | 0,854 | 0,807 | 0,868 | 0,726 | 0,656 |
| visobert_mean | 0,793 | 0,856 | 0,731 | 0,808 | 0,748 | 0,811 | 0,629 | 0,566 |
| xlmr_base_mean_e10 | 0,905 | 0,937 | 0,864 | 0,910 | 0,842 | 0,917 | 0,804 | 0,762 |
| xlmr_large_aq2_e5_aug | 0,924 | 0,949 | 0,888 | 0,931 | 0,877 | 0,940 | 0,834 | 0,812 |
| xlmr_large_aq2_e5_aug_w | 0,926 | 0,951 | 0,881 | 0,929 | 0,893 | 0,935 | 0,842 | 0,803 |
| xlmr_large_hybrid_e10 | 0,930 | 0,947 | 0,895 | 0,931 | 0,897 | 0,939 | 0,849 | 0,832 |
| xlmr_large_hybrid_e10_cl | 0,907 | 0,942 | 0,886 | 0,915 | 0,880 | 0,934 | 0,821 | 0,806 |
| xlmr_large_hybrid_e10_rv | 0,929 | 0,944 | 0,876 | 0,930 | 0,883 | 0,942 | 0,835 | 0,793 |
| xlmr_large_la_e10 | 0,919 | 0,946 | 0,881 | 0,926 | 0,895 | 0,941 | 0,832 | 0,807 |
| xlmr_large_la_e10_clause | 0,912 | 0,937 | 0,875 | 0,913 | 0,867 | 0,929 | 0,799 | 0,787 |
| xlmr_large_la_e10_clause_avg2 | 0,917 | 0,938 | 0,882 | 0,915 | 0,862 | 0,931 | 0,808 | 0,784 |
| xlmr_large_la_e10_clause_s7 | 0,911 | 0,941 | 0,866 | 0,913 | 0,868 | 0,927 | 0,801 | 0,792 |
| xlmr_large_la_e15 | 0,928 | 0,948 | 0,888 | 0,926 | 0,899 | 0,939 | 0,841 | 0,821 |
| xlmr_large_la_e15_aug | 0,932 | 0,948 | 0,888 | 0,931 | 0,903 | 0,938 | 0,842 | 0,818 |
| xlmr_large_la_e15_aug12 | 0,930 | 0,948 | 0,890 | 0,931 | 0,900 | 0,943 | 0,836 | 0,821 |
| xlmr_large_la_e15_aug12_320 | 0,930 | 0,948 | 0,888 | 0,931 | 0,887 | 0,942 | 0,838 | 0,815 |
| xlmr_large_la_e15_aug12_v2 | 0,934 | 0,951 | 0,896 | 0,935 | 0,894 | 0,937 | 0,844 | 0,836 |
| xlmr_large_la_e15_aug_320 | 0,930 | 0,950 | 0,889 | 0,930 | 0,881 | 0,940 | 0,841 | 0,816 |
| xlmr_large_la_e15_aug_s13 | 0,927 | 0,949 | 0,891 | 0,931 | 0,896 | 0,941 | 0,839 | 0,826 |
| xlmr_large_la_e15_aug_s21_320 | 0,928 | 0,943 | 0,897 | 0,933 | 0,885 | 0,941 | 0,841 | 0,826 |
| xlmr_large_la_e15_aug_seg | 0,927 | 0,954 | 0,880 | 0,928 | 0,897 | 0,936 | 0,833 | 0,808 |
| xlmr_large_la_e15_aug_synth | 0,930 | 0,950 | 0,890 | 0,931 | 0,889 | 0,940 | 0,851 | 0,823 |
| xlmr_large_la_e15_aug_synthABD | 0,933 | 0,948 | 0,897 | 0,937 | 0,898 | 0,943 | 0,845 | 0,838 |
| xlmr_large_la_e15_aug_synthABD_w | 0,931 | 0,949 | 0,893 | 0,937 | 0,898 | 0,949 | 0,846 | 0,827 |
| xlmr_large_la_e15_aug_synthABD_w_320 | 0,927 | 0,947 | 0,883 | 0,933 | 0,905 | 0,948 | 0,845 | 0,808 |
| xlmr_large_la_e15_aug_synthABD_w_r1 | 0,932 | 0,942 | 0,896 | 0,926 | 0,898 | 0,942 | 0,834 | 0,822 |
| xlmr_large_la_e15_aug_synthABD_w_s13_320 | 0,923 | 0,949 | 0,881 | 0,931 | 0,899 | 0,943 | 0,847 | 0,810 |
| xlmr_large_la_e15_aug_synthABD_w_s7_320 | 0,930 | 0,950 | 0,895 | 0,932 | 0,896 | 0,943 | 0,853 | 0,830 |
| xlmr_large_la_e15_aug_teen | 0,926 | 0,952 | 0,880 | 0,933 | 0,901 | 0,934 | 0,846 | 0,802 |
| xlmr_large_la_e15_s7 | 0,931 | 0,946 | 0,870 | 0,926 | 0,889 | 0,941 | 0,839 | 0,785 |
| xlmr_large_mean_e10 | 0,930 | 0,944 | 0,870 | 0,926 | 0,887 | 0,940 | 0,832 | 0,794 |
| xlmr_large_mean_e15 | 0,928 | 0,946 | 0,881 | 0,925 | 0,885 | 0,936 | 0,835 | 0,811 |
| xlmr_large_tapt_la_e15_aug | 0,928 | 0,951 | 0,893 | 0,928 | 0,894 | 0,949 | 0,841 | 0,834 |
<!-- /AUTO:runs_asp -->

## 3. Các lần ghép ensemble (nested CV, bootstrap ghép cặp 300 lần)

Công cụ: `scripts/ens_eval.py`. Quy tắc giữ: P(hơn gốc) ≥ 0,9.

| Ngày | Gốc | Thay đổi | CV | P | Kết luận |
|---|---|---|---|---|---|
| 10/11 | ens_02 (2 model) 0,9098 | 6 model (ens_04) | 0,9173 | 1,00 | Giữ → bản 04 |
| 10/11 | ens_04 | thêm 2 model (ens_05) | 0,9168 | — | Bão hòa |
| 11/11 | ens_04 | dữ liệu viết lại + bản full (ens_09) | 0,9187 | 0,86 | Giữ → bản 05 |
| 11/11 | 8 model (05 + bge-m3 + XLM-R aug12) 0,9201 | + CafeBERT | 0,9183 | 0,02 | Loại |
| 11/11 | 8 model | + XLM-R tách từ | 0,9206 | 0,76 | Không đủ |
| 11/11 | 8 model | + XLM-R câu hỏi v2 | 0,9210 | 0,91 | Giữ (dưới mốc nộp) |
| 11/11 | 8 model | + 456 câu tổng hợp (XLM-R) | 0,9189 | — | Loại |
| 11/11 | 8 model | XLM-R synthABD thay XLM-R aug | 0,9211 | 0,89 | Sát mốc |
| 11/11 | 8 model | trọng số theo khía cạnh (Caruana) | 0,9212 | 0,45 | Giữ trộn đều |
| 11/11 | 8 model | + TAPT | 0,9206 | 0,79 | Loại |
| 12/11 | 8 model | synthABD_w thay aug + aq2w | 0,9210 | 0,83 | Dưới mốc 0,9225 |
| 12/11 | **05 (6 model) 0,9187** | synthABD_w thay aug | 0,9185 | 0,46 | — |
| 12/11 | 05 | aq2w thay PhoBERT câu hỏi | 0,9197 | 0,77 | — |
| 12/11 | 05 | **cả hai (ens_10)** | **0,9216** | 0,99 | → bản 06 (public 0,9208) |
| 12/11 | ens_10 | PhoBERT + A/B/D thay PhoBERT LA | 0,9206 | 0,13 | Loại, dừng hướng câu tổng hợp |
| 12/11 | — | chọn tham lam từ 11 model có weights | 0,9218 (4 model) | — | Trần ~0,922 |

Ensemble nhỏ (12/11): 1 model 0,9143 · XLM-R synthABD + PhoBERT LA 0,9185 · 4 model tham lam 0,9218.

## 4. Đã thử và kết luận

| Nhóm | Thử | Kết quả |
|---|---|---|
| Baseline | TF-IDF + LR / SVM / NB | 0,753 / 0,760 / 0,395 (nested) |
| Backbone | ViSoBERT, PhoBERT base/large, XLM-R base/large, mDeBERTa, e5-large, bge-m3, CafeBERT | XLM-R large tốt nhất (0,91); PhoBERT base 0,90 rẻ và khác loại; PhoBERT-large, mDeBERTa, e5 kém |
| Head | mean, label-wise attention, dạng câu hỏi theo khía cạnh (v1, v2) | LA tốt nhất cho model đơn; câu hỏi yếu hơn nhưng đa dạng cho ensemble |
| Loss / mẹo train | ASL, pos_weight chê 0,7, LLRD, EMA, FGM, distillation | Không tăng hoặc tăng model đơn mà không tăng ensemble |
| Dữ liệu | Viết lại review train (aug, aug12), câu tổng hợp đủ bộ (456), A/B/D (333), TAPT | Viết lại: +0,002–0,005 model đơn, có ích cho ensemble. A/B/D: model đơn +0,003, ensemble ±0,001. Bộ C (tiện nghi theo luật) làm hại. TAPT: không tăng |
| Hậu xử lý | ngưỡng riêng 14 nhãn (nested), làm mượt bootstrap, cổng nhac, kNN | Ngưỡng nested là chuẩn; các cách khác không tăng |
| Lệch phân bố | Ngưỡng học với trọng số mẫu dương chê ×0,5–0,85 (giả lập test ít chê hơn, public suy ra ×0,67) | Trên phân bố giả lập chê ×0,67: 0,9048 → tốt nhất 0,9060 (+0,0012); chê ×0,5: +0,0037. Nhỏ hơn nhiễu, không áp dụng (12/11). Lặp lại trên ens_10 (bản 06, chê ×0,7): giả lập ×0,67 **0,9090 → 0,9080 (giảm)** → hiệu ứng là nhiễu; bản thử `submissions/08_ens10_che07` không nộp |
| Ranh giới khía cạnh (13/11) | Trong các nhóm review có từ khóa ranh giới (thiết bị trong phòng 290, "tiện nghi/csvc" 565, tiện ích chung 641, giá/tiền 1.204, "ồn" 263): người gán chọn khía cạnh **đoán được** (AUC ensemble 0,93–0,99, TF-IDF chỉ 0,71–0,89). Ghép thêm đặc trưng từ ngữ học riêng trong nhóm vào ensemble: AUC/F1 không đổi hoặc giảm (vd tien_nghi_che nhóm "tiện nghi" 0,830 → 0,817) | Ensemble đã khai thác hết tín hiệu ranh giới có trong text; lỗi còn lại là phần đuôi khó. Lỗi đoán thừa của nhãn yếu: 51–86% là khía cạnh không được nhắc (hay lẫn với phong, nhan_vien) |
| Model lớn hơn (13/11) | XLM-R XL 3,5 tỷ + LoRA r16, pilot fold 0–1 | F1 (0,5) TB 0,9171 vs large 0,9179; ensemble +0,0016 (P 0,90) trên 2 fold, dưới mốc 0,004 → dừng. Tăng cỡ model không còn giúp: trần do nhãn |
| Tiền xử lý (14/11) | Chuẩn hóa teencode (41 mục) cho PhoBERT LA và XLM-R large LA | PhoBERT 0,8998 vs 0,8995 (chạy lại y hệt 0,9012); XLM-R 0,9099 vs 0,9101; ensemble không tăng (P ≤ 0,52) → loại. Model đã tự học teencode |
| Ensemble | trộn đều logit chuẩn hóa, trọng số theo khía cạnh, stacking, + bản full | Trộn đều + bản full tốt nhất |

Chi phí: 1 run XLM-R large LA 5 fold ≈ 2–3 giờ trên T4; câu hỏi v2 ≈ 7,7 giờ (7 lượt/review). PhoBERT LA ≈ 20–35 phút. Suy luận test 6 model ≈ 10 phút trên RTX 4050 (fp32, chưa tính câu hỏi v2).
