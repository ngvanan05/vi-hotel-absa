# KPW2.18 — Hướng dẫn chạy lại trên Google Colab

Mô hình: Qwen3.5-9B-Base fine-tune QLoRA, 20 adapter LoRA (5 fold × 4 seed), trung bình xác suất + 21 ngưỡng.
Cần **GPU T4** và Internet (mô hình gốc `Qwen/Qwen3.5-9B-Base` tự tải từ Hugging Face). Tổng thời gian khoảng 50–70 phút.

## Bước 1. Chọn GPU
Colab: **Runtime → Change runtime type → T4 GPU → Save**. Không có GPU thì KPW2.18.py dừng và báo cần GPU.

## Bước 2. Tải KPW2.18.pkl (6,4 GB, 2–15 phút)
```
!wget -O KPW2.18.pkl "https://drive.usercontent.google.com/download?id=1HpIOMC_tUmEmUf32bBr5XSA0lYGC8RIt&export=download&confirm=t"
```
Link dự phòng (OneDrive): `!wget -O KPW2.18.pkl "https://dhkt-my.sharepoint.com/:u:/g/personal/231121514101_due_edu_vn/IQCCm7DreJMJR4tVPgoCgIrMAU9n_Dn_5jWii57J0bA2Viw?e=aNSfzI&download=1"`
Kiểm tra: `!ls -l KPW2.18.pkl` phải là 6425290307 byte (sha256 `b3cde330a8930c000ab4e23212e2442f721baa21236d8b827dffcc055db48c3f`).

## Bước 3. Chép file vào cùng thư mục (/content)
Tải lên `KPW2.18.py` và `requirements.txt` (trong file zip), cùng file dữ liệu cần dự đoán (bộ chấm riêng hoặc
`test_blind.csv`). Có thể dùng khung Files bên trái hoặc:
```
from google.colab import files
files.upload()
```

## Bước 4. Cài thư viện (2–3 phút)
```
!pip install -q -r requirements.txt
```
Dòng cảnh báo `google-colab requires pandas==...` là bình thường. `requirements.txt` ghim `torchvision==0.26.0` vì Colab
cài sẵn torchvision mới hơn, không khớp `torch==2.11.0`.

## Bước 5. Chạy (khoảng 45 phút cho 732 dòng)
```
!python KPW2.18.py bo_cham_rieng.csv ket_qua.csv
```
Lúc đầu chương trình tải mô hình gốc Qwen3.5-9B-Base (khoảng 19 GB, 5–15 phút tùy mạng); cảnh báo `unauthenticated requests to the HF Hub` là bình thường, không cần HF_TOKEN. Sau đó in lần lượt `adapter 1/20 ... 20/20` (khoảng 2 phút mỗi adapter).
Đối chiếu với bài đã nộp (cần thêm `submission.csv` trong zip):
`!python KPW2.18.py test_blind.csv ket_qua.csv --doi-chieu submission.csv` → `Khớp 100.00% ô nhãn ... ĐẠT`.
Đã chạy đạt trên phiên Colab T4 mới (03/12/2026): RAM tối đa 7,7/12 GB, VRAM khoảng 9 GB; log ở mục 9 của `submission.ipynb`.

## Huấn luyện lại (tùy chọn)
Lệnh đầy đủ và log 20 lần train ở mục 2 của `submission.ipynb` (`ma_nguon/llm_thuc/v19/train_llm.py`), khoảng 1,8 giờ/adapter
trên T4, tổng 35,4 giờ. Đóng gói pkl từ adapter: `python ma_nguon/scripts/build_pkl.py`.
