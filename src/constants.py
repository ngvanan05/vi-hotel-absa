"""Hằng số dùng chung: tên cột, seed, đường dẫn.

Đặt ABSA_DATA_DIR, ABSA_RUNS_DIR để đổi đường dẫn khi chạy trên Kaggle.
"""
import os
from pathlib import Path

SEED = 42
ASPECTS = ["nhan_vien", "sach_se", "vi_tri", "phong", "gia_tri", "an_uong", "tien_nghi"]
COLS = [f"{a}_{s}" for a in ASPECTS for s in ("nhac", "khen", "che")]  # 21 cột, đúng thứ tự train.csv
MAIN_LABELS = [f"{a}_{s}" for a in ASPECTS for s in ("khen", "che")]  # 14 nhãn tính điểm

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("ABSA_DATA_DIR", ROOT / "data"))
TRAIN_CSV = DATA_DIR / "train.csv"
TEST_CSV = DATA_DIR / "test_blind.csv"
FOLDS_CSV = DATA_DIR / "folds.csv"
SCORER = DATA_DIR / "score_absa.py"
RUNS_DIR = Path(os.environ.get("ABSA_RUNS_DIR", ROOT / "runs"))
EXPERIMENTS_CSV = RUNS_DIR.parent / "experiments.csv"
SUBMISSIONS_DIR = ROOT / "submissions"


def check_runs_dir(write=True):
    """Kiểm tra runs/ trước khi đọc/ghi. runs/ có thể là symlink sang ổ NTFS /mnt/dual.

    Dừng với thông báo rõ ràng thay vì lỗi khó hiểu giữa chừng.
    """
    if RUNS_DIR.is_symlink() and not RUNS_DIR.exists():
        raise SystemExit(
            f"Không thấy {RUNS_DIR} → {os.path.realpath(RUNS_DIR)}: ổ /mnt/dual chưa được gắn.\n"
            "Cách sửa: chạy `sudo mount /mnt/dual` (hoặc mở ổ trong trình quản lý file), rồi chạy lại.\n"
            "Nếu không gắn được: vào Windows, tắt Fast Startup và tắt máy hẳn (không ngủ đông)."
        )
    if not write:
        return
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    probe = RUNS_DIR / f".write_test_{os.getpid()}"  # tên riêng cho từng tiến trình: chạy song song không đụng nhau
    try:
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
    except OSError as e:
        if not os.path.realpath(RUNS_DIR).startswith("/mnt/dual"):
            raise SystemExit(f"Không ghi được vào {RUNS_DIR} ({e.strerror}).") from None
        raise SystemExit(
            f"Không ghi được vào {RUNS_DIR} ({e.strerror}). Ổ NTFS /mnt/dual đang ở chế độ chỉ đọc,\n"
            "thường do Windows ngủ đông hoặc bật Fast Startup.\n"
            "Cách sửa: vào Windows → tắt Fast Startup (Control Panel → Power Options → Choose what the power buttons do),\n"
            "tắt máy hẳn, khởi động lại vào Linux, rồi `sudo umount /mnt/dual && sudo mount /mnt/dual`."
        ) from None
