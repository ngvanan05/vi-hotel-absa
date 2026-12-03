"""Đóng gói KPW2.18.pkl cho nop/KPW2.18.py: Qwen3.5-9B QLoRA, 4 seed x 5 fold = 20 adapter (đúng bản nộp #72,
submissions/v21w_02_q35, ABSA-F1 công khai 0,9465). MỘT file gồm nhiều bản ghi pickle nối tiếp:
  bản ghi 1 = dict cấu hình (ngưỡng, prompt, max_len, danh sách adapter); các bản ghi sau = (tên_file, bytes).
Ghi theo luồng (không nạp cả file vào RAM); nap_model đọc theo chỉ mục.

  python scripts/build_pkl.py --out KPW2.18.pkl --zip_dir <thư mục chứa qwen35_9b_v2*.zip từ Drive>
  python scripts/build_pkl.py --out KPW2.18.pkl --kiem          # đọc lại theo luồng, đếm bản ghi, in sha256
"""
import argparse, hashlib, json, os, pickle, re, struct, sys, zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "llm_thuc/v19"))
from absa_utils import COLS            # noqa: E402

TAGS = ["qwen35_9b_v2", "qwen35_9b_v2s2", "qwen35_9b_v2s3", "qwen35_9b_v2s4"]   # 4 seed (2024, 7, 99, 314)
SUB = REPO / "submissions/v21w_02_q35"                                          # bản nộp #72: ngưỡng + kết quả chuẩn
LOGS = REPO / "llm_thuc/v19/logs"
FILES = ["adapter_config.json", "adapter_model.safetensors"]
KHUC = 64 << 20


def header():
    logs = [json.load(open(LOGS / f"log_{t}_f{k}.json")) for t in TAGS for k in range(5)]
    assert len({(l["prompt"], l["args"]["max_len"], l["args"]["model"]) for l in logs}) == 1, "20 adapter khác cấu hình"
    th = json.load(open(SUB / "thresholds.json"))
    return {"dinh_dang": "KPW2.18: chuỗi bản ghi pickle (bản ghi 1 = cấu hình, sau đó (tên, bytes) từng file)",
            "so_ban_ghi": len(TAGS) * 5 * len(FILES), "cot": COLS, "nguong": [float(th[c]) for c in COLS],
            "qwen_goc": logs[0]["args"]["model"], "prompt": logs[0]["prompt"], "max_len": logs[0]["args"]["max_len"],
            "adapter": [f"{t}/fold{k}" for t in TAGS for k in range(5)]}


def ghi_luong(f, ten, nguon, kich_thuoc):
    """Ghi 1 bản ghi pickle (ten, bytes) mà KHÔNG nạp cả file vào RAM: tự viết mã lệnh pickle protocol 5
    PROTO 5 | BINUNICODE ten | BINBYTES8 <8 byte độ dài> <dữ liệu chép theo khúc> | TUPLE2 | STOP.
    pickle.load đọc ra đúng (ten, bytes) như pickle.dump((ten, bytes))."""
    tb = ten.encode("utf-8")
    f.write(b"\x80\x05" + b"X" + struct.pack("<I", len(tb)) + tb + b"\x8e" + struct.pack("<Q", kich_thuoc))
    con = kich_thuoc
    while con:
        b = nguon.read(min(KHUC, con))
        assert b, f"thiếu dữ liệu: {ten}"
        f.write(b); con -= len(b)
    f.write(b"\x86.")
    print(f"  + {ten}  {kich_thuoc / 1e6:.0f} MB", flush=True)


def dung(out, zip_dir):
    assert not os.path.exists(out), "file đã có, xóa trước khi dựng lại"
    h = header()
    with open(out, "wb") as f:
        pickle.dump(h, f, protocol=5)
        for t in TAGS:
            with zipfile.ZipFile(Path(zip_dir) / f"{t}.zip") as z:
                for k in range(5):
                    for fn in FILES:
                        m = [i for i in z.infolist() if re.search(rf"(^|/)fold{k}/{re.escape(fn)}$", i.filename)]
                        assert len(m) == 1, (t, k, fn, [i.filename for i in m])
                        with z.open(m[0]) as g:
                            ghi_luong(f, f"{t}/fold{k}/{fn}", g, m[0].file_size)
    kiem(out)


def kiem(path):
    """Đọc lại theo luồng (RAM thấp): bản ghi 1 bằng pickle.load, các bản ghi sau theo đúng khuôn của ghi_luong."""
    with open(path, "rb") as f:
        h = pickle.load(f)
        print(json.dumps({k: v for k, v in h.items() if k not in ("prompt", "cot")}, ensure_ascii=False)[:500])
        for i in range(h["so_ban_ghi"]):
            dau = f.read(3); assert dau == b"\x80\x05X", (i, dau)
            ten = f.read(struct.unpack("<I", f.read(4))[0]).decode("utf-8")
            assert f.read(1) == b"\x8e"; n = struct.unpack("<Q", f.read(8))[0]
            sh, con = hashlib.sha256(), n
            while con:
                b = f.read(min(KHUC, con)); assert b; sh.update(b); con -= len(b)
            assert f.read(2) == b"\x86."
            print(f"  {i + 1:2d}/{h['so_ban_ghi']} {ten:48s} {n / 1e6:6.0f} MB  sha256 {sh.hexdigest()[:16]}")
        assert f.read(1) == b"", "còn dữ liệu thừa sau bản ghi cuối"
    print(f"OK: {h['so_ban_ghi']} bản ghi, {os.path.getsize(path) / 1e9:.2f} GB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--zip_dir")
    ap.add_argument("--kiem", action="store_true")
    a = ap.parse_args()
    kiem(a.out) if a.kiem else dung(a.out, a.zip_dir)
