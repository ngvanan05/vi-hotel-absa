"""Điền mẫu GuiSV/KPWX.Y.docx -> nop/KPW2.18.docx (giữ định dạng mẫu; sửa thẳng word/document.xml).

  python scripts/make_docx.py --khop "100,00%" --tg "31 phút" --link "https://..." [--phan_cong phan_cong.json]
phan_cong.json: [["Họ tên", "Nhiệm vụ", "đóng góp %", "ghi chú"], ...] (3 dòng); thiếu thì để trống cột nhiệm vụ/%.
"""
import argparse, json, os, random, re, shutil, subprocess, sys, zipfile
from pathlib import Path
from xml.sax.saxutils import escape

REPO = Path(__file__).resolve().parents[1]
SKILL = Path.home() / ".claude/skills/docx/scripts"
NOI_DUNG = {
    "1. Dữ liệu": [
        "Nhóm chỉ dùng train.csv (4.688 review), không thêm dữ liệu ngoài, không dùng dữ liệu do LLM sinh và không sửa nhãn. "
        "Để đánh giá, nhóm chia 5 fold bằng MultilabelStratifiedKFold (phân tầng theo nhãn) và so mọi mô hình trên cùng một bộ dự "
        "đoán out-of-fold (OOF) cho cả 4.688 dòng. Ngưỡng cũng được chọn lồng: học trên 4 fold rồi áp vào fold còn lại. Train lấy dư "
        "lời chê nên phân bố khác test; vì vậy trước khi chốt mô hình, nhóm đối chiếu thêm với điểm công khai (220 mẫu)."],
    "2. Tiền xử lý": [
        "Tiền xử lý chỉ gồm chuẩn hóa Unicode NFC và gộp khoảng trắng. Dấu, chữ hoa, teencode, emoji và các nhãn [TEN], [SO] được giữ "
        "nguyên vì LLM tự hiểu được. Mỗi review được đặt vào một prompt cố định: \"Đánh giá khách sạn: {{review}} / Phân loại khen/chê "
        "theo 7 khía cạnh: nhân viên, sạch sẽ, vị trí, phòng, giá trị, ăn uống, tiện nghi.\" Chuỗi dài tối đa 320 token; review dài hơn "
        "thì giữ 60% token đầu và 40% token cuối."],
    "Mô hình chọn và lý do:": [
        "Nhóm chọn Qwen3.5-9B QLoRA với 20 adapter. Trên OOF, đây là mô hình đơn tốt nhất (0,926), hơn TF-IDF 0,17 và hơn XLM-R 0,021, "
        "phần lớn nhờ nhãn chê. Trên tập công khai nó cũng cao nhất (0,9465). Hai tổ hợp có OOF nhỉnh hơn (khoảng 0,930) lại thấp hơn "
        "trên tập công khai (0,9388 và 0,9330), và toàn bộ phần chênh nằm ở nhãn chê. Nếu quan hệ trên OOF vẫn đúng ở test thì xác suất "
        "thua như vậy chỉ khoảng 2%, nên nhóm cho rằng phần cộng thêm không có lợi trên phân bố của test và chọn mô hình đơn giản nhất "
        "được cả OOF lẫn tập công khai ủng hộ. Bản ghép cột #92 (công khai 0,9567) cần khoảng 115 checkpoint, 64 GB trọng số, nên không "
        "chạy được trên Colab T4; phần điểm công khai cao hơn của nó chủ yếu đến từ việc chọn cột theo đúng 220 mẫu công khai."],
    "4. Huấn luyện mô hình cuối": [
        "Mô hình gốc là Qwen/Qwen3.5-9B-Base (phần văn bản), thêm một lớp tuyến tính 21 đầu ra trên token cuối, dùng sigmoid và "
        "BCEWithLogitsLoss. Nhóm fine-tune theo QLoRA: mô hình gốc nạp 4-bit NF4 (double quant, tính toán fp16), LoRA r = 32, alpha 64, "
        "dropout 0,05 gắn vào mọi lớp chiếu (q/k/v/o, gate/up/down, in_proj_qkv, in_proj_z, out_proj), còn lớp phân loại được train đầy "
        "đủ. Tham số: max_len 320, batch 4 tích lũy 2 bước, lr 1e-4 (lớp phân loại 1e-3), weight decay 0,01, warmup 5%, 3 epoch, đánh "
        "giá 2 lần mỗi epoch và giữ checkpoint có ABSA-F1 validation cao nhất. Lặp lại cho 5 fold với 4 seed (2024, 7, 99, 314) được 20 "
        "adapter, mỗi adapter khoảng 1,8 giờ, tổng 35,4 giờ GPU.",
        "Phần cứng: Kaggle Tesla T4 15 GB, RAM 31 GB; Python 3.13, torch 2.11.0 (CUDA 13.0), transformers 5.20.2, peft 0.22.0, "
        "bitsandbytes 0.50.2; VRAM dùng tối đa 9,0 GB."],
    "5. Ngưỡng và hậu xử lý": [
        "Xác suất cuối là trung bình sigmoid của 20 adapter. Mỗi cột có ngưỡng riêng (21 ngưỡng), quét từ 0,05 đến 0,95 với bước 0,01 "
        "trên OOF; nhóm lấy trung vị của các ngưỡng cho F1 gần cực đại để ngưỡng ổn định hơn. Khi khen hoặc chê bằng 1 thì nhắc được "
        "đặt bằng 1. Không ghép thêm mô hình nào khác."],
    "6. Kết quả và hạn chế": [
        "Trên OOF 5 fold, ABSA-F1 đạt 0,926 (khoảng tin cậy 95% bootstrap từ 0,922 đến 0,931), F1 khen 0,954, F1 chê 0,898; điểm công "
        "khai 0,9465. Chạy lại KPW2.18.py với KPW2.18.pkl trên GPU T4, kết quả khớp {khop} ô nhãn với submission.csv ({tg}).",
        "Tiện nghi là khía cạnh khó nhất (F1 khen 0,867, chê 0,885) vì phạm vi rộng và hay chồng lấn với phòng. Nhãn yếu nhất là vị "
        "trí chê (0,829): ít mẫu, và mô hình hay nhầm tiếng ồn trong phòng với tiếng ồn bên ngoài. Về hạn chế, mô hình 9B cần GPU, nhãn "
        "train còn nhiễu ở ranh giới giữa các khía cạnh, và OOF đo trên phân bố của train nên lệch so với test."],
}
BANG = [("TF-IDF + hồi quy logistic", "0,752", "0,825", "0,680", "43 giây (CPU)"),
        ("PhoBERT-base + label-attention", "0,899", "0,937", "0,860", "≈26 phút (GPU)"),
        ("XLM-R-large + label-attention", "0,905", "0,944", "0,867", "≈1,5 giờ (T4)"),
        ("Ensemble 12 encoder (PhoBERT, XLM-R)", "0,923", "0,951", "0,895", "≈27 giờ (T4)"),
        ("Qwen3-8B QLoRA, 25 adapter", "0,924", "0,953", "0,894", "≈49 giờ (T4)"),
        ("Qwen3.5-9B QLoRA, 20 adapter (nộp)", "0,926", "0,954", "0,898", "≈35 giờ (T4)"),
        ("Qwen3.5 + prompt quy ước + XLM-R", "0,930", "0,956", "0,904", "≈66 giờ (T4)")]
THANH_VIEN = [("Trần Thị Anh Xuân", "231124029244"), ("Nguyễn Văn An", "231121514101"), ("Huỳnh Bá Thức", "241124029240")]


def pid():
    return "%08X" % random.randint(0x10000000, 0x7FFFFFFF)


def text_of(p):
    return "".join(re.findall(r"<w:t[^>]*>([^<]*)</w:t>", p))


def set_text(p, s, keep_gray=False):
    """Thay toàn bộ chữ của đoạn p (1 run) bằng s; bỏ chữ xám nghiêng của mẫu."""
    runs = re.findall(r"<w:r>.*?</w:r>|<w:r [^>]*>.*?</w:r>", p, flags=re.S)
    if not runs:   # ô trống của mẫu: tạo run mới, lấy định dạng chữ trong pPr của đoạn
        m = re.search(r"<w:pPr>.*?(<w:rPr>.*?</w:rPr>).*?</w:pPr>", p, flags=re.S)
        r0 = f"<w:r>{m.group(1) if m else ''}<w:t>x</w:t></w:r>"
        p = p.replace("</w:p>", r0 + "</w:p>"); runs = [r0]
    r0 = runs[0]
    if not keep_gray:
        r0 = r0.replace('<w:color w:val="595959"/>', "").replace("<w:i/>", "").replace("<w:iCs/>", "")
    r0 = re.sub(r"<w:t[^>]*>[^<]*</w:t>", f'<w:t xml:space="preserve">{escape(s)}</w:t>', r0, count=1)
    head = p[:p.index(runs[0])]; tail = p[p.rindex(runs[-1]) + len(runs[-1]):]
    p = head + r0 + tail
    return re.sub(r'w14:paraId="[0-9A-F]+"', f'w14:paraId="{pid()}"', p, count=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--khop", default="…"); ap.add_argument("--tg", default="…"); ap.add_argument("--link", default="…")
    ap.add_argument("--link_gd", default="")
    ap.add_argument("--phan_cong"); ap.add_argument("--out", default=str(REPO / "nop/KPW2.18.docx"))
    a = ap.parse_args()
    random.seed(218)
    W = Path("/var/tmp/kpw_docx_build"); shutil.rmtree(W, ignore_errors=True); W.mkdir(parents=True)
    with zipfile.ZipFile(REPO / "GuiSV/KPWX.Y.docx") as z:
        z.extractall(W / "u")
    subprocess.run([sys.executable, str(SKILL / "merge_runs.py"), str(W / "u")], check=True, capture_output=True)
    f = W / "u/word/document.xml"; x = f.read_text(encoding="utf-8")
    paras = lambda: re.findall(r"<w:p[ >].*?</w:p>", x, flags=re.S)  # noqa: E731

    def find(prefix):
        m = [p for p in paras() if text_of(p).startswith(prefix)]
        assert m, prefix
        return m[0]

    # tiêu đề, thành viên, bỏ dòng lưu ý
    p = find("TÓM TẮT PHƯƠNG PHÁP"); x = x.replace(p, set_text(p, "TÓM TẮT PHƯƠNG PHÁP - NHÓM KPW2.18"))
    mem = [q for q in paras() if text_of(q).startswith("Họ tên - Mã SV")]
    x = x.replace(mem[0], "".join(set_text(mem[0], f"{t} - {m};") for t, m in THANH_VIEN)).replace(mem[1], "")
    x = x.replace(find("(Lưu ý: Tối đa 3 trang"), "")
    # các mục nội dung: đoạn "Ví dụ" ngay sau tiêu đề mục
    for tieu_de, doan in NOI_DUNG.items():
        ps = paras(); i = [k for k, q in enumerate(ps) if text_of(q).startswith(tieu_de)][0]
        vd = ps[i + 1]; assert text_of(vd).startswith("Ví dụ"), (tieu_de, text_of(vd)[:40])
        x = x.replace(vd, "".join(set_text(vd, s.format(khop=a.khop, tg=a.tg)) for s in doan))
    # bảng 1: so sánh mô hình
    t1 = re.findall(r"<w:tbl>.*?</w:tbl>", x, flags=re.S)[0]
    rows = re.findall(r"<w:tr[ >].*?</w:tr>", t1, flags=re.S)
    mau = rows[1]
    def hang(vals, dam=False):
        r = mau
        for c in re.findall(r"<w:p[ >].*?</w:p>", mau, flags=re.S):
            pass
        cs = re.findall(r"<w:p[ >].*?</w:p>", r, flags=re.S)
        for c, v in zip(cs, vals):
            n = set_text(c, v)
            if dam:
                n = n.replace("<w:rPr><w:sz", "<w:rPr><w:b/><w:sz")
            r = r.replace(c, n, 1)
        return re.sub(r'w14:paraId="[0-9A-F]+"', f'w14:paraId="{pid()}"', r, count=1)
    t1n = t1.replace("".join(rows[1:]), "".join(hang(v, "(nộp)" in v[0]) for v in BANG))
    x = x.replace(t1, t1n)
    # mục 7: phân công
    x = x.replace(find("Ví dụ: "), "")
    t2 = re.findall(r"<w:tbl>.*?</w:tbl>", x, flags=re.S)[1]
    pc = json.load(open(a.phan_cong, encoding="utf-8")) if a.phan_cong else [[t, "", "", ""] for t, _ in THANH_VIEN]
    rows2 = re.findall(r"<w:tr[ >].*?</w:tr>", t2, flags=re.S)
    t2n = t2
    for r, vals in zip(rows2, [["STT", "Họ tên", "Nhiệm vụ", "Mức độ đóng góp (%)", "Ghi chú"]]
                       + [[str(k + 1)] + list(v) for k, v in enumerate(pc)] + [["Tổng", "100%", "", ""]]):   # hàng Tổng: ô gộp, 4 ô
        cs = re.findall(r"<w:p[ >].*?</w:p>", r, flags=re.S); rn = r
        for c, v in zip(cs, vals):
            rn = rn.replace(c, set_text(c, v) if text_of(c) or v else c.replace('<w:color w:val="595959"/>', ""), 1)
        t2n = t2n.replace(r, rn, 1)
    x = x.replace(t2, t2n)
    p = find("Link tải KPWX.Y.pkl")
    gd = re.search(r"/d/([A-Za-z0-9_-]+)", a.link_gd).group(1) if a.link_gd else None
    dong = ([set_text(p, f"Link tải KPW2.18.pkl (6,43 GB, Google Drive): {a.link_gd}"),
             set_text(p, f'Tải thẳng trên Colab: !wget -O KPW2.18.pkl "https://drive.usercontent.google.com/download?id={gd}&export=download&confirm=t"'),
             set_text(p, f'Link dự phòng (OneDrive): {a.link}. Tải thẳng: !wget -O KPW2.18.pkl "{a.link}&download=1"')]
            if gd else [set_text(p, f"Link tải KPW2.18.pkl (6,43 GB): {a.link}"),
                        set_text(p, f'Tải thẳng trên Colab: !wget -O KPW2.18.pkl "{a.link}&download=1"')])
    x = x.replace(p, "".join(dong)
                  + set_text(p, "sha256 b3cde330a8930c000ab4e23212e2442f721baa21236d8b827dffcc055db48c3f · md5 2e18377702f115aef17597e842b0e73f. "
                                "Mô hình gốc Qwen/Qwen3.5-9B-Base tự tải từ Hugging Face khi chạy KPW2.18.py (cần GPU T4 và Internet)."))
    x = x.replace('<w:color w:val="595959"/>', "")
    f.write_text(x, encoding="utf-8")
    out = Path(a.out); out.parent.mkdir(exist_ok=True); out.unlink(missing_ok=True)
    subprocess.run(f'cd "{W}/u" && zip -qXr "{out}" .', shell=True, check=True)
    r = subprocess.run([sys.executable, str(SKILL / "office/validate.py"), str(out), "--original", str(REPO / "GuiSV/KPWX.Y.docx")],
                       capture_output=True, text=True)
    print(r.stdout[-800:], r.stderr[-400:]); print("Đã ghi", out)


if __name__ == "__main__":
    main()
