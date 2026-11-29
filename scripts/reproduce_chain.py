"""Chuỗi ghép cột tạo bản đại diện (dùng chung cho reproduce_best.py và bao_cao.py).

Mỗi bước: thay các cột nhãn bằng cột của nguồn tương ứng, rồi nhac = max(nhac, khen, che).
Bắt đầu từ nguồn A (final_v22 --w_b21 0.4). Tên nguồn: xem docstring scripts/reproduce_best.py.
"""
CHAIN = [
    {"nhan_vien_khen": "X03", "an_uong_khen": "X01", "an_uong_che": "X07", "tien_nghi_che": "X07"},                      # v21z_01 (#59)
    {"nhan_vien_khen": "AUG30"},                                                                                       # v21z_02 (#69)
    {"nhan_vien_khen": "D", "sach_se_che": "D", "an_uong_khen": "D", "an_uong_che": "D", "tien_nghi_khen": "E"},       # v21z_03 (#70)
    {"vi_tri_che": "C"},                                                                                               # v21z_05 (#80)
    {"nhan_vien_khen": "W73", "sach_se_che": "D2", "an_uong_khen": "C2", "an_uong_che": "W75", "tien_nghi_che": "Y62"},  # v21z_06
    {"tien_nghi_khen": "F50"},                                                                                         # v21z_07 (#92)
]
