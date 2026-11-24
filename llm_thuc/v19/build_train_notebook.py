"""Sinh train_kaggle.ipynb – notebook chạy train_transformer.py trên GPU Kaggle/Colab."""
import nbformat as nbf

nb = nbf.v4.new_notebook(); C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s))
code = lambda s: C.append(nbf.v4.new_code_cell(s))

md("""# Train transformer 5-fold trên GPU (Kaggle / Colab)

**Chuẩn bị:** tải lên thư mục dự án gồm `absa_utils.py`, `train_transformer.py`, `data/` (`train.csv`, `test_blind.csv`, `folds.csv`, `score_absa.py`).
- Kaggle: tạo Dataset **ở chế độ Private** rồi Add Input; bật Accelerator **GPU T4 x2**; bật Internet để tải mô hình từ HuggingFace.
- Colab: Runtime → GPU; tải thư mục dự án lên Drive rồi mount.

Mỗi fold ghi ra `outputs/oof_<tag>_f<k>.npy`, `outputs/test_<tag>_f<k>.npy`, `outputs/log_<tag>_f<k>.json` và `models/<tag>/fold<k>.safetensors`. Nếu phiên bị ngắt, chỉ cần chạy lại những fold còn thiếu.""")

code("""import os, subprocess, sys, glob, shutil
SRC = None
for f in glob.glob('/kaggle/input/**/train_transformer.py', recursive=True) + glob.glob('/content/drive/MyDrive/absa/train_transformer.py') + glob.glob('/kaggle/working/bundle/train_transformer.py'):
    SRC = os.path.dirname(f)                      # tự dò thư mục dự án
if SRC is None and os.path.exists('/content'):
    from google.colab import drive; drive.mount('/content/drive'); SRC = '/content/drive/MyDrive/absa'
WORK = '/kaggle/working' if os.path.exists('/kaggle/working') else '/content/work'
os.makedirs(WORK, exist_ok=True)
for f in ['absa_utils.py', 'train_transformer.py']: shutil.copy(f'{SRC}/{f}', WORK)
os.makedirs(f'{WORK}/data', exist_ok=True)
DSRC = f'{SRC}/data' if os.path.isdir(f'{SRC}/data') else SRC     # dataset có thư mục data/ hoặc để phẳng
for f in ['train.csv', 'test_blind.csv', 'folds.csv', 'score_absa.py', 'submission_demo.csv', 'du_lieu_them.csv', 'du_lieu_them_synth.csv', 'nhan_da_sua.csv']:
    if os.path.exists(f'{DSRC}/{f}'): shutil.copy(f'{DSRC}/{f}', f'{WORK}/data/')
os.chdir(WORK); print('SRC', SRC, '-> WORK', WORK); print(os.listdir('data'))
!nvidia-smi --query-gpu=name,memory.total --format=csv
!pip install -q safetensors
!python -c "import torch, transformers, platform; print('python', platform.python_version(), '| torch', torch.__version__, '| cuda', torch.version.cuda, '| transformers', transformers.__version__)"
!pip freeze | grep -iE "^(torch|transformers|tokenizers|safetensors|numpy|pandas|scikit-learn|sentencepiece|accelerate)==" > requirements_gpu.txt; cat requirements_gpu.txt""")

md("""## Cấu hình – chỉ cần đổi `TAG`

| TAG | Mô hình | Ghi chú | Thời gian 5 fold, 8 epoch, T4 x2 |
|---|---|---|---|
| `xlmr_large_e8` | xlm-roberta-large | mô hình chính | ~1,5 giờ |
| `xlmr_large_s2` | xlm-roberta-large, seed khác | ghép seed | ~1,5 giờ |
| `e5_large` | intfloat/multilingual-e5-large | cùng kiến trúc XLM-R-large, học trước khác → đa dạng | ~1,5 giờ |
| `phobert_large` | vinai/phobert-large | chuyên tiếng Việt, cần tách từ (pyvi) | ~1,2 giờ |
| `visobert` | uitnlp/visobert | base, học trên mạng xã hội tiếng Việt | ~25 phút |

Mỗi TAG lưu kết quả riêng trong `outputs/`, không ghi đè nhau.""")
code("""TAG    = 'e5_large'              # chọn 1 trong PRESETS bên dưới
EPOCHS = 8
FOLDS  = [0, 1, 2, 3, 4]          # chạy một phần nếu cần chia phiên: vd [0,1,2] rồi [3,4]
USE_FGM = True
PRESETS = {
    'xlmr_large_e8': ('xlm-roberta-large',             ''),
    'xlmr_large_s2': ('xlm-roberta-large',             '--seed 2026'),
    'e5_large':      ('intfloat/multilingual-e5-large', '--seed 7'),
    'e5_large_s2':   ('intfloat/multilingual-e5-large', '--seed 77'),
    'e5_large_s3':   ('intfloat/multilingual-e5-large', '--seed 777'),
    'xlmr_large_s2e8': ('xlm-roberta-large',            '--seed 2026'),
    'bge_m3':        ('BAAI/bge-m3',                    '--seed 21'),
    'e5_large_aug':  ('intfloat/multilingual-e5-large', '--seed 7 --label_fix data/nhan_da_sua.csv --extra_csv data/du_lieu_them.csv --extra_repeat 2'),
    'phobert_large': ('vinai/phobert-large',            '--segment --seed 11'),
    'visobert':      ('uitnlp/visobert',                '--lr 3e-5 --head_lr 2e-4 --bs 16 --accum 1 --seed 13'),
    # đầu label attention (mỗi nhãn một truy vấn attention), lr đầu 1e-3, tối đa 15 epoch, dừng sớm sau 3 epoch không tăng
    'xlmr_la':       ('xlm-roberta-large',             '--head la --lr 1e-5 --head_lr 1e-3 --patience 6 --seed 42'),
    'xlmr_la_s2':    ('xlm-roberta-large',             '--head la --lr 1e-5 --head_lr 1e-3 --patience 6 --seed 2026'),
    'xlmr_la_pw':    ('xlm-roberta-large',             '--head la --lr 1e-5 --head_lr 1e-3 --patience 6 --seed 42 --loss pw'),
    'xlmr_la_asl':   ('xlm-roberta-large',             '--head la --lr 1e-5 --head_lr 1e-3 --patience 6 --seed 42 --loss asl'),
    'xlmr_la_synth': ('xlm-roberta-large',             '--head la --lr 1e-5 --head_lr 1e-3 --patience 6 --seed 42 --extra_csv data/du_lieu_them_synth.csv'),
    'e5_la':         ('intfloat/multilingual-e5-large', '--head la --lr 1e-5 --head_lr 1e-3 --patience 6 --seed 7'),
}
MODEL, OPT = PRESETS[TAG]
if '--segment' in OPT: subprocess.run('pip install -q pyvi', shell=True, check=True)
COMMON = f'--model {MODEL} --tag {TAG} --max_len 256 --bs 8 --accum 2 --epochs {EPOCHS} --lr 1.2e-5 --head_lr 1e-4 --llrd 0.9 --save_model {OPT}'
EXTRA  = '--fgm_eps 0.5 --fgm_start_epoch 1' if USE_FGM else '--fgm_eps 0'
# Dữ liệu thêm do LLM sinh / nhãn đã làm sạch (nếu có): EXTRA += ' --extra_csv data/du_lieu_them.csv'
done = [k for k in FOLDS if os.path.exists(f'outputs/oof_{TAG}_f{k}.npy')]
todo = [k for k in FOLDS if k not in done]; print(MODEL, '|', COMMON, EXTRA); print('đã xong', done, '| còn', todo)""")

code("""import torch, time
n_gpu = torch.cuda.device_count(); print('GPU:', n_gpu)
t0 = time.time()
if n_gpu >= 2 and len(todo) >= 2:
    parts = [todo[0::2], todo[1::2]]
    procs = []
    for g, part in enumerate(parts):
        cmd = f"CUDA_VISIBLE_DEVICES={g} python train_transformer.py {COMMON} {EXTRA} --folds {' '.join(map(str, part))} > train_gpu{g}.log 2>&1"
        print(cmd); procs.append(subprocess.Popen(cmd, shell=True))
    while any(p.poll() is None for p in procs):
        time.sleep(300)
        for g in range(2): print(f'[gpu{g}]', open(f'train_gpu{g}.log').read().strip().splitlines()[-1][:160])
    print('exit codes', [p.returncode for p in procs])
elif todo:
    subprocess.run(f"python train_transformer.py {COMMON} {EXTRA} --folds {' '.join(map(str, todo))}", shell=True, check=True)
print(f'Tổng thời gian {(time.time() - t0) / 60:.1f} phút')""")

code("""# Điểm nhanh trên OOF (đủ 5 fold) + đóng gói kết quả để tải về
import numpy as np, pandas as pd, json
from absa_utils import COLS, tune_thresholds, absa_f1
tr = pd.read_csv('data/train.csv').merge(pd.read_csv('data/folds.csv'), on='id'); Y = tr[COLS].values
ks = [k for k in range(5) if os.path.exists(f'outputs/oof_{TAG}_f{k}.npy')]
for k in ks:
    l = json.load(open(f'outputs/log_{TAG}_f{k}.json')); print(f"fold {k}: best val {l['best_val']:.4f} | {l['train_time_s']/60:.1f} phút | seed {l['seed']}")
if len(ks) == 5:
    oof = np.zeros(Y.shape)
    for k in ks: oof[tr.fold.values == k] = np.load(f'outputs/oof_{TAG}_f{k}.npy')
    print(f'OOF ABSA-F1 @0.5 = {absa_f1(Y, oof >= .5):.4f} | ngưỡng tối ưu = {absa_f1(Y, oof >= tune_thresholds(oof, Y)):.4f}')
!zip -q -r outputs_{TAG}.zip outputs requirements_gpu.txt train_gpu*.log
print('Tải về: outputs_' + TAG + '.zip (xác suất + log); models/' + TAG + '/ (trọng số fp16, ~1.1GB/fold) – Kaggle: Output tab; Colab: copy sang Drive')""")

nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nb["metadata"]["accelerator"] = "GPU"
nbf.write(nb, "train_kaggle.ipynb"); print("ok")
