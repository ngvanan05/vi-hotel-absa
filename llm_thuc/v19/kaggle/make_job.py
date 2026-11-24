"""Tạo thư mục job: notebook = train_kaggle.ipynb + 1 ô đầu giải nén code & dữ liệu nhúng (base64 tar.gz)."""
import base64, io, json, re, sys, tarfile, nbformat
user, tag, epochs, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
P = '/home/claude/absa'
buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode='w:gz', compresslevel=9) as t:
    for f in ['absa_utils.py', 'train_transformer.py', 'data/train.csv', 'data/test_blind.csv', 'data/folds.csv', 'data/score_absa.py', 'data/nhan_da_sua.csv', 'data/du_lieu_them.csv', 'data/du_lieu_them_synth.csv']:
        t.add(f'{P}/{f}', arcname=f)
b64 = base64.b64encode(buf.getvalue()).decode()
nb = nbformat.read(f'{P}/train_kaggle.ipynb', 4)
for c in nb.cells:
    if c.cell_type == 'code' and re.search(r'^TAG\s*=', c.source, re.M):
        c.source = re.sub(r'^TAG\s*=.*$', f"TAG    = '{tag}'", c.source, count=1, flags=re.M)
        c.source = re.sub(r'^EPOCHS\s*=.*$', f'EPOCHS = {epochs}', c.source, count=1, flags=re.M)
cell = nbformat.v4.new_code_cell("import base64, io, os, tarfile\nos.makedirs('/kaggle/working/bundle', exist_ok=True)\n"
                                 f"B64 = '{b64}'\n"
                                 "tarfile.open(fileobj=io.BytesIO(base64.b64decode(B64)), mode='r:gz').extractall('/kaggle/working/bundle')\n"
                                 "print(os.listdir('/kaggle/working/bundle'), os.listdir('/kaggle/working/bundle/data'))")
nb.cells.insert(1, cell)
import os; os.makedirs(out, exist_ok=True)
nbformat.write(nb, f'{out}/train_kaggle.ipynb')
slug = f"{user}/absa-{tag.replace('_', '-')}"
json.dump({"id": slug, "title": slug.split('/')[1], "code_file": "train_kaggle.ipynb", "language": "python", "kernel_type": "notebook",
           "is_private": True, "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
           "dataset_sources": [], "competition_sources": [], "kernel_sources": []}, open(f'{out}/kernel-metadata.json', 'w'), indent=1)
print(slug, 'notebook KB:', os.path.getsize(f'{out}/train_kaggle.ipynb') // 1024)
