"""Tạo job Kaggle cho LLM (QLoRA): python make_llm_job.py <user> <tag> <model_id> "<folds gpu0>" "<folds gpu1>" <out_dir> [extra args]"""
import base64, io, json, os, sys, tarfile, nbformat
user, tag, model, f0, f1, out = sys.argv[1:7]
extra = " ".join(sys.argv[7:])
P = "/home/claude/absa"
buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=9) as t:
    for f in ["absa_utils.py", "train_transformer.py", "train_llm.py", "infer_llm.py", "data/train.csv", "data/test_blind.csv",
              "data/folds.csv", "data/score_absa.py", "data/nhan_da_sua.csv", "data/du_lieu_them.csv"]:
        t.add(f"{P}/{f}", arcname=f)
b64 = base64.b64encode(buf.getvalue()).decode()
C = []
C.append(nbformat.v4.new_markdown_cell(f"# ABSA – LLM QLoRA `{model}` (tag `{tag}`)\nMỗi GPU T4 chạy một nhóm fold. Kết quả: `outputs_{tag}.zip` (xác suất OOF/test, log, adapter LoRA)."))
C.append(nbformat.v4.new_code_cell(
    "import base64, io, os, tarfile, subprocess, time, glob\nos.chdir('/kaggle/working')\n"
    f"B64 = '{b64}'\n"
    "tarfile.open(fileobj=io.BytesIO(base64.b64decode(B64)), mode='r:gz').extractall('/kaggle/working', filter='data')\n"
    "print(os.listdir('.'), os.listdir('data'))"))
C.append(nbformat.v4.new_code_cell(
    "!pip install -q -U bitsandbytes peft\n"
    "!python -c 'from transformers import Qwen3_5TextForSequenceClassification' 2>/dev/null || pip install -q -U transformers\n"
    "!nvidia-smi --query-gpu=name,memory.total --format=csv\n"
    "!python -c \"import torch, transformers, peft, bitsandbytes, platform; print('python', platform.python_version(), '| torch', torch.__version__, '| cuda', torch.version.cuda, '| transformers', transformers.__version__, '| peft', peft.__version__, '| bnb', bitsandbytes.__version__)\"\n"
    "!pip freeze | grep -iE \"^(torch|transformers|tokenizers|safetensors|numpy|pandas|scikit-learn|peft|bitsandbytes|accelerate)==\" > requirements_llm_gpu.txt; cat requirements_llm_gpu.txt"))
C.append(nbformat.v4.new_code_cell(
    f"TAG, MODEL = '{tag}', '{model}'\n"
    f"COMMON = f'--model {{MODEL}} --tag {{TAG}} {extra}'\n"
    f"parts = [{f0!r}, {f1!r}]\n"
    "procs = []\n"
    "for g, folds in enumerate(parts):\n"
    "    if not folds.strip(): continue\n"
    "    cmd = f'CUDA_VISIBLE_DEVICES={g} python train_llm.py {COMMON} --folds {folds} > train_gpu{g}.log 2>&1'\n"
    "    print(cmd); procs.append((g, subprocess.Popen(cmd, shell=True)))\n"
    "    time.sleep(90)   # lệch giờ tải mô hình giữa 2 tiến trình\n"
    "t0 = time.time()\n"
    "while any(p.poll() is None for _, p in procs):\n"
    "    time.sleep(300)\n"
    "    for g, _ in procs:\n"
    "        L = open(f'train_gpu{g}.log').read().splitlines()\n"
    "        V = [l for l in L if 'val ABSA' in l or 'xong' in l or 'Error' in l]; I = [l for l in L if ' it ' in l]\n"
    "        print(f'[gpu{g}]', (I[-1][:120] if I else '...'), '||', (V[-1][:120] if V else 'chưa có val'), flush=True)\n"
    "print('exit codes', [p.returncode for _, p in procs], f'{(time.time()-t0)/60:.0f} phút')\n"
    "for g, _ in procs: print(f'--- gpu{g} tail'); print(open(f'train_gpu{g}.log').read()[-3000:])"))
C.append(nbformat.v4.new_code_cell(
    f"!zip -q -r outputs_{tag}.zip outputs models requirements_llm_gpu.txt train_gpu*.log\n!ls -la outputs_{tag}.zip; rm -rf ~/.cache/huggingface"))
nb = nbformat.v4.new_notebook(); nb.cells = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
os.makedirs(out, exist_ok=True); nbformat.write(nb, f"{out}/train_llm_kaggle.ipynb")
slug = f"{user}/absa-{tag.replace('_', '-')}" + os.environ.get("SLUG_SUFFIX", "")
json.dump({"id": slug, "title": slug.split("/")[1], "code_file": "train_llm_kaggle.ipynb", "language": "python", "kernel_type": "notebook",
           "is_private": True, "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
           "dataset_sources": [], "competition_sources": [], "kernel_sources": []}, open(f"{out}/kernel-metadata.json", "w"), indent=1)
print(slug, os.path.getsize(f"{out}/train_llm_kaggle.ipynb") // 1024, "KB")
