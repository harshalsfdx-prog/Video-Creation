"""Runs gen.py on a Kaggle GPU without opening a browser, then downloads the pictures.

    python run_images.py <prompts.json> <out_dir> [--slug story-images]

Needs ~/.kaggle/kaggle.json (never commit it). The username is read from that file, not stored here.
"""
import base64
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
KAGGLE = str(Path(sys.executable).with_name('kaggle.exe' if sys.platform == 'win32' else 'kaggle'))

args = sys.argv[1:]
prompts, out_dir = Path(args[0]).resolve(), Path(args[1]).resolve()
slug = args[args.index('--slug') + 1] if '--slug' in args else 'story-images'
user = json.loads((Path.home() / '.kaggle' / 'kaggle.json').read_text())['username']
kid = f'{user}/{slug}'

build = Path(os.environ.get('LOCALAPPDATA', HERE)) / 'animation-work' / 'kaggle' / slug   # outside OneDrive: sync locks folders
shutil.rmtree(build, ignore_errors=True)
build.mkdir(parents=True, exist_ok=True)
jobs = json.loads(prompts.read_text(encoding='utf-8'))
# reference pictures (paths relative to the prompts file) travel inside gen.py as base64 JPEG
for k, rel in jobs.pop('init_files', {}).items():
    jpg = build / f'{k}.jpg'
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', str(prompts.parent / rel), '-q:v', '2', str(jpg)], check=True)
    jobs.setdefault('inits', {})[k] = base64.b64encode(jpg.read_bytes()).decode()
code = args[args.index('--code') + 1] if '--code' in args else 'images/gen.py'     # motion/gen.py for clips
src = (HERE / code).read_text(encoding='utf-8').replace('__JOBS__', repr(jobs))
(build / 'gen.py').write_text(src, encoding='utf-8')
(build / 'kernel-metadata.json').write_text(json.dumps({
    'id': kid, 'title': slug, 'code_file': 'gen.py', 'language': 'python', 'kernel_type': 'script',
    'is_private': True, 'enable_gpu': True, 'enable_internet': True,
    'dataset_sources': [], 'competition_sources': [], 'kernel_sources': [],
    'model_sources': [jobs['kaggle_model']] if jobs.get('kaggle_model') else []}, indent=1))


def kg(*a, check=True):
    r = subprocess.run([KAGGLE, *a], capture_output=True, text=True, encoding='utf-8', errors='replace')
    if check and r.returncode:
        sys.exit(f'kaggle {" ".join(a)} failed:\n{r.stdout}\n{r.stderr}')
    return r.stdout.strip()


print(kg('kernels', 'push', '-p', str(build)))
t0 = time.time()
while True:
    time.sleep(20)
    st = kg('kernels', 'status', kid, check=False)
    print(f'{time.time() - t0:5.0f}s  {st}', flush=True)
    if any(w in st.lower() for w in ('complete', 'error', 'cancel')):
        break
out_dir.mkdir(parents=True, exist_ok=True)
print(kg('kernels', 'output', kid, '-p', str(out_dir), '--force', check=False))
for f in sorted(out_dir.glob('*')):
    print(' ', f.name, f.stat().st_size)
