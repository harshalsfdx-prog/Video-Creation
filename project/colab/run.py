"""Runs one of the Kaggle GPU scripts on Google Colab (or any GPU box) instead.

    !git clone -q --depth 1 https://github.com/harshalsfdx-prog/Video-Creation /content/vc
    !python /content/vc/project/colab/run.py images/gen.py kaggle/images/scenes_jaagte_raho.json /content/out

<code> is relative to project/kaggle/, <jobs> relative to project/. Reference pictures in "init_files"
(relative to the jobs file) are embedded the same way run_images.py does it for Kaggle.
"""
import base64
import io
import json
import subprocess
import sys
from pathlib import Path

from PIL import Image

PROJECT = Path(__file__).resolve().parent.parent
code, jobs_path, out = sys.argv[1], PROJECT / sys.argv[2], Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
jobs = json.loads(jobs_path.read_text(encoding='utf-8'))
jobs.pop('kaggle_model', None)
for k, rel in jobs.pop('init_files', {}).items():
    buf = io.BytesIO()
    Image.open(jobs_path.parent / rel).convert('RGB').save(buf, 'JPEG', quality=95)
    jobs.setdefault('inits', {})[k] = base64.b64encode(buf.getvalue()).decode()
src = (PROJECT / 'kaggle' / code).read_text(encoding='utf-8')
src = src.replace('__JOBS__', repr(jobs)).replace('/kaggle/working', str(out))
script = out.parent / '_run_gen.py'
script.write_text(src, encoding='utf-8')
sys.exit(subprocess.run([sys.executable, '-u', str(script)]).returncode)
