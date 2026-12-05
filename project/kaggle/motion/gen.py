# Kaggle GPU script: picture -> short moving clip with the free Wan 2.2 TI2V-5B model (Apache-2.0).
# The jobs and the start pictures (base64 JPEG) are embedded by run_images.py --code motion/gen.py.
# Writes /kaggle/working/<name>.mp4 for each clip.
import os
import subprocess
import sys
import time

JOBS = __JOBS__

os.environ.setdefault('HF_HOME', '/tmp/hf')            # the model is ~30 GB; /kaggle/working only holds 20 GB
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'diffusers', 'transformers', 'accelerate', 'ftfy',
                'imageio', 'imageio-ffmpeg'], check=False)

import base64  # noqa: E402
import io  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from diffusers import AutoencoderKLWan, WanImageToVideoPipeline  # noqa: E402
from diffusers.utils import export_to_video  # noqa: E402
from PIL import Image  # noqa: E402

print('cuda:', torch.cuda.is_available(), [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], flush=True)
MODEL = JOBS.get('model', 'Wan-AI/Wan2.2-TI2V-5B-Diffusers')
# T4 has no fast bfloat16: run the transformer in float16, keep the VAE in float32 so colours don't break
DT = torch.bfloat16 if torch.cuda.is_bf16_supported() and 'T4' not in torch.cuda.get_device_name(0) else torch.float16
t0 = time.time()
vae = AutoencoderKLWan.from_pretrained(MODEL, subfolder='vae', torch_dtype=torch.float32)
pipe = WanImageToVideoPipeline.from_pretrained(MODEL, vae=vae, torch_dtype=DT)
pipe.enable_model_cpu_offload()
print(f'model loaded in {time.time() - t0:.0f}s, dtype {DT}', flush=True)

inits = {k: Image.open(io.BytesIO(base64.b64decode(v))).convert('RGB') for k, v in JOBS.get('inits', {}).items()}
W, H = JOBS.get('width', 480), JOBS.get('height', 832)
neg = JOBS.get('negative', '')
for job in JOBS['clips']:
    t1 = time.time()
    img = inits[job['init']]
    # cover-crop the start picture to the clip size
    s = max(W / img.width, H / img.height)
    img = img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS)
    l, t = (img.width - W) // 2, (img.height - H) // 2
    img = img.crop((l, t, l + W, t + H))
    frames = pipe(image=img, prompt=job['prompt'], negative_prompt=job.get('negative', neg), height=H, width=W,
                  num_frames=job.get('frames', JOBS.get('frames', 73)), num_inference_steps=JOBS.get('steps', 30),
                  guidance_scale=JOBS.get('cfg', 5.0), generator=torch.Generator('cpu').manual_seed(job.get('seed', 1))).frames[0]
    arr = np.asarray(frames[len(frames) // 2], dtype=np.float32)
    print(f"{job['name']}: {len(frames)} frames in {time.time() - t1:.0f}s, mid-frame mean {np.nanmean(arr):.3f}", flush=True)
    export_to_video(frames, f"/kaggle/working/{job['name']}.mp4", fps=JOBS.get('fps', 24))
print(f'all done in {time.time() - t0:.0f}s')
