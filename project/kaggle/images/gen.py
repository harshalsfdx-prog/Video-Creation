# Kaggle GPU script: text -> 2D cartoon story pictures with a free SDXL model.
# The prompts are embedded by run_images.py; writes PNGs to /kaggle/working/.
# Works without internet: if a Kaggle Model (e.g. stabilityai/stable-diffusion-xl) is attached, it loads from /kaggle/input.
import glob
import os
import socket
import subprocess
import sys
import time

JOBS = __JOBS__                          # run_images.py embeds the prompts here (script kernels upload only this file)

try:
    socket.create_connection(('huggingface.co', 443), timeout=8).close()
    online = True
except OSError:
    online = False
print('internet:', online, flush=True)
if online:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'diffusers', 'transformers', 'accelerate'], check=False)

import torch  # noqa: E402
from diffusers import AutoPipelineForText2Image, DPMSolverMultistepScheduler  # noqa: E402

print('cuda:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-', flush=True)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
dtype = torch.float16 if dev == 'cuda' else torch.float32

# an attached Kaggle Model wins over a Hugging Face download
local = sorted(glob.glob('/kaggle/input/**/model_index.json', recursive=True))
print('local models:', local, flush=True)
if local:
    MODEL = os.path.dirname(local[0])
elif online:
    MODEL = JOBS.get('model', 'Lykon/dreamshaper-xl-v2-turbo')
else:
    sys.exit('NO MODEL: no internet and no Kaggle Model attached under /kaggle/input')

t0 = time.time()
kw = {'torch_dtype': dtype, 'use_safetensors': True}
if dev == 'cuda' and glob.glob(os.path.join(MODEL, 'unet', '*fp16*')) or (dev == 'cuda' and not local):
    kw['variant'] = 'fp16'
pipe = AutoPipelineForText2Image.from_pretrained(MODEL, **kw)
pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, use_karras_sigmas=True,
                                                         algorithm_type=JOBS.get('sampler', 'dpmsolver++'))
pipe = pipe.to(dev)
print(f'model {MODEL} loaded in {time.time() - t0:.0f}s', flush=True)

style = JOBS.get('style', '')
neg = JOBS.get('negative', '')
inits, inpaint = {}, None
if JOBS.get('inits'):                    # base64 JPEGs embedded by run_images.py (e.g. a locked character face)
    import base64
    import io

    from PIL import Image, ImageDraw, ImageFilter
    from diffusers import AutoPipelineForInpainting
    inits = {k: Image.open(io.BytesIO(base64.b64decode(v))).convert('RGB') for k, v in JOBS['inits'].items()}
    inpaint = AutoPipelineForInpainting.from_pipe(pipe)

for job in JOBS['images']:
    t1 = time.time()
    g = torch.Generator(dev).manual_seed(job.get('seed', 1))
    common = dict(prompt=f"{job['prompt']}, {job.get('style', style)}", negative_prompt=job.get('negative', neg),
                  num_inference_steps=job.get('steps', JOBS.get('steps', 30)), guidance_scale=job.get('cfg', JOBS.get('cfg', 6.5)),
                  generator=g)
    if job.get('init'):                  # repaint only an ellipse (e.g. the mouth) and keep every other pixel
        base = inits[job['init']]
        mask = Image.new('L', base.size, 0)
        ImageDraw.Draw(mask).ellipse(job['box'], fill=255)
        soft = mask.filter(ImageFilter.GaussianBlur(job.get('feather', 10)))
        out = inpaint(image=base, mask_image=mask, width=base.width, height=base.height,
                      strength=job.get('strength', 0.85), **common).images[0].resize(base.size)
        img = Image.composite(out, base, soft)
    else:
        img = pipe(width=job.get('width', JOBS.get('width', 896)), height=job.get('height', JOBS.get('height', 1152)),
                   **common).images[0]
    img.save(f"/kaggle/working/{job['name']}.png")
    print(f"{job['name']}: {time.time() - t1:.1f}s", flush=True)
print(f'all done in {time.time() - t0:.0f}s')
