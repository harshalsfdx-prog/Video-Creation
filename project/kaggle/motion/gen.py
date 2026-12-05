# GPU script (Kaggle or Colab): picture -> short moving clip with the free Wan 2.2 TI2V-5B model (Apache-2.0).
# Jobs and start pictures (base64 JPEG) are embedded by run_images.py / colab/run.py. Writes <out>/<name>.mp4.
# Built for a 15 GB T4 with only ~12 GB of system RAM (free Colab): the parts are loaded one at a time straight
# onto the GPU, the big text encoder is dropped after the prompts are encoded.
import gc
import os
import subprocess
import sys
import time

JOBS = __JOBS__

os.environ.setdefault('HF_HOME', '/tmp/hf')
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'diffusers', 'transformers', 'accelerate', 'ftfy',
                'imageio', 'imageio-ffmpeg'], check=False)

import base64  # noqa: E402
import io  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from diffusers import AutoencoderKLWan, WanImageToVideoPipeline, WanTransformer3DModel  # noqa: E402
from diffusers.utils import export_to_video  # noqa: E402
from PIL import Image  # noqa: E402
from transformers import AutoTokenizer, UMT5EncoderModel  # noqa: E402

OUT = '/kaggle/working'
MODEL = JOBS.get('model', 'Wan-AI/Wan2.2-TI2V-5B-Diffusers')
print('cuda:', torch.cuda.get_device_name(0), flush=True)
t0 = time.time()

# 1) prompts -> embeddings (T5 overflows in float16, so bfloat16 here; it runs once per prompt)
tok = AutoTokenizer.from_pretrained(MODEL, subfolder='tokenizer')
te = UMT5EncoderModel.from_pretrained(MODEL, subfolder='text_encoder', torch_dtype=torch.bfloat16, device_map='cuda')


@torch.no_grad()
def embed(text):
    ids = tok([text], padding='max_length', max_length=512, truncation=True, add_special_tokens=True, return_tensors='pt')
    n = int(ids.attention_mask.sum())
    e = te(ids.input_ids.cuda(), ids.attention_mask.cuda()).last_hidden_state[:, :n]
    e = torch.cat([e, e.new_zeros(1, 512 - n, e.shape[-1])], 1)       # same padding the pipeline uses
    return e.to(torch.float16)


neg_text = JOBS.get('negative', '')
embs = {j['name']: (embed(j['prompt']), embed(j.get('negative', neg_text))) for j in JOBS['clips']}
del te
gc.collect()
torch.cuda.empty_cache()
print(f'prompts encoded in {time.time() - t0:.0f}s', flush=True)

# 2) video model on the GPU, VAE in float32 (tiled so decoding fits)
tr = WanTransformer3DModel.from_pretrained(MODEL, subfolder='transformer', torch_dtype=torch.float16, device_map='cuda')
# 10 GB of float16 weights leave too little room on a T4: store them as float8 (5 GB), compute in float16
tr.enable_layerwise_casting(storage_dtype=torch.float8_e4m3fn, compute_dtype=torch.float16)
gc.collect()
torch.cuda.empty_cache()
vae = AutoencoderKLWan.from_pretrained(MODEL, subfolder='vae', torch_dtype=torch.float32).to('cuda')
pipe = WanImageToVideoPipeline.from_pretrained(MODEL, transformer=tr, vae=vae, text_encoder=None, tokenizer=tok,
                                               torch_dtype=torch.float16)
pipe.to('cuda')
try:
    pipe.vae.enable_tiling()
except Exception as e:  # noqa: BLE001
    print('no vae tiling:', e)
print(f'video model ready in {time.time() - t0:.0f}s, GPU mem {torch.cuda.memory_allocated() / 1e9:.1f} GB', flush=True)

inits = {k: Image.open(io.BytesIO(base64.b64decode(v))).convert('RGB') for k, v in JOBS.get('inits', {}).items()}
W, H = JOBS.get('width', 544), JOBS.get('height', 960)
for job in JOBS['clips']:
    t1 = time.time()
    img = inits[job['init']]
    s = max(W / img.width, H / img.height)                  # cover-crop to the clip size
    img = img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS)
    l, t = (img.width - W) // 2, (img.height - H) // 2
    img = img.crop((l, t, l + W, t + H))
    pe, ne = embs[job['name']]
    frames = pipe(image=img, prompt_embeds=pe, negative_prompt_embeds=ne, height=H, width=W,
                  num_frames=job.get('frames', JOBS.get('frames', 73)), num_inference_steps=JOBS.get('steps', 30),
                  guidance_scale=JOBS.get('cfg', 5.0), generator=torch.Generator('cpu').manual_seed(job.get('seed', 1))).frames[0]
    mid = np.asarray(frames[len(frames) // 2], dtype=np.float32)
    print(f"{job['name']}: {len(frames)} frames in {time.time() - t1:.0f}s, mid-frame mean {np.nanmean(mid):.3f}", flush=True)
    export_to_video(frames, f"{OUT}/{job['name']}.mp4", fps=JOBS.get('fps', 24))
print(f'all done in {time.time() - t0:.0f}s')
