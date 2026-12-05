"""Joins the story pictures into a 9:16 video: slow camera moves, lantern flicker, night grade, film grain,
mouth flaps on the speaking character (from the voice loudness), Hindi captions and the mixed audio.

    python voice.py && python audio.py && python compose.py          -> out/jaagte_raho.mp4
    python compose.py --snap 3,7,14,20,26,30                          -> out/snaps/*.png (quick check)

Light enough for a laptop or a GitHub runner: pictures are moved and graded with Pillow + numpy, ffmpeg encodes.
"""
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.io import wavfile

HERE = Path(__file__).resolve().parent
IMG = HERE / 'images'
OUT = HERE / 'out'
W, H, FPS = 1080, 1920, 30
XFADE = 0.35

tl = json.loads((HERE / 'voice' / 'timeline.json').read_text(encoding='utf-8'))
TOTAL = tl['total']

# shot look: picture, (zoom from, to), (centre from, to) as fractions of the picture, colour grade, effects
SHOTS = {
    'lane':         dict(img='lane.png', clip='lane_walk.mp4', zoom=(1.0, 1.06), c=((.5, .55), (.5, .5)), grade=(.62, .7, .95), flicker=.05),
    'kaka_talk':    dict(img='kaka.png', zoom=(1.08, 1.2), c=((.56, .56), (.56, .58)), grade=(1.0, .88, .75),
                         flicker=.07, talk=True),
    'haveli':       dict(img='haveli.png', zoom=(1.0, 1.15), c=((.5, .5), (.5, .45)), grade=(.55, .63, .92)),
    'window_ghost': dict(img='window_ghost.png', clip='window_ghost_move.mp4', zoom=(1.0, 1.08), c=((.5, .5), (.5, .45)), grade=(.58, .66, .95),
                         flicker=.04, pulse=True),
    'kaka_scared':  dict(img='kaka.png', zoom=(1.2, 1.4), c=((.56, .58), (.56, .6)), grade=(.62, .76, 1.05),
                         flicker=.05, talk=True, shake=3.0),
    'window_empty': dict(img='window_empty.png', zoom=(1.18, 1.0), c=((.5, .45), (.5, .5)), grade=(.58, .66, .95), flicker=.05),
    'behind':       dict(img='behind.png', clip='behind_move.mp4', zoom=(1.0, 1.05), c=((.5, .45), (.5, .45)), grade=(.58, .66, .95),
                         slam=True, shake=10.0, hardcut=True),
}
MOUTH = {'kaka.png': ['kaka.png', 'kaka_half.png', 'kaka_open.png']}   # closed, half, open
CROP_TOP = {'kaka.png': 100 / 1152}       # keep the generator's corner scribble out of frame

# ---------- shot spans: each line's shot runs from just before its voice to the next shot ----------
lines = tl['lines']
spans = []
for i, ln in enumerate(lines):
    a = 0.0 if i == 0 else (lines[i - 1]['end'] + ln['start']) / 2
    b = TOTAL if i == len(lines) - 1 else (ln['end'] + lines[i + 1]['start']) / 2
    spans.append((a, b, ln))

_cache = {}


def picture(name):
    if name not in _cache:
        _cache[name] = Image.open(IMG / name).convert('RGB')
    return _cache[name]


def clip_frames(name):
    """all frames of a motion clip (made on Kaggle) as Pillow images"""
    key = 'clip:' + name
    if key not in _cache:
        p = IMG / name
        w, h = map(int, subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
                                        'stream=width,height', '-of', 'csv=p=0', str(p)],
                                       capture_output=True, text=True, check=True).stdout.strip().split(','))
        raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(p), '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'],
                             capture_output=True, check=True).stdout
        a = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)
        _cache[key] = [Image.fromarray(f) for f in a]
    return _cache[key]


def voice_env(i):
    """0..1 loudness per video frame for line i, used for the mouth"""
    sr, x = wavfile.read(HERE / 'voice' / f'line_{i:02d}.wav')
    x = x.astype(np.float32)
    hop = sr // FPS
    n = len(x) // hop
    rms = np.sqrt(np.mean(x[:n * hop].reshape(n, hop) ** 2, axis=1))
    return rms / (np.percentile(rms, 90) + 1e-6)


ENV = {i: voice_env(i) for i, ln in enumerate(lines) if SHOTS[ln['shot']].get('talk')}


def mouth_level(i, t):
    ln = lines[i]
    k = int((t - ln['start']) * FPS)
    env = ENV[i]
    if k < 0 or k >= len(env) or t > ln['end']:
        return 0
    v = max(env[max(k - 1, 0):k + 1])            # hold a frame so the mouth doesn't buzz
    return 2 if v > .6 else 1 if v > .22 else 0


def ease(u):
    return u * u * (3 - 2 * u)


def smooth_noise(t, seed, rate=9.0):
    """cheap 1-D value noise in -1..1"""
    x = t * rate + seed * 17.3
    i, f = int(math.floor(x)), x - math.floor(x)
    r = lambda n: (math.sin(n * 12.9898 + seed * 78.233) * 43758.5453) % 1 * 2 - 1
    return r(i) + (r(i + 1) - r(i)) * ease(f)


yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
VIG = (1 - 0.55 * np.clip(((xx / W - .5) ** 2 * 1.6 + (yy / H - .5) ** 2) * 2.2, 0, 1) ** 1.4)[..., None]
rng = np.random.default_rng(7)
GRAIN = [rng.normal(0, 7, (H, W, 1)).astype(np.float32) for _ in range(6)]


def shot_frame(idx, t):
    a, b, ln = spans[idx]
    s = SHOTS[ln['shot']]
    u = min(max((t - a) / max(b - a, 1e-3), 0), 1)
    name = s['img']
    if s.get('talk'):
        name = MOUTH[name][mouth_level(idx, t)]
    if s.get('clip') and (IMG / s['clip']).exists():          # moving shot: play the clip stretched over the shot
        fr = clip_frames(s['clip'])
        im = fr[min(int(u * len(fr)), len(fr) - 1)]
    else:
        im = picture(name)
    iw, ih = im.size
    fw, fh = (iw, iw * 16 / 9) if iw * 16 / 9 <= ih else (ih * 9 / 16, ih)     # biggest 9:16 box
    z = s['zoom'][0] + (s['zoom'][1] - s['zoom'][0]) * ease(u)
    if s.get('slam'):                                                       # punch-in on the scare
        z += 0.35 * math.exp(-(t - a) * 6)
    cx = s['c'][0][0] + (s['c'][1][0] - s['c'][0][0]) * ease(u)
    cy = s['c'][0][1] + (s['c'][1][1] - s['c'][0][1]) * ease(u)
    cw, ch = fw / z, fh / z
    x0, y0 = cx * iw - cw / 2, cy * ih - ch / 2
    if s.get('shake'):
        amp = s['shake'] * (1 + 3 * math.exp(-(t - a) * 4) if s.get('slam') else 1)
        x0 += smooth_noise(t, 1, 14) * amp
        y0 += smooth_noise(t, 2, 14) * amp
    x0 = min(max(x0, 0), iw - cw)
    y0 = min(max(y0, CROP_TOP.get(s['img'], 0) * ih), ih - ch)
    fr = np.asarray(im.resize((W, H), Image.BICUBIC, box=(x0, y0, x0 + cw, y0 + ch)), dtype=np.float32)
    gain = 1 + s.get('flicker', 0) * smooth_noise(t, idx + 3)
    if s.get('pulse'):
        gain *= 1 + 0.06 * math.sin(t * 5)
    fr *= np.array(s['grade'], np.float32) * gain
    if s.get('slam') and t - a < 0.12:                                      # white flash
        fr = fr * 0.3 + 255 * 0.7
    return fr


def frame(t):
    idx = next(i for i, (a, b, _) in enumerate(spans) if t < b or i == len(spans) - 1)
    fr = shot_frame(idx, t)
    a = spans[idx][0]
    if idx > 0 and t - a < XFADE and not SHOTS[spans[idx][2]['shot']].get('hardcut'):
        k = ease((t - a) / XFADE)
        fr = fr * k + shot_frame(idx - 1, t) * (1 - k)
    fr *= VIG
    fr += GRAIN[int(t * FPS) % len(GRAIN)]
    fade = min(1, t / 0.6, (TOTAL - t) / 1.4)                              # fade in from / out to black
    if fade < 1:
        fr *= max(fade, 0)
    return np.clip(fr, 0, 255).astype(np.uint8)


# ---------- captions (ASS: libass shapes Devanagari properly; Pillow here can't) ----------
FONT = 'Nirmala UI' if sys.platform == 'win32' else 'Noto Sans Devanagari'
COLOR = {'N': '&H00FFFFFF', 'K': '&H0033D7FF', 'B': '&H004040FF'}            # ASS is BGR: white, yellow, red


def ts(x):
    x = max(x, 0)
    return f'{int(x // 3600)}:{int(x % 3600 // 60):02d}:{x % 60:05.2f}'


def captions(path):
    ev = []
    for ln in lines:
        words = ln['words'] or [{'w': ln['text'], 's': ln['start'], 'e': ln['end']}]
        chunks = [words[k:k + 3] for k in range(0, len(words), 3)]
        for j, ch in enumerate(chunks):
            s = ch[0]['s']
            e = chunks[j + 1][0]['s'] if j + 1 < len(chunks) else ln['end'] + 0.35
            text = ' '.join(w['w'] for w in ch)
            ev.append(f"Dialogue: 0,{ts(s)},{ts(e)},Cap,,0,0,0,,{{\\c{COLOR[ln['who']]}\\fad(60,60)}}{text}")
    title = tl['title']
    ev.append(f'Dialogue: 1,{ts(0.15)},{ts(1.6)},Title,,0,0,0,,{{\\fad(250,400)}}{title}')
    ev.append(f'Dialogue: 1,{ts(TOTAL - 1.7)},{ts(TOTAL)},Title,,0,0,0,,{{\\fad(300,0)}}{title}...')
    path.write_text(f"""[Script Info]
ScriptType: v4.00+
PlayResX: {W}
PlayResY: {H}
WrapStyle: 0

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cap,{FONT},100,&H00FFFFFF,&H00FFFFFF,&H00000000,&H90000000,1,0,0,0,100,100,0,0,1,8,3,2,80,80,540,1
Style: Title,{FONT},150,&H002020E0,&H00FFFFFF,&H00000000,&H90000000,1,0,0,0,100,100,0,0,1,9,4,5,60,60,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
""" + '\n'.join(ev) + '\n', encoding='utf-8')


def main():
    OUT.mkdir(exist_ok=True)
    args = sys.argv[1:]
    if '--snap' in args:
        d = OUT / 'snaps'
        d.mkdir(exist_ok=True)
        for t in [float(x) for x in args[args.index('--snap') + 1].split(',')]:
            Image.fromarray(frame(t)).save(d / f'snap_{t:05.2f}.png')
        print('snaps ->', d)
        return
    captions(OUT / 'captions.ass')
    if '--captions' in args:
        return
    audio = OUT / 'mix.wav' if (OUT / 'mix.wav').exists() else HERE / 'voice' / 'voiceover.wav'
    final = OUT / 'jaagte_raho.mp4'
    n = int(round(TOTAL * FPS))
    ff = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}',
                           '-r', str(FPS), '-i', '-', '-i', str(audio), '-vf', 'subtitles=captions.ass',
                           '-c:v', 'libx264', '-preset', 'medium', '-crf', '21', '-maxrate', '7M', '-bufsize', '14M',   # grain is costly: cap ~30 MB
                           '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
                           '-c:a', 'aac', '-b:a', '192k', '-shortest', final.name], stdin=subprocess.PIPE, cwd=OUT)
    for k in range(n):
        ff.stdin.write(frame(k / FPS).tobytes())
        if k % 150 == 0:
            print(f'  frame {k}/{n}', flush=True)
    ff.stdin.close()
    if ff.wait():
        sys.exit('ffmpeg failed')
    print('done:', final)


main()
