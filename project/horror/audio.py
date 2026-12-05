"""Horror bed + sound effects synthesised from scratch (nothing downloaded), placed on the voice timeline,
mixed under the voice and loudness-normalised.   voice/voiceover.wav + timeline.json -> out/mix.wav
"""
import json
import subprocess
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfilt

HERE = Path(__file__).resolve().parent
OUT = HERE / 'out'
SR = 48000
rng = np.random.default_rng(3)

tl = json.loads((HERE / 'voice' / 'timeline.json').read_text(encoding='utf-8'))
TOTAL = tl['total']
N = int(TOTAL * SR)
t = np.arange(N) / SR
lines = tl['lines']


def bp(x, lo, hi, order=2):
    return sosfilt(butter(order, [lo, hi], 'bandpass', fs=SR, output='sos'), x)


def lp(x, f, order=2):
    return sosfilt(butter(order, f, 'lowpass', fs=SR, output='sos'), x)


def env_at(start, dur, attack=0.01, decay=None):
    """mask that is 1 inside [start, start+dur] with soft edges"""
    e = np.zeros(N)
    i0, i1 = int(start * SR), min(int((start + dur) * SR), N)
    if i1 <= i0:
        return e
    k = np.arange(i1 - i0) / SR
    e[i0:i1] = np.minimum(1, k / attack) * (np.exp(-k / decay) if decay else 1)
    return e


def shot_start(name):
    return next(ln['start'] for ln in lines if ln['shot'] == name)


music = np.zeros(N)
sfx = np.zeros(N)

# low drone: detuned fifths that swell slowly and grow towards the end
grow = 0.55 + 0.45 * (t / TOTAL)
drone = sum(np.sin(2 * np.pi * f * t + p) * a for f, p, a in [(55, 0, 1), (55.6, 1, .8), (82.4, 2, .45), (110.7, 3, .2)])
music += drone * (0.6 + 0.4 * np.sin(2 * np.pi * t / 7)) * grow * 0.18
# wind: band-limited noise with a slow sweep
wind = bp(rng.normal(0, 1, N), 250, 1100) * (0.5 + 0.5 * np.sin(2 * np.pi * t / 5.3 + 1)) ** 2
music += wind * 0.12

# crickets in the village lane
lane_end = lines[1]['start']
for c in np.arange(0.2, lane_end, 0.42):
    for j in range(3):
        st = c + j * 0.055 + rng.uniform(0, .02)
        e = env_at(st, 0.035, 0.004, 0.012)
        sfx += np.sin(2 * np.pi * 4600 * t) * e * 0.05

# lantern creak / footsteps on the first shot
for k, st in enumerate(np.arange(1.0, lane_end - 0.5, 0.62)):
    e = env_at(st, 0.12, 0.003, 0.03)
    sfx += lp(rng.normal(0, 1, N) * e, 900) * 0.35

# ghost entrance: rising whisper swell before her first line, then a soft high tremolo under it
g0 = shot_start('window_ghost')
sw = env_at(g0 - 1.6, 1.8, 1.5)
sfx += bp(rng.normal(0, 1, N), 2500, 7000) * sw * 0.2
gl = next(ln for ln in lines if ln['shot'] == 'window_ghost')
trem = env_at(gl['start'] - .3, gl['end'] - gl['start'] + 1.2, 0.5, 2.5)
sfx += (np.sin(2 * np.pi * 932 * t) + np.sin(2 * np.pi * 988 * t)) * (0.5 + 0.5 * np.sin(2 * np.pi * 7 * t)) * trem * 0.03

# heartbeat while Kaka is scared
sc = next(ln for ln in lines if ln['shot'] == 'kaka_scared')
for st in np.arange(sc['start'] - 0.4, lines[-1]['start'] - 0.3, 0.78):
    for d, a in [(0, 1), (0.2, 0.7)]:
        e = env_at(st + d, 0.18, 0.004, 0.05)
        sfx += np.sin(2 * np.pi * 52 * t) * e * a * 0.55

# the scare: boom + noise hit + screeching cluster
b0 = shot_start('behind') - 0.25
boom = env_at(b0, 3.0, 0.003, 0.7)
sfx += np.sin(2 * np.pi * (38 + 30 * np.exp(-(t - b0).clip(0) * 6)) * t) * boom * 0.9
sfx += lp(rng.normal(0, 1, N), 3000) * env_at(b0, 0.6, 0.002, 0.12) * 0.6
cl = env_at(b0, 3.5, 0.02, 1.4)
sfx += sum(np.sin(2 * np.pi * f * t) for f in (1244, 1318, 1396, 1975)) * (0.6 + 0.4 * np.sin(2 * np.pi * 11 * t)) * cl * 0.05
music *= 1 - 0.85 * env_at(b0 - 1.2, 1.2, 0.8)            # silence right before the hit
# end card thud
sfx += np.sin(2 * np.pi * 45 * t) * env_at(TOTAL - 1.7, 1.6, 0.003, 0.4) * 0.6

# duck music + sfx bed under speech
sr, v = wavfile.read(HERE / 'voice' / 'voiceover.wav')
v = v.astype(np.float32) / 32768
v = np.pad(v, (0, max(0, N - len(v))))[:N]
lvl = lp(np.abs(v), 6)
duck = 1 - 0.45 * np.clip(lvl / (np.percentile(lvl, 95) + 1e-9), 0, 1)
mix = v * 1.0 + music * duck + sfx * (0.4 + 0.6 * duck)
mix /= np.max(np.abs(mix)) + 1e-9
OUT.mkdir(exist_ok=True)
raw = OUT / 'mix_raw.wav'
wavfile.write(raw, SR, (mix * 0.9 * 32767).astype(np.int16))
subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', str(raw), '-af', 'loudnorm=I=-14:TP=-1.5:LRA=11', '-ar', '48000',
                str(OUT / 'mix.wav')], check=True)
print('mix ->', OUT / 'mix.wav')
