"""Synthesizes the music (tanpura drone + bansuri-like flute) and the sound effects for the crow story,
timed to the same beats crow.html uses, then mixes them under the voice.

    python audio.py            -> voice/music.wav, voice/sfx.wav, voice/mix.wav, out/pyaasa_kauwa.mp4
"""
import json
import subprocess
import wave
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt

HERE = Path(__file__).resolve().parent
SR = 44100
rng = np.random.default_rng(7)
tl = json.loads((HERE / 'voice' / 'timeline.json').read_text(encoding='utf-8'))
TOTAL = tl['total']
N = int(TOTAL * SR) + SR
B = {l['beat']: l for l in tl['lines']}

# ---- the same story times as crow.html
T_FLY = B['fly']['start'] - 0.3
T_FIND = B['find']['start'] - 0.25
T_LAND = B['find']['end'] - 1.2
T_HOP = B['peek']['start'] + 0.2
T_TRY = B['try']['start']
T_THINK = B['think']['start']
T_STONE = B['stones']['start'] + 0.1
T_DRINK = B['drink']['start']
T_MORAL = B['moral']['start'] - 0.2
CYC = min(1.75, (B['stones']['end'] + 0.3 - T_STONE) / 4)
TK = [T_STONE + CYC * k for k in range(4)]
T_TAKEOFF = B['drink']['end'] - 2.0
DROP_AT, LIFT_AT, RIM_Y, W_LOW, W_HIGH = 0.74, 0.36, 0.92, 0.14, 0.8


def bp(x, lo, hi, order=2):
    return sosfilt(butter(order, [lo, hi], btype='band', fs=SR, output='sos'), x)


def lp(x, f, order=2):
    return sosfilt(butter(order, f, btype='low', fs=SR, output='sos'), x)


def add(buf, t0, sig, gain=1.0):
    i = int(t0 * SR)
    if i >= len(buf) or i + len(sig) <= 0:
        return
    j = min(len(buf), i + len(sig))
    buf[max(0, i):j] += gain * sig[max(0, -i):j - i]


def tt(d):
    return np.arange(int(d * SR)) / SR


def adsr(n, a=0.01, r=0.1):
    e = np.ones(n)
    na, nr = max(1, int(a * SR)), max(1, int(r * SR))
    e[:na] = np.linspace(0, 1, na)
    e[-nr:] *= np.linspace(1, 0, nr)
    return e


# ------------------------------------------------------------ sound effects
def flap():
    t = tt(0.16)
    n = rng.standard_normal(len(t))
    return bp(n, 250, 1800) * np.exp(-t * 28) * (1 - np.exp(-t * 400)) * 0.9


def tok(f=380):                          # beak or feet on clay
    t = tt(0.12)
    s = np.sin(2 * np.pi * f * t) * np.exp(-t * 45) + 0.5 * np.sin(2 * np.pi * f * 2.7 * t) * np.exp(-t * 70)
    return s + bp(rng.standard_normal(len(t)), 1500, 5000) * np.exp(-t * 200) * 0.4


def clack():                             # pebble on pebble
    t = tt(0.08)
    a = np.sin(2 * np.pi * 2300 * t) * np.exp(-t * 120)
    return a + np.roll(a, int(0.025 * SR)) * 0.6


def plop(depth=1.0):                     # pebble into water: rising bubble + splash
    t = tt(0.35)
    f = 260 + 700 * (1 - np.exp(-t * 30))
    bub = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 18)
    spl = bp(rng.standard_normal(len(t)), 800, 6000) * np.exp(-t * 22) * 0.35
    return (bub * (0.7 + 0.3 * depth) + spl)


def sip():
    t = tt(0.16)
    f = 420 + 600 * (1 - np.exp(-t * 40))
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 30) * 0.7


def caw():                               # a hoarse "kaa": falling saw tone, nasal formants, roughness
    t = tt(0.32)
    f = 560 - 140 * t / 0.32
    ph = 2 * np.pi * np.cumsum(f) / SR
    saw = sum(np.sin(k * ph) / k for k in range(1, 18))
    rough = 1 + 0.35 * np.sin(2 * np.pi * 55 * t)
    s = bp(saw * rough, 900, 1700) * 1.4 + bp(saw * rough, 2300, 3200) * 0.8
    return s * adsr(len(t), 0.02, 0.12)


def cicadas(d):
    t = tt(d)
    n = bp(rng.standard_normal(len(t)), 4200, 6500, 3)
    chirp = 0.5 + 0.5 * np.sin(2 * np.pi * 38 * t)
    swell = 0.6 + 0.4 * np.sin(2 * np.pi * 0.23 * t)
    return n * chirp * swell


def bell(f=880, d=2.6):
    t = tt(d)
    return sum(a * np.sin(2 * np.pi * f * m * t) * np.exp(-t * k) for m, a, k in [(1, 1, 1.6), (2.76, .45, 2.8), (5.4, .2, 4.5), (8.9, .08, 6)])


def water_y(t):
    s = 0
    for k in TK:
        a, b = k + CYC * DROP_AT + 0.15, k + CYC * DROP_AT + 0.45
        u = np.clip((t - a) / (b - a), 0, 1)
        s += u * u * (3 - 2 * u)
    return W_LOW + (W_HIGH - W_LOW) / 4 * s


sfx = np.zeros(N)
add(sfx, 0.0, cicadas(T_FIND + 1.5) * adsr(int((T_FIND + 1.5) * SR), 0.8, 2.0), 0.10)
# flying: tired flaps, with two glides
t = T_FLY + 0.1
while t < T_FIND:
    dip = any(a <= t < a + d for a, d in [(T_FLY + 1.8, 0.9), (T_FLY + 3.3, 0.7)])
    if not dip:
        add(sfx, t, flap(), 0.55)
    t += 0.24
for k in range(5):                                   # landing flaps, then the feet
    add(sfx, T_LAND - 0.55 + k * 0.11, flap(), 0.6)
add(sfx, T_LAND, tok(240), 0.25)
add(sfx, T_LAND + 0.45, caw(), 0.32)
add(sfx, T_LAND + 0.85, caw(), 0.28)
for k in range(3):                                   # hop up to the rim
    add(sfx, T_HOP + 0.05 + k * 0.13, flap(), 0.55)
add(sfx, T_HOP + 0.6, tok(330), 0.35)
for i in range(3):                                   # three tries: beak taps the clay neck
    add(sfx, T_TRY + 0.4 + i * 1.15 + 0.4, tok(520), 0.3)
for k, t0 in enumerate(TK):                          # four pebbles
    add(sfx, t0 + 0.02, flap(), 0.45); add(sfx, t0 + 0.12, flap(), 0.4)
    add(sfx, t0 + CYC * 0.22, tok(220), 0.18)
    add(sfx, t0 + CYC * LIFT_AT - 0.02, clack(), 0.35)
    add(sfx, t0 + CYC * 0.45, flap(), 0.45); add(sfx, t0 + CYC * 0.55, flap(), 0.4)
    add(sfx, t0 + CYC * 0.64, tok(330), 0.25)
    t_drop = t0 + CYC * DROP_AT
    wy = water_y(t_drop)
    fall = np.sqrt(max(0.01, RIM_Y + 0.05 - wy) / 4.2)
    add(sfx, t_drop + fall, plop(1 - k * 0.2), 0.55)
for i in range(4):                                   # drinking
    add(sfx, T_DRINK + 0.2 + i * 0.75 + 0.3, sip(), 0.45)
add(sfx, T_TAKEOFF - 0.35, caw(), 0.35)              # happy caw, then off he goes
t = T_TAKEOFF
while t < T_MORAL + 2.5:
    add(sfx, t, flap(), 0.55 * max(0.1, 1 - (t - T_TAKEOFF) / 5))
    t += 0.12 if t < T_TAKEOFF + 0.8 else 0.2
add(sfx, B['moral']['start'] - 0.1, bell(1174.7), 0.22)
add(sfx, B['moral']['start'] + 0.05, bell(1760, 3.0), 0.12)

# ------------------------------------------------------------ music: tanpura + bansuri in D
D3 = 146.83
def hz(semi, base=293.66):
    return base * 2 ** (semi / 12)


def tanpura_pluck(f, d=3.2):
    t = tt(d)
    s = np.zeros(len(t))
    for k in range(1, 14):                           # jawari: bright, slowly shifting upper partials
        amp = (1 / k) * (0.6 + 0.4 * np.sin(2 * np.pi * (0.4 + 0.07 * k) * t + k))
        s += amp * np.sin(2 * np.pi * f * k * t * (1 + 0.0004 * k))
    return s * np.exp(-t * 0.9) * (1 - np.exp(-t * 60))


def flute(f, d):
    t = tt(d)
    vib = 1 + 0.006 * np.sin(2 * np.pi * 5.2 * t) * np.clip(t / 0.25, 0, 1)
    ph = 2 * np.pi * np.cumsum(f * vib) / SR
    tone = np.sin(ph) + 0.18 * np.sin(2 * ph) + 0.06 * np.sin(3 * ph)
    breath = bp(rng.standard_normal(len(t)), f * 0.9, f * 3.5) * 0.12
    return (tone + breath) * adsr(len(t), 0.07, min(0.25, d * 0.4))


music = np.zeros(N)
# drone: Pa Sa Sa Sa(low), all through; it thins out in the sad part
cyc = [hz(-5, D3 * 2) / 2, D3, D3, D3 / 2]
t, i = 0.2, 0
while t < TOTAL:
    g = 0.55 if T_TRY <= t < T_STONE else 0.75
    add(music, t, tanpura_pluck(cyc[i % 4]), g * (0.8 if i % 4 else 1))
    t += 0.8; i += 1

Q = 0.6                                               # beat length for the flute
calm = [(0, 2, 0), (2, 1, 2), (3, 1, 4), (4, 3, 7), (8, 1, 9), (9, 1, 7), (10, 2, 4), (12, 1, 2), (13, 3, 0),
        (17, 1, 4), (18, 1, 7), (19, 2, 9), (21, 1, 7), (22, 4, 4)]
for b, d, n in calm:                                  # morning in the heat, gentle
    st = 0.8 + b * Q
    if st < T_HOP:
        add(music, st, flute(hz(n), d * Q * 0.95), 0.32)
sad = [(0, 3, 7), (3, 2, 5), (5, 3, 3), (9, 2, 2), (11, 4, 0), (16, 3, 3), (19, 2, 2), (21, 5, -2)]
for b, d, n in sad:                                   # looking in, trying, giving up (minor colour)
    st = T_HOP + 0.4 + b * 0.75
    if st < T_THINK + 4.5:
        add(music, st, flute(hz(n), d * 0.75 * 0.95), 0.26)
add(music, T_THINK + 4.9, flute(hz(7), 0.5), 0.3)     # the idea: a bright lift
add(music, T_THINK + 5.4, flute(hz(12), 1.2), 0.3)
for k, t0 in enumerate(TK):                           # one rising note per pebble
    st = t0 + CYC * DROP_AT + 0.3
    add(music, st, flute(hz([0, 4, 7, 12][k]), 0.9), 0.33)
happy = [(0, 1, 12), (1, 1, 9), (2, 1, 7), (3, 1, 9), (4, 2, 12), (6, 1, 14), (7, 1, 12), (8, 3, 9), (11, 1, 7), (12, 4, 12)]
for b, d, n in happy:                                 # drinking, flying off
    st = T_DRINK + 0.1 + b * 0.42
    if st < B['moral']['start']:
        add(music, st, flute(hz(n), d * 0.42 * 0.95), 0.3)
add(music, B['moral']['start'], flute(hz(12), TOTAL - B['moral']['start'] - 0.2), 0.3)
for n, g in [(0, .12), (4, .09), (7, .09)]:            # soft chord under the moral
    add(music, B['moral']['start'] + 0.2, flute(hz(n - 12), TOTAL - B['moral']['start'] - 0.4), g)

fade = np.ones(N); fl = int(2.0 * SR); end = int(TOTAL * SR)
fade[end - fl:end] = np.linspace(1, 0, fl); fade[end:] = 0
music *= fade; sfx *= fade
music = lp(music, 7000)


def write(path, x, peak=0.89):
    x = x[:end]
    x = x / max(1e-9, np.abs(x).max()) * peak
    st = np.stack([x, x], 1)
    with wave.open(str(path), 'wb') as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((st * 32767).astype('<i2').tobytes())


V = HERE / 'voice'
write(V / 'music.wav', music)
write(V / 'sfx.wav', sfx)

# mix: voice on top, music ducked under the voice, sfx at a steady level
mix = V / 'mix.wav'
subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', str(V / 'voiceover.wav'), '-i', str(V / 'music.wav'), '-i', str(V / 'sfx.wav'),
                '-filter_complex',
                '[0:a]aresample=44100,asplit=2[v][key];'
                '[1:a]volume=0.32[m];[m][key]sidechaincompress=threshold=0.03:ratio=6:attack=20:release=400[md];'
                '[2:a]volume=0.55[s];'
                '[v][md][s]amix=inputs=3:normalize=0,loudnorm=I=-14:TP=-1.5:LRA=11,aresample=44100[out]',   # reels loudness
                '-map', '[out]', str(mix)], check=True)
silent = HERE / 'out' / 'pyaasa_kauwa_silent.mp4'
final = HERE / 'out' / 'pyaasa_kauwa.mp4'
subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', str(silent), '-i', str(mix), '-map', '0:v', '-map', '1:a',
                '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k', '-shortest', str(final)], check=True)
print('done:', final)
