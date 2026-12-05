"""script.json -> voice/line_XX.mp3 + voice/timeline.json (line start/end + word timings, seconds)
and voice/voiceover.wav (all lines joined with gaps).

    python voice.py
"""
import asyncio
import json
import subprocess
from pathlib import Path

import edge_tts

HERE = Path(__file__).resolve().parent
OUT = HERE / 'voice'
LEAD = 0.6      # silence before the first line
GAP = 0.45      # silence between lines
TAIL = 1.8      # silence after the last line


async def tts(text, voice, rate, mp3, tries=5):
    for k in range(tries):
        try:
            return await tts_once(text, voice, rate, mp3)
        except edge_tts.exceptions.EdgeTTSException as e:
            print(f'  retry {k + 1}: {type(e).__name__}')
            await asyncio.sleep(2 + 2 * k)
    raise SystemExit('edge-tts kept failing; try again later')


async def tts_once(text, voice, rate, mp3):
    com = edge_tts.Communicate(text, voice, rate=rate, boundary='WordBoundary')
    words = []
    with open(mp3, 'wb') as f:
        async for ch in com.stream():
            if ch['type'] == 'audio':
                f.write(ch['data'])
            elif ch['type'] == 'WordBoundary':
                words.append({'w': ch['text'], 's': ch['offset'] / 1e7, 'e': (ch['offset'] + ch['duration']) / 1e7})
    return words


def dur(path):
    r = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', str(path)],
                       capture_output=True, text=True, check=True)
    return float(r.stdout.strip())


async def main():
    spec = json.loads((HERE / 'script.json').read_text(encoding='utf-8'))
    OUT.mkdir(exist_ok=True)
    t = LEAD
    lines, parts = [], []
    for i, ln in enumerate(spec['lines']):
        mp3 = OUT / f'line_{i:02d}.mp3'
        words = await tts(ln['text'], spec['voice'], spec['rate'], mp3)
        d = dur(mp3)
        lines.append({'beat': ln['beat'], 'text': ln['text'], 'start': round(t, 3), 'end': round(t + d, 3),
                      'words': [{'w': w['w'], 's': round(t + w['s'], 3), 'e': round(t + w['e'], 3)} for w in words]})
        parts.append((mp3, t))
        print(f'{i:02d} {ln["beat"]:7s} {t:6.2f}-{t + d:6.2f}  {ln["text"]}')
        t += d + GAP
    total = t - GAP + TAIL
    # mix: each line delayed to its start
    cmd = ['ffmpeg', '-v', 'error', '-y', '-f', 'lavfi', '-t', f'{total:.3f}', '-i', 'anullsrc=r=48000:cl=stereo']
    for mp3, _ in parts:
        cmd += ['-i', str(mp3)]
    fl = ''.join(f'[{k + 1}:a]adelay={int(st * 1000)}|{int(st * 1000)},aresample=48000[a{k}];' for k, (_, st) in enumerate(parts))
    fl += '[0:a]' + ''.join(f'[a{k}]' for k in range(len(parts))) + f'amix=inputs={len(parts) + 1}:normalize=0[out]'
    cmd += ['-filter_complex', fl, '-map', '[out]', '-t', f'{total:.3f}', str(OUT / 'voiceover.wav')]
    subprocess.run(cmd, check=True)
    (OUT / 'timeline.json').write_text(json.dumps({'total': round(total, 3), 'lines': lines}, ensure_ascii=False, indent=1),
                                       encoding='utf-8')
    print(f'total {total:.2f}s -> {OUT / "voiceover.wav"}')


asyncio.run(main())
