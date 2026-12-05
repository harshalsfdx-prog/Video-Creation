"""script.json -> voice/line_XX.wav (one per line, with that character's voice + effects),
voice/voiceover.wav (all lines placed on the timeline) and voice/timeline.json.

    python voice.py
"""
import asyncio
import json
import subprocess
from pathlib import Path

import edge_tts

HERE = Path(__file__).resolve().parent
OUT = HERE / 'voice'
LEAD = 1.0      # title card before the first line
GAP = 0.4      # silence between lines
TAIL = 2.0      # end card after the last line


async def tts(text, v, mp3, tries=5):
    for k in range(tries):
        try:
            com = edge_tts.Communicate(text, v['voice'], rate=v['rate'], pitch=v['pitch'], boundary='WordBoundary')
            words = []
            with open(mp3, 'wb') as f:
                async for ch in com.stream():
                    if ch['type'] == 'audio':
                        f.write(ch['data'])
                    elif ch['type'] == 'WordBoundary':
                        words.append({'w': ch['text'], 's': ch['offset'] / 1e7, 'e': (ch['offset'] + ch['duration']) / 1e7})
            return words
        except edge_tts.exceptions.EdgeTTSException as e:
            print(f'  retry {k + 1}: {type(e).__name__}')
            await asyncio.sleep(2 + 2 * k)
    raise SystemExit('edge-tts kept failing; try again later')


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
        v = spec['voices'][ln['who']]
        mp3, wav = OUT / f'line_{i:02d}.mp3', OUT / f'line_{i:02d}.wav'
        words = await tts(ln['text'], v, mp3)
        speech = dur(mp3)
        # character effects; the echo tail may ring past the speech, the next line still starts after the speech
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', str(mp3), '-af', f"{v['fx']},apad=pad_dur=0.6",
                        '-ar', '48000', '-ac', '1', str(wav)], check=True)
        lines.append({'who': ln['who'], 'shot': ln['shot'], 'text': ln['text'],
                      'start': round(t, 3), 'end': round(t + speech, 3),
                      'words': [{'w': w['w'], 's': round(t + w['s'], 3), 'e': round(t + w['e'], 3)} for w in words]})
        parts.append((wav, t))
        print(f"{i:02d} {v['name']:10s} {t:6.2f}-{t + speech:6.2f}  {ln['text']}")
        t += speech + GAP
    total = t - GAP + TAIL
    cmd = ['ffmpeg', '-v', 'error', '-y', '-f', 'lavfi', '-t', f'{total:.3f}', '-i', 'anullsrc=r=48000:cl=mono']
    for wav, _ in parts:
        cmd += ['-i', str(wav)]
    fl = ''.join(f'[{k + 1}:a]adelay={int(st * 1000)}[a{k}];' for k, (_, st) in enumerate(parts))
    fl += '[0:a]' + ''.join(f'[a{k}]' for k in range(len(parts))) + f'amix=inputs={len(parts) + 1}:normalize=0[out]'
    cmd += ['-filter_complex', fl, '-map', '[out]', '-t', f'{total:.3f}', str(OUT / 'voiceover.wav')]
    subprocess.run(cmd, check=True)
    (OUT / 'timeline.json').write_text(json.dumps({'title': spec['title'], 'total': round(total, 3), 'lines': lines},
                                                  ensure_ascii=False, indent=1), encoding='utf-8')
    print(f'total {total:.2f}s -> {OUT / "voiceover.wav"}')


asyncio.run(main())
