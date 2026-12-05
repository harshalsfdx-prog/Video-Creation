"""Builds the crow story with the repo's low-poly look.

    python build.py --snap 3,9,14,18,21,24,29,33,37,41,44,50   # quick stills
    python build.py                                           # full render + voice -> out/pyaasa_kauwa.mp4
"""
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
KIT = HERE.parent / 'claude-animation-skills' / 'kit'
sys.path.insert(0, str(KIT))
import anim  # noqa: E402

tl = json.loads((HERE / 'voice' / 'timeline.json').read_text(encoding='utf-8'))
spec = {'timeline': tl}
dur = tl['total']
work = Path(os.environ.get('LOCALAPPDATA', HERE)) / 'animation-work' / 'crow'   # outside OneDrive: sync locks files
out_dir = HERE / 'out'
out_dir.mkdir(exist_ok=True)
anim.check_setup(True)
anim.prepare(HERE / 'crow.html', spec, dur, work, three=True)

args = sys.argv[1:]
if '--snap' in args:
    times = [float(x) for x in args[args.index('--snap') + 1].split(',')]
    anim.snapshots(work, times, out_dir / 'snaps')
    sys.exit(0)

silent = out_dir / 'pyaasa_kauwa_silent.mp4'
anim.render(work, silent)
final = out_dir / 'pyaasa_kauwa.mp4'
subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', str(silent), '-i', str(HERE / 'voice' / 'voiceover.wav'),
                '-map', '0:v', '-map', '1:a', '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k', '-shortest', str(final)], check=True)
anim.sheet(final, out_dir / 'pyaasa_kauwa.sheet.jpg', 8)
print('done:', final)
