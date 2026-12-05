# Video Creation

Short 3D animated story videos (vertical 1080x1920, Hindi), made entirely in code.

**First video: प्यासा कौआ (The Thirsty Crow)**, 52 s, low-poly PS1-style look, Hindi voiceover with word-timed captions, synthesized tanpura/bansuri music and sound effects.

## How it is made
| Step | File | What it does |
|---|---|---|
| Script | `project/script.json` | The story, line by line |
| Voice | `project/voice.py` | Edge TTS Hindi voice + word timings → `project/voice/` |
| Scene | `project/crow.html` | three.js low-poly scene: shots, characters, captions |
| Render | `project/build.py` | Renders the scene with HyperFrames → silent mp4 |
| Sound | `project/audio.py` | Music + SFX synthesized in code, mixed under the voice (-14 LUFS) |

## Render in the cloud
Every push to `project/` runs **Actions → Render video**. When it finishes, download the `video` artifact from the run page. You can also start it by hand with **Run workflow**.

## Render locally
Needs Node 18+, Python 3.9+, ffmpeg, and [claude-animation-skills](https://github.com/artemnovitckii/claude-animation-skills) cloned next to `project/`:
```
pip install -r project/requirements.txt
python project/build.py      # video
python project/audio.py      # music + sfx + final mix
```

Credits: the low-poly look and render kit come from [claude-animation-skills](https://github.com/artemnovitckii/claude-animation-skills) by Artem Novitckii (MIT).
