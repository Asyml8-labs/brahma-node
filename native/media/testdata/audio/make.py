# SPDX-License-Identifier: AGPL-3.0-only
"""Makes this folder's files: a synthetic voice (a gliding buzz through two moving resonances) in
each format. Needs numpy and the ffmpeg program. The .python.f32 files are what PyAV and NumPy read
from two of them (16 kHz mono, float32): brahma/media_parse.py wrote them before this crate replaced it."""
import subprocess
import wave
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent


def voice(seconds: float, rate: int) -> np.ndarray:
    t = np.arange(int(seconds * rate)) / rate
    f0 = 120 + 30 * np.sin(2 * np.pi * 0.7 * t)
    phase = 2 * np.pi * np.cumsum(f0) / rate
    x = np.zeros_like(t)
    for k in range(1, 30):
        x += np.sin(k * phase) * np.exp(-((k * f0 - 700 - 300 * np.sin(2 * np.pi * 1.3 * t)) / 250) ** 2)
        x += np.sin(k * phase) * np.exp(-((k * f0 - 2000 - 500 * np.sin(2 * np.pi * 0.9 * t)) / 300) ** 2) / 2
    return x * (0.55 + 0.45 * np.sin(2 * np.pi * 2.5 * t)) * 0.12


def write_wav(path: Path, x: np.ndarray, rate: int, width: int) -> None:
    whole = (x * (1 << 8 * width - 1)).astype("<i4")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(x.shape[1])
        w.setsampwidth(width)
        w.setframerate(rate)
        w.writeframes(whole[..., None].view("u1")[..., :width].tobytes())


def convert(src: str, dst: str, *args: str) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args[:args.index("--")], "-i", HERE / src,
                    *args[args.index("--") + 1:], "-fflags", "+bitexact", HERE / dst], check=True)


a = voice(0.2, 44100)
write_wav(HERE / "stereo24.wav", np.stack([a, np.roll(a, 40) * 0.6], 1), 44100, 3)
write_wav(HERE / "voice.wav", voice(1.5, 22050)[:, None], 22050, 2)
picture = ("-f", "lavfi", "-i", "testsrc=s=32x32:r=2:d=1.5", "--")
convert("voice.wav", "voice.flac", "--")
convert("voice.wav", "voice.mp3", "--", "-c:a", "libmp3lame")
convert("voice.wav", "voice.m4a", "--", "-c:a", "aac")
convert("voice.wav", "voice.ogg", "--", "-c:a", "libvorbis")
convert("voice.wav", "voice.opus", "--", "-c:a", "libopus")
convert("voice.wav", "video.mp4", *picture, "-c:v", "mpeg4", "-c:a", "aac")
convert("voice.wav", "video.webm", *picture, "-c:v", "libvpx", "-c:a", "libvorbis")
convert("voice.wav", "silent.mp4", *picture, "-map", "0:v", "-c:v", "mpeg4")
(HERE / "voice.wav").unlink()
