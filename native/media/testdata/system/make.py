# SPDX-License-Identifier: AGPL-3.0-only
"""Writes this folder's files: pictures and videos only an operating system's own decoder reads.
Needs pillow-heif, numpy and the ffmpeg program with libx264 and libx265."""
import pathlib
import subprocess

import pillow_heif
from PIL import Image

HERE = pathlib.Path(__file__).parent
RED, GREEN, BLUE, WHITE = (220, 30, 30), (30, 160, 30), (30, 30, 220), (240, 240, 240)

pillow_heif.register_heif_opener()
im = Image.new("RGB", (128, 96))                    # red, green over blue, white
for x, y, c in ((0, 0, RED), (64, 0, GREEN), (0, 48, BLUE), (64, 48, WHITE)):
    im.paste(c, (x, y, x + 64, y + 48))
im.save(HERE / "corners.heic", quality=90)
exif = Image.Exif()
exif[0x0112] = 6                                    # as a phone held upright writes it
im.save(HERE / "turned.heic", quality=90, exif=exif.tobytes())

# Eight seconds, two of each colour, a whole picture every second. The left edge is black.
parts, args = "", []
for i, c in enumerate((RED, GREEN, BLUE, WHITE)):
    args += ["-f", "lavfi", "-i", "color=c=0x%02x%02x%02x:s=128x96:r=5:d=2,drawbox=w=16:c=black:t=fill" % c]
    parts += f"[{i}]"
for name, codec in (("h264.mp4", ["libx264"]), ("hevc.mov", ["libx265", "-tag:v", "hvc1", "-x265-params", "log-level=error"])):
    plain = HERE / ("plain-" + name)
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args, "-filter_complex", parts + "concat=n=4", "-pix_fmt", "yuv420p",
                    "-c:v", *codec, "-g", "5", "-fflags", "+bitexact", plain], check=True)
    # a phone held upright: the picture is stored on its side, and the file says to turn it
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-display_rotation", "-90", "-i", plain, "-c", "copy",
                    "-tag:v", "hvc1" if "x265" in codec[0] else "avc1", "-fflags", "+bitexact", HERE / name], check=True)
    plain.unlink()
