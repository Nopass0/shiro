"""Present the original egui frames and two audio buses on one clock.

The upper 1184x838 is the Rust rasterizer output. The oscilloscope below it
comes from the raw WAV capture. No rescheduling, retyping, or replacing ASR.
"""

import argparse
import bisect
import json
import math
import subprocess
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

MINT = "#63dfcc"
BLUE = "#a3bafd"
W, H = 1184, 838


def channels(p):
    with wave.open(str(p), "rb") as src:
        assert src.getframerate() == 48000
        assert src.getsampwidth() == 2 and src.getnchannels() == 2
        return np.frombuffer(src.readframes(src.getnframes()), "<i2").reshape(-1, 2)


def font(size, weight="Regular"):
    return ImageFont.truetype("NotoSans-" + weight + ".ttf", size)


def movie(folder, path, fps=25):
    wav = folder / "session.wav"
    x = channels(wav)
    data = json.loads((folder / "result.json").read_text(encoding="utf8"))
    n = data["length_ms"]
    assert n * 48 == len(x)
    captured = {int(p.stem[1:]): p for p in folder.glob("f??????.png")}
    stamps = sorted(captured)
    assert stamps[0] == 0 and stamps[-1] <= n + 40
    assert set(stamps) <= {v["ms"] for v in data["frames"]} | {0}
    command = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{W}x{H + 104}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-i",
        str(wav),
        "-af",
        "pan=stereo|c0=0.88*c0+0.57*c1|c1=0.68*c0+0.82*c1",
        "-c:v",
        "libx264",
        "-threads",
        "2",
        "-crf",
        "18",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "160k",
        "-movflags",
        "+faststart",
        "-t",
        str(n / 1000),
        str(path),
    ]
    small, normal, bold = font(16), font(18), font(18, "Bold")
    panel = Image.new("RGB", (W, 104), "#141d30")
    p = ImageDraw.Draw(panel)
    p.line((0, 0, W, 0), "#334665")
    p.text((24, 18), "Вход", BLUE, font=bold)
    p.text((24, 58), "Ши́ро", MINT, font=bold)
    p.text((960, 60), "Звук из буфера Rust", "#a3b4d0", font=small)
    start = 120
    width = 806
    step = math.ceil(len(x) / width)
    pad = np.pad(x.astype(np.float32), ((0, width * step - len(x)), (0, 0)))
    vol = np.sqrt(np.mean(pad.reshape(width, step, 2) ** 2, axis=1))
    heights = np.clip(0.23 * np.sqrt(vol), 0.7, 18).astype(int)
    for j, y in enumerate([70, 30]):
        p.line((start, y, start + width, y), "#354766")
        for i, h in enumerate(heights[:, j]):
            if h:
                p.line((start + i, y - h, start + i, y + h), "#405270")
    last = -1
    canvas = Image.new("RGB", (W, H + 104))
    pixels = ImageDraw.Draw(canvas)
    done = 0
    with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        for t in range(0, n, 1000 // fps):
            stamp = stamps[max(0, bisect.bisect_right(stamps, t) - 1)]
            if last != stamp:
                with Image.open(captured[stamp]) as img:
                    assert img.size == (W, H)
                    canvas.paste(img, (0, 0))
                last = stamp
            here = int(t * width / n)
            for j, y in enumerate([70, 30]):
                for i in range(done, here):
                    h = int(heights[i, j])
                    if h:
                        p.line((start + i, y - h, start + i, y + h), [MINT, BLUE][j])
            done = here
            canvas.paste(panel, (0, H))
            pixels.text(
                (960, H + 18),
                f"{t / 1000:05.2f}  /  {n / 1000:.2f} с",
                "#edf3ff",
                font=normal,
            )
            pixels.line((start + here, H + 8, start + here, H + 94), "#fcdf9f", 2)
            proc.stdin.write(canvas.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("failed encoding live race")
    print(path, n, len(stamps), data["messages"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("path", type=Path)
    movie(**vars(parser.parse_args()))
