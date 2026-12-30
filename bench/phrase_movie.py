"""Reproduce a sequence of recorded Windows UI states and optional local TTS."""

import argparse
import json
from pathlib import Path
import subprocess
import wave
from PIL import Image, ImageDraw
import numpy as np


def footage(folder, dest, voice, audio_dir):
    traces = json.loads((folder / "trace.json").read_text(encoding="utf8"))
    assert len(traces) == 9 and all(t["copy_matches"] for t in traces)
    fps = 12
    rate = 24000
    frames = []
    sound = []

    def hold(path, n, point=None, audio=None):
        frames.append((path, n, point))
        blank = np.zeros(n * rate // fps, dtype="<i2")
        if audio is not None:
            assert len(audio) <= len(blank)
            blank[: len(audio)] = np.rint(0.66 * audio.astype(np.float32)).astype("<i2")
        sound.append(blank)

    hold(folder / "start.png", 9)
    for i, entry in enumerate(traces):
        q = folder / f"{i:02}-input.png"
        answer = folder / f"{i:02}-answer.png"
        hold(q, 18 if len(entry["request"]) < 43 else 27)
        hold(q, 4, entry["send"])
        if voice is None:
            hold(answer, 18 if i < 4 else 28)
        else:
            voice.startup = 0.0
            data = np.concatenate(
                list(
                    voice.stream(
                        entry["text"], style="neutral", expression={}, seed=None
                    )
                )
            )
            with wave.open(str(audio_dir / f"{i:02}.wav"), "wb") as f:
                f.setparams((1, 2, rate, 0, "NONE", ""))
                f.writeframes(data.astype("<i2").tobytes())
            hold(answer, max(18, (len(data) + 1999) // 2000 + 2), audio=data)
        hold(answer, 5, entry["copy"])
    with wave.open(str(audio_dir / "read.wav"), "wb") as out:
        out.setparams((1, 2, rate, 0, "NONE", ""))
        out.writeframes(np.concatenate(sound).astype("<i2").tobytes())
    first = Image.open(folder / "start.png")
    W, H = first.size
    c = [
        "ffmpeg",
        "-nostdin",
        "-n",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{W}x{H}",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
    ]
    if voice is not None:
        c += ["-i", str(audio_dir / "read.wav"), "-c:a", "aac", "-b:a", "96k"]
    c += [
        "-threads",
        "1",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-g",
        "24",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(dest),
    ]
    with subprocess.Popen(c, stdin=subprocess.PIPE) as child:
        for path, n, point in frames:
            frame = Image.open(path).convert("RGB")
            if point:
                # Highlight the real click without hiding the UI text.
                x, y = point
                d = ImageDraw.Draw(frame)
                for rad, col in ((24, "#0f1221"), (22, "#ffd16e")):
                    d.ellipse(
                        [x - rad, y - rad, x + rad, y + rad], outline=col, width=2
                    )
            rgb = frame.tobytes()
            for i in range(n):
                child.stdin.write(rgb)
        child.stdin.close()
        if child.wait() != 0:
            raise OSError("video encoding")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("audio", type=Path)
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--silent", action="store_true")
    args = p.parse_args()
    voice = None
    if not args.silent:
        from shira.mel_sampler import DesktopVoice

        voice = DesktopVoice(args.base, threads=1, turn_pauses=True)
    args.audio.mkdir(exist_ok=True, parents=True)
    if voice:
        from bench.phrase_assets import verify

        verify(args.base, args.audio, create=True, with_asr=False)
    footage(args.folder, args.dest, voice, args.audio)


if __name__ == "__main__":
    main()
