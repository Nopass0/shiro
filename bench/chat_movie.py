"""Replay a timestamped GUI capture at wall speed, with its original two-channel test recording."""

import argparse
import re
import subprocess
import wave
from bisect import bisect_right
from pathlib import Path


def frames(src, duration_ms, fps):
    files = sorted(
        (int(path.stem[1:]), path)
        for path in src.glob("f*.png")
        if re.fullmatch(r"f[0-9]+", path.stem)
    )
    if not files or files[0][0] != 0 or duration_ms <= 0 or not 1 <= fps <= 60:
        raise ValueError(
            "Expected a positive duration and a capture starting at f000000.png"
        )
    times, paths = zip(*files)
    for step in range((duration_ms * fps + 999) // 1000):
        yield paths[bisect_right(times, step * 1000 // fps) - 1]


def render(src, dest, end_ms=None, fps=25):
    sound = src / "session.wav"
    with wave.open(str(sound)) as wav:
        if wav.getnchannels() != 2:
            raise ValueError(
                "Expected Shiro on the left and recorded test input on the right"
            )
        length = wav.getnframes() * 1000 // wav.getframerate()
    duration = min(length, end_ms) if end_ms is not None else length
    queue = list(frames(src, duration, fps))
    with subprocess.Popen(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-n",
            "-f",
            "image2pipe",
            "-vcodec",
            "png",
            "-framerate",
            str(fps),
            "-i",
            "pipe:0",
            "-i",
            str(sound),
            "-af",
            "pan=mono|c0=0.85*c0+0.63*c1",
            "-c:v",
            "libx264",
            "-threads",
            "2",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-c:a",
            "aac",
            "-b:a",
            "144k",
            "-t",
            f"{duration / 1000:.3f}",
            "-movflags",
            "+faststart",
            str(dest),
        ],
        stdin=subprocess.PIPE,
    ) as proc:
        previous = None
        data = b""
        with proc.stdin as stream:
            for path in queue:
                if path != previous:
                    data = path.read_bytes()
                    previous = path
                stream.write(data)
        if proc.wait():
            raise RuntimeError("Video encoding failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--end-ms", type=int, help="Optional cutoff for trailing silence"
    )
    args = parser.parse_args()
    render(args.source, args.output, args.end_ms)
