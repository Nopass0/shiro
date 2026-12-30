"""Create a private codec probe from an existing *training* recording. No output footage is published."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2

from bench.motion_anchor_video import frames
from scripts.vpt_stream import video

LIMIT = 180


def make(directory: Path):
    source = Path("reports/motion-periphery-readout.json")
    row = json.loads(source.read_bytes())["train"][0]
    if row["fold"] != "train" or row["bytes"] > 35000000:
        raise ValueError("Unexpected source")
    dest = directory / "training-mjpeg.avi"
    if dest.exists():
        raise FileExistsError(dest)
    cv2.setNumThreads(1)
    with TemporaryDirectory(dir=directory) as tmp:
        movie = Path(tmp) / "source.mp4"
        checksum = video(row, movie)
        writer = cv2.VideoWriter(
            str(dest),
            cv2.CAP_OPENCV_MJPEG,
            cv2.VideoWriter_fourcc(*"MJPG"),
            20,
            (640, 360),
        )
        if not writer.isOpened():
            raise OSError("Motion JPEG encoder unavailable")
        stream = frames(row, movie)
        try:
            for frame in itertools.islice(stream, LIMIT):
                writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        finally:
            stream.close()
            writer.release()
    return {
        "source": row["episode"],
        "fold": row["fold"],
        "source_sha256": checksum,
        "decoded_limit": LIMIT,
        "mjpeg_sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
        "bytes": dest.stat().st_size,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    print(json.dumps(make(p.parse_args().directory)))
