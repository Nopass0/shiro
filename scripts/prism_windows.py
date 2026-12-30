"""Build the two-lane, offline Shiro Prism exercise. No network calls."""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

from scripts import course_windows as common

BINARY = "ShiroPrism.exe"
LICENSE = "Prismarine-Physics-MIT.txt"
PRISM = "9611c5b4db8e6a1f9a9828bb7d9589f9190fe4b0f3bc5002e7fc94afce6f1f72"
COAST = "aa9275affbb38a50e1189164607d9f3ecf025d95d16ecd7d4c6f5a7a4d83a947"
LESSON = "9032e8d5f0310e460332750ca0ad2c8fd445d6771c499224288d64dcaf45f98b"
MIT = "2bd8d8d734c5e4186c01918a2539111fe22474615680d31a9a2f820d9136cea4"


def glyph(size: int) -> bytes:
    """Two painted obstacles in the colours of the two lanes."""

    def symbol(x: float, y: float, background: int) -> int:
        if abs(32 - x) < 3 and 12 <= y <= 52:
            return 0xFF84BFFF
        if 8 < x < 26 and 16 < y < 48 and (y < 24 or x < 15 or x > 20):
            return 0xFFFFBF70
        if 38 < x < 56 and 16 < y < 48 and (y < 24 or x < 44 or x > 49):
            return 0xFF67EAD8
        return background

    return common.icon_dib(size, symbol)


def payload(tmp: Path, *, coast: bool = False, lesson: bool = False) -> dict[str, bytes]:
    coast = coast or lesson
    notice = common.ROOT / "integrations/prism" / LICENSE
    for path, expected in (
        (common.ROOT / "models/motion/course.bin", common.MODEL),
        (common.ROOT / "models/motion/prism.bin", PRISM),
        (notice, MIT),
    ):
        if common.sha(path.read_bytes()) != expected:
            raise ValueError(f"Unexpected Prism input: {path}")
    if (
        coast
        and common.sha((common.ROOT / "models/motion/coast.bin").read_bytes()) != COAST
    ):
        raise ValueError("Unexpected lateral policy")
    if (
        lesson
        and common.sha((common.ROOT / "models/motion/lesson.bin").read_bytes()) != LESSON
    ):
        raise ValueError("Unexpected retry policy")
    obj = common.resource(
        tmp,
        glyph,
        name="Shiro Prism",
        version="1.2.0" if lesson else "1.1.0" if coast else "1.0.0",
        binary=BINARY,
        description="Shiro Prism - local RGB motion comparison",
    )
    files = common.compile_win32(
        tmp, "integrations/prism", BINARY, obj, coast=coast, lesson=lesson
    )
    files["notices/" + LICENSE] = notice.read_bytes()
    del files["CHECKSUMS.txt"]
    files["CHECKSUMS.txt"] = "".join(
        f"{common.sha(data)}  {path}\r\n" for path, data in sorted(files.items())
    ).encode("ascii")
    return files


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip", type=Path, help="Path for a new Windows x64 archive")
    parser.add_argument(
        "--coast", action="store_true", help="Build version 1.1 with lateral filtering"
    )
    parser.add_argument(
        "--lesson", action="store_true", help="Build version 1.2 with optional retries at 5 Hz"
    )
    args = parser.parse_args()
    common.build(
        args.zip, partial(payload, coast=args.coast, lesson=args.lesson), binary=BINARY
    )
