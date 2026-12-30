"""Build the offline Shiro Chase Win32 exercise from the tested weights."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts import course_windows as common

BINARY = "ShiroChase.exe"


def glyph(size: int) -> bytes:
    """Turquoise ring with three motion trails and a coral centre."""
    def symbol(x: float, y: float, background: int) -> int:
        radius = (x - 37) ** 2 + (y - 32) ** 2
        if 13**2 <= radius < 21**2:
            return 0xFF67EAD8
        if radius < 7**2:
            return 0xFFFF8493
        if 6 <= x < 19 and abs(y - 32) <= 2:
            return 0xFFA3F7D2
        if 10 <= x < 22 and 7 <= abs(y - 32) <= 10:
            return 0xFFA3F7D2
        return background

    return common.icon_dib(size, symbol)


def payload(tmp: Path) -> dict[str, bytes]:
    lock = common.ROOT / "reports/motion-chase-freeze.json"
    assets = json.loads(lock.read_bytes())["assets"]
    for path, expected in assets.items():
        if common.sha((common.ROOT / path).read_bytes()) != expected:
            raise ValueError(f"Asset does not match the locked exercise: {path}")
    obj = common.resource(
        tmp, glyph, name="Shiro Chase", version="1.0.0", binary=BINARY,
        description="Shiro Chase - local RGB pursuit exercise",
    )
    return common.compile_win32(tmp, "integrations/chase", BINARY, obj)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip", type=Path, help="New archive path")
    common.build(parser.parse_args().zip, payload, binary=BINARY)
