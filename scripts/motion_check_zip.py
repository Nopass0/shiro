"""Distribute only our tested mod, read-only checker and instructions."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile, ZipInfo

from integrations.motion.check.ShiroMotionCheck import TIMING, metadata

ROOT = Path(__file__).resolve().parents[1] / "integrations/motion"
NAME = "shiro-motion-1.21.1-timing.jar"
FILES = ("ShiroMotionCheck.cmd", "ShiroMotionCheck.py", "START.txt")


def package(output, directory=ROOT):
    jar = (directory / "build" / NAME).read_bytes()
    if (
        hashlib.sha256(jar).hexdigest() != TIMING
        or metadata(jar)["id"] != "shiro_motion"
    ):
        raise ValueError("Use the tested Timing build")
    content = {NAME: jar}
    for rel in FILES:
        data = (directory / "check" / rel).read_text("utf-8").replace("\n", "\r\n")
        content[rel] = data.encode("utf-8-sig" if rel.endswith(".txt") else "utf-8")
    content["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(b).hexdigest()}  {name}\r\n" for name, b in content.items()
    ).encode("ascii")
    with ZipFile(output, "x", compression=ZIP_STORED) as z:
        for file, blob in content.items():
            info = ZipInfo(f"Shiro-Motion/{file}")
            info.create_system = 0
            info.external_attr = 32
            z.writestr(info, blob)
    with ZipFile(output) as z:
        if len(z.namelist()) != len(content) or z.testzip() is not None:
            raise ValueError("Archive failed validation")
        for file, blob in content.items():
            if z.read(f"Shiro-Motion/{file}") != blob:
                raise ValueError("Archive failed round trip")
    return hashlib.sha256(output.read_bytes()).hexdigest()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    target = p.parse_args().output
    print(package(target), target)
