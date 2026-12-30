"""Bundle the pinned read-only mod separately from the standalone Java lab."""

from __future__ import annotations

import argparse
import json
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from bench import motion_anchor_studio as studio
from integrations.motion.check.ShiroMotionCheck import metadata
from scripts import motion_anchor as mod
from scripts import motion_packed_zip as previous
from scripts.motion_fresh import sha, write_zip

FOLDER = "Shiro-Bookmark-1"
FREEZE = mod.REPO / "reports/motion-anchor-freeze.json"
LOCK = json.loads(FREEZE.read_bytes())
KNOWN = LOCK["fabric_sha256"]
LAB = LOCK["lab_sha256"]
GUIDE = mod.SRC / "START.txt"
LABEL = "Метка 1 · подсказка"


def checker():
    src = previous.checker()
    for old, new in (
        (f'TIMING = "{previous.KNOWN}"', f'TIMING = "{KNOWN}"'),
        (
            '    TIMING: "Packed v3.1 · тест",',
            f'    TIMING: "{LABEL}",\n    "{previous.KNOWN}": "Packed v3.1 · тест",',
        ),
        (
            "Здесь другая версия. Для v3.1 используй один JAR из папки Shiro-Motion-v3.1.",
            "Другая версия. Для метки используй только один JAR из папки Fabric этого архива.",
        ),
        (
            "Это прежняя версия Timing. Замени её новым JAR для обучения на показе.",
            "Это прежняя версия Timing. Для метки используй один JAR из папки Fabric.",
        ),
    ):
        if src.count(old) != 1:
            raise ValueError("Review the previous checker first")
        src = src.replace(old, new)
    compile(src, "ShiroMotionCheck.py", "exec")
    return src


def verify(game, lab):
    if sha(game) != KNOWN or sha(lab) != LAB:
        raise ValueError("Expected measured JARs")
    if metadata(game)["entrypoints"] != {"client": [mod.MAIN]}:
        raise ValueError("Wrong mod")
    with ZipFile(BytesIO(game)) as x, ZipFile(BytesIO(lab)) as y:
        if x.testzip() or y.testzip():
            raise ValueError("Bad jars")
        if "fabric.mod.json" in y.namelist() or b"Main-Class:" not in y.read(
            "META-INF/MANIFEST.MF"
        ):
            raise ValueError("Lab manifest")
        if (
            x.read("shiro/anchor.bin") != y.read("shiro/anchor.bin")
            or y.read("shiro/anchor.bin") != mod.BLOB.read_bytes()
        ):
            raise ValueError("Model mismatch")
        entry = "dev/shiro/motion/Anchor.class"
        if x.read(entry) != y.read(entry):
            raise ValueError("Inference bytecode mismatch")
        if any(
            part in path
            for part in ("Controller", "TickKeys", "Trial", "Lab")
            for path in x.namelist()
        ):
            raise ValueError("Unexpected actuator or UI")


def package(game, lab):
    verify(game, lab)
    guide = GUIDE.read_text("utf8")
    if mod.JAR not in guide or studio.JAR not in guide:
        raise ValueError("Incorrect guide")
    raw = {
        "START.txt": guide.replace("\n", "\r\n").encode("utf-8-sig"),
        "Fabric/" + mod.JAR: game,
        "Lab/" + studio.JAR: lab,
        "Fabric/ShiroMotionCheck.py": checker().replace("\n", "\r\n").encode("utf8"),
        "Fabric/ShiroMotionCheck.cmd": (mod.SRC.parent / "check/ShiroMotionCheck.cmd")
        .read_text("ascii")
        .replace("\n", "\r\n")
        .encode("ascii"),
    }
    raw["SHA256SUMS"] = "".join(
        f"{sha(value)}  {key}\r\n" for key, value in sorted(raw.items())
    ).encode("ascii")
    return write_zip(raw, prefix=FOLDER + "/")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("game", type=Path)
    ap.add_argument("lab", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    p = args.output
    side = p.with_suffix(".zip.sha256")
    if p.suffix != ".zip" or p.exists() or side.exists():
        ap.error("Choose a new ZIP")
    data = package(args.game.read_bytes(), args.lab.read_bytes())
    p.write_bytes(data)
    line = f"{sha(data)}  {p.name}\n"
    side.write_text(line, encoding="utf8", newline="\n")
    print(line, end="")


if __name__ == "__main__":
    main()
