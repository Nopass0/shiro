"""Package the measured Packed JAR, its Windows profile checker and usage guide."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from integrations.motion.check.ShiroMotionCheck import metadata
from scripts import motion_drift_zip as v3
from scripts.motion_fresh import sha, write_zip
from scripts.motion_packed import JAR, REPO

KNOWN = "15d4f58c45cb3de743bc952369fe4c528a144a4b396f840cbd70f7631f1a2e81"
DIRECTORY = "Shiro-Motion-v3.1"
LOCK = {
    "linux": "d4645f2bd42d94a3e5d9fb73ac52d636ffa4aa381c252df9ab0d38a2f6a12974",
    "windows": "4b9667d4d0faf81aa4d36b4e8e3de0aeac5768b111b21e01d7930f9fd2b45665",
    "gl": "a1743999b457e9203f7c3408b5fad47c254916ebe3e87812e983357891cca73f",
}


def verified():
    v3.verified()
    reports = {}
    for key, digest in LOCK.items():
        normalized = (REPO / f"reports/motion-packed-{key}.json").read_text("utf8")
        if sha(normalized.encode()) != digest:
            raise ValueError("Measured results changed")
        reports[key] = json.loads(normalized)
    ref = reports["gl"]
    if ref["jar_sha256"] != {"drift": v3.KNOWN, "packed": KNOWN} or (
        ref["replay"]["bitwise_differences"] != 0
        or ref["replay"]["query_ticks"] != 27200
    ):
        raise ValueError("OpenGL or video parity")
    hashes = {
        reports[host]["results"][mode]["state_sha256"]
        for host in ("windows", "linux")
        for mode in ("default", "scalar")
    }
    if (
        len(hashes) != 1
        or reports["linux"]["source_sha256"] != reports["windows"]["source_sha256"]
    ):
        raise ValueError("Cross-platform probe parity")


def checker():
    raw = v3.checker()
    for before, after in (
        (f'TIMING = "{v3.KNOWN}"', f'TIMING = "{KNOWN}"'),
        (
            '    TIMING: "Drift v3 · тест",',
            f'    TIMING: "Packed v3.1 · тест",\n    "{v3.KNOWN}": "Drift v3 · тест",',
        ),
        (
            "В этом профиле нет Drift. Для v3 используй один JAR из папки Shiro-Motion-v3.",
            "Здесь другая версия. Для v3.1 используй один JAR из папки Shiro-Motion-v3.1.",
        ),
    ):
        if raw.count(before) != 1:
            raise ValueError("Review the v3 checker first")
        raw = raw.replace(before, after)
    compile(raw, "ShiroMotionCheck.py", "exec")
    return raw


def package(path):
    raw = path.read_bytes()
    if sha(raw) != KNOWN or metadata(raw)["entrypoints"] != {"client": [v3.ENTRY]}:
        raise ValueError("Expected the verified Packed JAR")
    verified()
    guide = (v3.ROOT / "packed/START.txt").read_text("utf8")
    if guide.count(KNOWN) != 1 or guide.count(JAR) != 3:
        raise ValueError("Unexpected instructions")
    content = {
        JAR: raw,
        "ShiroMotionCheck.py": checker().replace("\n", "\r\n").encode("utf8"),
        "ShiroMotionCheck.cmd": (v3.ROOT / "check/ShiroMotionCheck.cmd")
        .read_text("ascii")
        .replace("\n", "\r\n")
        .encode("ascii"),
        "START.txt": guide.replace("\n", "\r\n").encode("utf-8-sig"),
    }
    content["SHA256SUMS"] = "".join(
        f"{sha(data)}  {name}\r\n" for name, data in sorted(content.items())
    ).encode("ascii")
    return write_zip(content, DIRECTORY + "/")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("jar", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    side = a.out.with_suffix(".zip.sha256")
    if a.out.suffix != ".zip" or a.out.exists() or side.exists():
        p.error("Choose a new ZIP name")
    blob = package(a.jar)
    line = f"{sha(blob)}  {a.out.name}\n"
    with a.out.open("xb") as f:
        f.write(blob)
    with side.open("x", encoding="utf8", newline="\n") as f:
        f.write(line)
    print(line, end="")
