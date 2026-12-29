"""Collect bounded, synthetic-only Win32 calibration frames without input.

The generated ListView owns all records. The original control file stays
frozen. We rotate font family, size, seed and spelling independently of the
original split. No scene or context from the desktop is ever requested.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

from bench.window_list import ROOT, ListFixture
from bench.window_names import FACES, LOCK, lock

MAX_BYTES = 18 * 2**20
LIMIT = 16


def replace_one(source, pattern, replacement):
    if source.count(pattern) != 1:
        raise ValueError("Unrecognized frozen fixture geometry")
    return source.replace(pattern, replacement)


def source(*, fresh=False):
    if lock() != json.loads(LOCK.read_bytes()):
        raise ValueError("Frozen spelling control changed")
    s = (ROOT / "bench/window_names.c").read_text(encoding="utf8")
    if fresh:
        # These names are used only in the compiled evaluator, never in OCR.
        names = (
            ("Объём", "Объем"),
            ("Request", "Reqest"),
            ("Налог", "Налогг"),
            ("Service", "Serivce"),
            ("Договор", "Договр"),
            ("Voucher", "Voucheu"),
            ("Справка", "Справко"),
            ("Summary", "Sumrnary"),
            ("Платёж", "Платеж"),
            ("Export", "Exprot"),
            ("Взнос", "Взносс"),
            ("Shipment", "Shipnent"),
        )
        offset = s.index('{{L"Реестр"')
        end = s.index("};", offset)
        words = "{" + ", ".join('{L"' + a + '", L"' + b + '"}' for a, b in names) + "}"
        s = s[:offset] + words + s[end:]
        s = replace_one(s, "0x38d419e1u", "0x35548f29u")
        s = replace_one(
            s,
            "scale = index % 4 < 2 ? 100 : 125;",
            "scale = (index + index / 12) % 2 ? 125 : 100;",
        )
        s = replace_one(
            s,
            "int w = 535 + pick(49), h = 474 + pick(40)",
            "int w = 550 + pick(51), h = 502 + pick(39)",
        )
        return s
    s = replace_one(s, "0x2bac4185u", "0x8ded0503u")
    s = replace_one(
        s,
        "int face = split ? index / 2 % 6 : index / 2 % 4;",
        "int face = (index / 2 + index / 12) % 6;",
    )
    return s


def build(directory, *, fresh=False):
    cc = shutil.which("x86_64-w64-mingw32-gcc")
    if not cc and os.name == "nt":
        cc = shutil.which("gcc")
    if not cc:
        raise RuntimeError("MinGW x64 compiler required")
    exe = directory / "lists.exe"
    path = directory / "fixture.c"
    path.write_text(source(fresh=fresh), encoding="utf8", newline="\n")
    subprocess.run(
        [
            cc,
            "-std=c11",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-DUNICODE",
            "-finput-charset=UTF-8",
            "-I",
            str(ROOT / "bench"),
            str(path),
            "-lcomctl32",
            "-lgdi32",
            "-o",
            str(exe),
        ],
        check=True,
        timeout=90,
    )
    return exe


def save(out, viewer):
    records = []
    used = 0
    for i in range(24):
        kind = 3 if (i + i // 12) % 2 else 0
        n = 80 + i * 5 % 9
        label, start = viewer.begin("dev", i, n, kind)
        face = FACES[(i // 2 + i // 12) % 6]
        record = {"series": i, "rows": n, "face": face, "label": label, "frames": []}
        frame = viewer.move("top")
        if not np.array_equal(start, frame):
            raise RuntimeError("Unstable first page")
        for step in range(LIMIT):
            # PrintWindow(PW_CLIENTONLY) of this process's private child,
            # converted to the exact luma representation used in the reader.
            mono = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            ok, png = cv2.imencode(".png", mono, [cv2.IMWRITE_PNG_COMPRESSION, 7])
            if not ok or used + len(png) > MAX_BYTES:
                raise RuntimeError("Private calibration exceeded the artifact limit")
            name = f"page-{i:02}-{step:02}.png"
            data = png.tobytes()
            with (out / name).open("xb") as target:
                target.write(data)
            used += len(data)
            record["frames"].append([name, sha256(data).hexdigest()])
            following = viewer.move("down")
            if np.array_equal(frame, following):
                if not np.array_equal(frame, viewer.move("bottom")):
                    raise RuntimeError("Wheel stopped before the end")
                break
            frame = following
        else:
            raise RuntimeError("Unexpected page budget")
        if viewer.resolve(None) != "skip":
            raise RuntimeError("The renderer attempted input")
        records.append(record)
    viewer.write("F")
    tag, *nums = viewer.line().split()
    if tag != "FONTS" or len(nums) != 12 or any(int(n) != 4 for n in nums[::2]):
        raise RuntimeError("Wrong requested font counts")
    manifest = {
        "source_sha256": sha256(source().encode()).hexdigest(),
        "mode": "Win32" if os.name == "nt" else "Wine",
        "font_exact": dict(zip(FACES, map(int, nums[1::2]), strict=True)),
        "bytes": used,
        "lists": records,
    }
    encoded = (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode()
    if used + len(encoded) > MAX_BYTES:
        raise RuntimeError("Artifact size")
    with (out / "manifest.json").open("xb") as file:
        file.write(encoded)
    print(
        "Captured",
        sum(len(x["frames"]) for x in records),
        "own ListView pages,",
        used + len(encoded),
        "bytes",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    with tempfile.TemporaryDirectory() as tmp:
        viewer = ListFixture(build(Path(tmp)))
        try:
            save(args.out, viewer)
        finally:
            viewer.close()


if __name__ == "__main__":
    main()
