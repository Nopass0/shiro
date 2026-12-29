"""Build the inert Win32 duplicate fixture or time the local OCR pipe.

No desktop input, screenshot, microphone or persistent state is used here.
The bundled pixels are screenshots of our own bench/windows/watch.c window
and two fictitious numeric captions. The optional EXE is run manually.
"""

import argparse
import base64
import json
import subprocess
import tempfile
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np

from bench.window_wire import ephemeral

FRAMES = Path("data/window-row")
NAMES = ("unique-number", "duplicate-number")


def lab(exe, prefix):
    if exe.exists() or exe.is_symlink():
        raise FileExistsError(exe)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        for n in NAMES:
            image = cv2.imread(str(FRAMES / (n + ".png")))
            assert image.shape == (330, 520, 3)
            assert cv2.imwrite(str(root / (n + ".bmp")), image)
        (root / "digit.rc").write_text(
            '101 BITMAP "unique-number.bmp"\n102 BITMAP "duplicate-number.bmp"\n',
            encoding="ascii",
        )
        subprocess.run(
            [prefix + "windres", "-i", "digit.rc", "-o", "digit.o"],
            cwd=root,
            check=True,
        )
        subprocess.run(
            [
                prefix + "gcc",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-municode",
                "-o",
                str(exe.absolute()),
                str(Path("bench/window_digit.c").absolute()),
                "digit.o",
                "-lgdi32",
                "-luser32",
            ],
            cwd=root,
            check=True,
        )


def measure(portable, wine):
    def read(name):
        return cv2.cvtColor(
            cv2.imread(str(FRAMES / (name + ".png"))), cv2.COLOR_BGR2RGB
        )

    runs = []
    with ephemeral(portable, wine) as (worker, receive):

        def request(frame, target, stream):
            seq = (1 << 63) + len(runs) + 1
            msg = {
                "cmd": "camera",
                "op": "watch",
                "stream": stream,
                "width": frame.shape[1],
                "height": frame.shape[0],
                "target": target,
                "repeat": True,
                "rgb": base64.b64encode(frame).decode("ascii"),
                "seq": seq,
            }
            data = (json.dumps(msg, ensure_ascii=False) + "\n").encode("utf8")
            start = perf_counter_ns()
            worker.stdin.write(data)
            worker.stdin.flush()
            result = receive("camera")
            elapsed = (perf_counter_ns() - start) / 1e6
            assert result["seq"] == seq and not result.get("error")
            assert "action" not in result
            runs.append((elapsed, result["ms"]))
            return result

        a, b = frames = [read("blink-0"), read("blink-1")]
        assert np.count_nonzero(np.max(cv2.absdiff(a, b), 2)) == 9
        for j in range(41):
            found = request(frames[j % 2], "Каталог", 8)
            assert found["safe"] and found["unique"]
            l, t, r, z = found["bbox"]
            assert l * 440 < 119 < r * 440 and t * 496 < 165 < z * 496
        digits = list(map(read, NAMES))
        for j in range(15):
            frame = digits[j % 2].copy()
            frame[30:34, 411:418] = (90, 64, 123) if (j // 2) % 2 else (34, 220, 234)
            found = request(frame, "Отчёт 54523", 9)
            assert found["safe"] == (j % 2 == 0) and found["unique"] == found["safe"]
            if found["safe"]:
                l, t, r, z = found["bbox"]
                assert l * 520 < 121 < r * 520 and t * 330 < 61 < z * 330
    return {
        "warmup_ms": round(runs[0][0], 2),
        "alternating_background": 40,
        "timing_ms_p50_p95_by_pipe_reader": np.round(
            np.percentile(runs[1:41], [50, 95], axis=0), 3
        ).tolist(),
        "alternating_numeric_captions": 15,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build", type=Path)
    p.add_argument("--prefix", default="x86_64-w64-mingw32-")
    p.add_argument("--portable", type=Path)
    p.add_argument("--wine", action="store_true")
    args = p.parse_args()
    cv2.setNumThreads(1)
    if args.build:
        lab(args.build, args.prefix)
    elif args.wine and not args.portable:
        p.error("--wine needs --portable")
    else:
        print(json.dumps(measure(args.portable, args.wine), indent=2))
