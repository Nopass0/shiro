"""Read-only row test on three views of a fictional document in each Wine editor."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from random import Random
from time import perf_counter

import cv2
import numpy as np

from shira.watch import Watch

ROOT = Path("data/window-row")


def document():
    rng = Random(6082031)
    lines = ["Задачи рабочей смены", ""]
    keys = []
    for name, digits in (("Номер", 4), ("Заявка", 6), ("Ticket", 5), ("Invoice", 5)):
        base = rng.randrange(2 * 10 ** (digits - 1), 8 * 10 ** (digits - 1))
        offsets = (1, -1, 10, -10, 0, 100, -100, -7, 7, 12, -12, 2, 3, 9, 35, 21)
        for j, delta in enumerate(offsets):
            key = f"{name} {base + delta}"
            keys.append((len(lines), key))
            state = ("передано", "проверено", "новая запись", "в работе")[j % 4]
            lines.append(key + "    " + state)
        lines.append("")
    return b"\xff\xfe" + ("\r\n".join(lines) + "\r\n").encode("utf-16-le"), keys


def probes(text):
    word, number = text.split()
    letter = "s" if word.isascii() else "ы"
    tail = int(number[-2:])
    tail += 40 if tail < 60 else -40
    yield "present", text
    yield "digit", f"{word} {number[:-2]}{tail:02d}"
    yield "letter", word[:-1] + letter + " " + number


def evaluate():
    cv2.setNumThreads(1)
    watch = Watch(Path("models"), None)
    data, keys = document()
    report = {"document_sha256": hashlib.sha256(data).hexdigest(), "frames": {}}
    actual = {s for _, s in keys}
    for app, origin, step in (("notepad", 30, 16), ("wordpad", 109, 14)):
        counts = {kind: Counter() for kind, _ in probes(keys[0][1])}
        counts["edge"] = Counter()
        ms = []
        # The 64th record is below the viewport or clipped at the bottom
        # after ten wheel ticks. One more tick reveals the complete line.
        # Measure the shift on shared rows, since WordPad clamps the scroll.
        shift = 48 if app == "notepad" else 35
        for page, offset, group in (
            ("", 0, keys[:32]),
            ("-1", 30 * step, keys[32:]),
            ("-2", 30 * step + shift, keys[-1:]),
        ):
            file = ROOT / f"{app}-fresh{page}.png"
            report["frames"][file.name] = hashlib.sha256(file.read_bytes()).hexdigest()
            frame = cv2.imread(str(file))
            h, w = frame.shape[:2]
            assert (h, w) == (670, 934)
            for row, label in group:
                clipped = page == "-1" and row == keys[-1][0]
                for kind, text in [("edge", label)] if clipped else probes(label):
                    present = kind == "present"
                    assert (text in actual) == (present or clipped)
                    watch.reset()
                    start = perf_counter()
                    answer = watch.locate(
                        frame, 1, f"На форме строка «{text}»", hint=True
                    )
                    ms.append((perf_counter() - start) * 1000)
                    assert not answer["safe"] and not answer["unique"]
                    if answer["found"]:
                        assert answer["hint"] and answer["source"] == "list-row"
                        y = origin + row * step - offset
                        l, t, r, b = answer["bbox"]
                        ok = present and l * w <= 54 < r * w and t * h <= y < b * h
                        status = "hit" if ok else "wrong"
                    else:
                        status = "miss" if present else "decline"
                    counts[kind][status] += 1
        report[app] = dict(
            counts, wall_ms_p50_p95=np.round(np.percentile(ms, [50, 95]), 2).tolist()
        )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--create", type=Path, help="Create the sample file instead of scoring"
    )
    args = parser.parse_args()
    if args.create:
        with args.create.open("xb") as f:
            f.write(document()[0])
    else:
        print(json.dumps(evaluate(), indent=2))
