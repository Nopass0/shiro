"""Single visible local practice session controlled by the Shiro client.

The controller can grant one precomputed step or close its pipe. Neither arbitrary
URLs nor commands, filenames, keys, or text can be injected over this channel.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
from contextlib import redirect_stdout
from types import SimpleNamespace

import cv2
import numpy as np

from .__main__ import exercise
from .pipe import Closed

WIDTH, HEIGHT = 1280, 800
PREVIEW = (544, 340)


class Gate:
    def __init__(self, reader, writer):
        self.reader = reader
        self.writer = writer
        self.next = 0

    def send(self, **values):
        packet = json.dumps(values, separators=(",", ":")).encode("ascii")
        if len(packet) > 900000:
            raise Closed("Слишком большой кадр.")
        self.writer.write(packet + b"\n")
        self.writer.flush()

    def offer(self, n, **values):
        if n != self.next or not 0 <= n <= 100:
            raise Closed("Неверный номер шага.")
        self.send(n=n, **values)
        if self.reader.readline(16) != f"ok {n}\n".encode():
            raise Closed("Ши́ро остановила учебную смену.")
        self.next += 1

    def begin(self, root):
        self.offer(0, event="begin", folder=root.name)

    def propose(self, n, action, png):
        kind = action["action"]
        if kind not in ("click", "scroll", "type", "key"):
            raise Closed("Неподдерживаемое действие.")
        image = cv2.imdecode(np.frombuffer(png, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.shape != (HEIGHT, WIDTH, 3):
            raise Closed("Неверный размер кадра.")
        output = cv2.resize(image, PREVIEW, interpolation=cv2.INTER_AREA)
        ok, data = cv2.imencode(".png", output, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        if not ok:
            raise Closed("Нет кадра для проверки.")
        point = None
        if kind in ("click", "scroll"):
            point = [action["x"], action["y"]]
        self.offer(
            n,
            event="action",
            kind=kind,
            xy=point,
            preview=base64.b64encode(data).decode("ascii"),
        )

    def finish(self, result):
        self.send(
            event="finish",
            ok=result["ok"],
            steps=sum(result["actions"].values()),
            checked=sum(int(passed) for passed in result["checks"].values()),
            total=len(result["checks"]),
            download=result["download_verified"],
            download_sha256=result.get("download_sha256"),
            reviewed=result["reviewed"],
            corrected=result["observed"].get("correction", 0),
            injected=result["injected_typo"],
        )


def run(gate, seed, *, record=False, typo=False, show=True, out=None, rapid=False):
    if not 0 <= seed < 2**31:
        raise ValueError("Неверный номер задания.")
    args = SimpleNamespace(
        seed=seed,
        width=WIDTH,
        height=HEIGHT,
        delay=50 if rapid else 320,
        rapid=rapid,
        browser="edge" if os.name == "nt" else "auto",
        show=show,
        theme="lagoon",
        layout="left",
        record=record,
        typo=typo,
        out=out,
    )
    with redirect_stdout(sys.stderr):
        result = exercise(args, gate=gate)
    gate.finish(result)
    return 0 if result["ok"] else 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--record", action="store_true")
    p.add_argument("--typo", action="store_true")
    p.add_argument("--rapid", action="store_true")
    a = p.parse_args()
    cv2.setNumThreads(1)
    gate = Gate(sys.stdin.buffer, sys.stdout.buffer)
    try:
        return run(gate, a.seed, record=a.record, typo=a.typo, rapid=a.rapid)
    except (Closed, OSError, ValueError, cv2.error):
        # On lost communication the browser context manager closes its private
        # process. Downstream callers must not treat an early exit as success.
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
