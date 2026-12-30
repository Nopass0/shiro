"""Time complete Rust v1 and v2 predictions on alternating identical RGB views."""

from __future__ import annotations

import argparse
import ctypes as c
import json
from pathlib import Path

import cv2
import numpy as np

from .exemplar_cases import examples
from .exemplar_foil import Bank, read
from .exemplar_set import OUT
from .exemplar_twins import cases


class Compare:
    def __init__(self):
        self.call = c.CDLL(str((OUT / "libcompare.so").resolve())).compare
        self.call.restype = c.c_int
        self.call.argtypes = [c.c_void_p, c.c_size_t, c.c_size_t] * 2 + [
            c.c_void_p,
            c.c_void_p,
            c.c_bool,
        ]

    def __call__(self, case, reverse):
        args = []
        for v in [case.ref, case.image]:
            assert v.dtype == np.uint8 and v.flags.c_contiguous and v.shape[2:] == (3,)
            args.extend([v.ctypes.data, v.shape[1], v.shape[0]])
        timing = np.zeros(2, "d")
        out = np.zeros((2, 5), np.uint32)
        status = self.call(*args, timing.ctypes.data, out.ctypes.data, reverse)
        assert status in (0, 1)
        return status, timing, out


def expect(part):
    if part in ("pair", "desktop", "grid"):
        return None
    d = json.loads(Path("reports/foil-fit.json").read_text())
    cfg = d["best"]
    assert d["wide"]
    out = []
    for wide in (False, True):
        a = Bank(part, wide)
        direct, hint = a.direct, a.hint
        if wide:
            state = read(Path("models/foil.bin"), cfg["hidden"], True)
            top, other = a.logits(state)
            if cfg["policy"] == "wider":
                direct = a.strict & (a.rank["margin"] >= 0.12)
            direct = direct & (other < cfg["limit"])
            hint = hint & (top >= cfg["floor"]) & (other < cfg["limit"])
        result = np.zeros((a.n, 5), np.uint32)
        result[direct, 0] = 1
        result[hint, 0] = 2
        result[direct, 1:] = a.b["single"][direct]
        result[hint, 1:] = a.rank["pos"][hint]
        out.append(result)
    return np.stack(out, 1)


def run(part):
    cv2.setNumThreads(1)
    comparator = Compare()
    valid = []
    timing = []
    outputs = []
    truth = []
    kinds = []
    modes = []
    references = expect(part)
    if references is None:
        stream = examples(part, "test", 1488 if part == "grid" else 640)
    else:
        stream = (v for v, _ in cases(part))
    for i, v in enumerate(stream):
        status, t, out = comparator(v, bool(i % 2))
        if references is not None:
            check = out.copy()
            check[check[:, 0] > 2] = 0
            np.testing.assert_array_equal(check, references[i], err_msg=str(i))
        timing.append(t)
        valid.append(status)
        outputs.append(out)
        truth.append(bool(v.target is not None and not v.ambiguous))
        kinds.append(v.mode)
        modes.append(v.target or (0, 0, 0, 0))
    a = np.array(outputs)
    t = np.array(timing)
    goal = np.array(modes)
    correct = np.array(truth)
    can = np.array(valid, dtype=bool)
    report = {
        "n": len(a),
        "unreadable": int((~can).sum()),
        "compared_to_python": references is not None,
    }
    for j, key in enumerate(("old", "new")):
        tags = a[:, j, 0]
        xy = a[:, j, 1:3].astype(float) * 0.5 + a[:, j, 3:5] * 0.5
        right = correct & np.all((goal[:, :2] <= xy) & (xy < goal[:, 2:]), 1)
        hits = (tags == 1) | (tags == 2)
        med, tail = np.quantile(t[can, j], [0.5, 0.95])
        report[key] = {
            "strong": int(np.sum((tags == 1) & right)),
            "wrong_strong": int(np.sum((tags == 1) & ~right)),
            "soft": int(np.sum((tags == 2) & right)),
            "wrong_soft": int(np.sum((tags == 2) & ~right)),
            "skip": int(np.sum(~hits)),
            "limited": int(np.sum(tags == 4)),
            "median_ms": float(med),
            "p95_ms": float(tail),
        }
    print(part, report, flush=True)
    (OUT / f"online-{part}.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "part", choices=("dev", "bootstrap", "reserve", "pair", "desktop", "grid")
    )
    run(p.parse_args().part)
