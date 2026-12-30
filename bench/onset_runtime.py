"""Compare production Rust to reference predictions on the fixed test stimuli."""

from __future__ import annotations
import ctypes
from pathlib import Path
import json
import numpy as np

from .turns import scenarios
from .onset_data import ROOT, DEPTH
from .onset_fit import dataset
from .anticipate import infer
from .onset_stalls import summary, scenario


def trace_fn(lib):
    trace = ctypes.CDLL(str(Path(lib).resolve())).trace
    arr = lambda dt: np.ctypeslib.ndpointer(
        dtype=dt, ndim=1, flags="C_CONTIGUOUS,ALIGNED"
    )
    trace.argtypes = [
        ctypes.c_size_t,
        arr(np.int16),
        arr(np.int16),
        arr(np.float32),
        arr(np.uint8),
        ctypes.c_uint64,
    ]
    trace.restype = None

    def f(mic, ref, backlog):
        assert len(mic) == len(ref) and len(mic) % 512 == 0
        n = len(mic) // 512
        scores = np.empty(n, "f")
        pred = np.empty(n, np.uint8)
        trace(
            n,
            np.ascontiguousarray(mic),
            np.ascontiguousarray(ref),
            scores,
            pred,
            backlog,
        )
        return scores, pred

    return f


def run():
    b, score, older = scenario(ROOT, 2)
    use = trace_fn(ROOT / "libtrace.so")
    all_x = dict(np.load(ROOT / "input.npz", allow_pickle=False))
    expected = infer(dict(np.load(ROOT / "model.npz")), dataset(all_x, 2, DEPTH)["x"])
    cut = json.loads((ROOT / "policy.json").read_bytes())["threshold"]
    first = []
    max_error = seen = multiple = 0
    for i, (key, part, kind, env, start, mic, ref) in enumerate(scenarios()):
        if part != 2:
            continue
        j = len(first)
        assert key == b["group"][j] and start == b["start"][j] and kind == b["kind"][j]
        k = b["size"][j]
        samples = 512 * k
        y, pred = use(mic[:samples], ref[:samples], 2)
        z, quiet = use(mic[:samples], ref[:samples], 1)
        assert not quiet.any()
        assert np.array_equal(y, z)
        gold = expected[seen : seen + k]
        max_error = max(max_error, float(np.max(np.abs(y - gold))))
        assert np.array_equal(y >= cut, gold >= cut)
        seen += k
        hits = np.flatnonzero(pred)
        assert (np.diff(hits) >= 17).all()
        if b["first"][j] != -1:
            hits = hits[hits < b["first"][j]]
        first.append(hits[0] if len(hits) else 100000)
        multiple += int(len(hits) > 1)
    assert seen == len(score) and len(first) == len(b["first"])
    result = dict(
        group_count=len(first),
        packets=int(seen),
        max_drift=max_error,
        repeated=multiple,
        quick=summary(b, np.full(len(first), 100000), older, cut, 1),
        stalled=[summary(b, np.array(first), older, cut, j) for j in (2, 4, 8)],
    )
    (ROOT / "rust.json").write_text(json.dumps(result, indent=2) + "\n")
    print(len(first), seen, max_error, multiple, result["stalled"][0])


if __name__ == "__main__":
    run()
