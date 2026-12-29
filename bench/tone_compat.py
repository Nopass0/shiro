"""One deterministic end-to-end ASR test in a CPU feature emulator.
Run as a module on x86-64. Use only for numerical checks, never for timing.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from shira.hearing import Listener
from shira.ocr import session


def run(args):
    import onnxruntime as ort

    print(ort.__version__, np.__version__, flush=True)
    net = Listener.__new__(Listener)
    net.asr = session(args.graph, 1)
    vocab = json.loads((args.base / "asr_vocab.json").read_text(encoding="utf8"))
    net.symbols = {v: k.replace("|", " ") for k, v in vocab.items()}
    net.reset()
    print("ready", flush=True)
    rows = np.fromfile(args.pcm, dtype="<i2")
    x = rows[16 * args.start : 16 * (args.start + 300 * args.steps)]
    if len(x) != 4800 * args.steps:
        raise ValueError("short stimulus")
    sentences = []
    for i, chunk in enumerate(x.reshape(-1, 4800)):
        text = net.recognize(chunk)
        if not np.isfinite(net.state).all():
            raise ValueError("non-finite state")
        print(i, text, flush=True)
        sentences.append(text)
    args.dest.write_text(
        json.dumps(
            {
                "ort": ort.__version__,
                "graph": args.graph.name,
                "start": args.start,
                "steps": args.steps,
                "partial": sentences,
            },
            ensure_ascii=False,
            indent=1,
        )
        + "\n",
        encoding="utf8",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("graph", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--pcm", type=Path, default=Path("runs/race-audio/caption.pcm"))
    p.add_argument("--start", type=int, default=500)
    p.add_argument("--steps", type=int, default=13)
    run(p.parse_args())
