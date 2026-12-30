"""Paired fits on exactly the same cached speech. Select on dev only."""

import argparse
import functools
import json
import shutil
from pathlib import Path

from bench import slot_fit


def run(args):
    slot_fit.examples = functools.lru_cache(maxsize=2)(slot_fit.examples)
    stats = {}
    for seed in (250, 517, 881):
        for simple in (True, False):
            for adam in (True, False):
                name = (
                    ("linear" if simple else "hidden")
                    + ("-aw-" if adam else "-ss-")
                    + str(seed)
                )
                target = args.out / name
                slot_fit.train(
                    argparse.Namespace(
                        tag=name,
                        input=args.input,
                        out=args.out,
                        seed=seed,
                        limit=0,
                        adam=adam,
                        linear=simple,
                        steps=900,
                    )
                )
                result = json.loads((target / "run.json").read_text())
                result.pop("track")
                stats[name] = result
    top = max(
        stats,
        key=lambda k: (
            stats[k]["gated"]["utility"],
            -stats[k]["loss"],
            -stats[k]["params"],
        ),
    )
    doc = {"candidates": stats, "chosen": top}
    (args.out / "models.json").write_text(json.dumps(doc, indent=2) + "\n")
    shutil.copyfile(args.out / top / "slot_ear.npz", args.out / "slot_ear.npz")
    print("dev only", top)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=Path("runs/relay/dictation"))
    p.add_argument("--out", type=Path, default=Path("runs/relay/slots"))
    run(p.parse_args())
