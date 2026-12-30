"""Single pre-registered evaluation of sprint-rate prediction on archived VPT splits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from bench import motion_imprint as net
from bench import motion_imprint_pairs as pairs
from bench import motion_rhythm as rhythm
from bench import motion_tempo as t
from bench import motion_tempo_keys as source

LOCK = Path("reports/motion-tempo-freeze.json")
HELD = Path("reports/motion-tempo-held.json")
CONTROLS = (
    "training_prior",
    "last_state",
    "last_forward",
    "recent",
    "fraction",
    "smoothed",
    "tuned",
    "linear",
    "crossed",
)
CRITERIA = (
    "First result for this predictor on archived Followup + Reaction (54 recordings), already used for earlier controllers.",
    "Support 160 manual ticks, 20 unused ticks, 160 future ticks. Observe at least 20 W support ticks. Only W ticks in query are scored. No sequence identity as input.",
    "Primary: lower Brier + weighted share MAE than each baseline. Both errors strictly lower than final state and observed fraction.",
    "Check paired 95% episode intervals vs observed fraction for both errors. Claim reliable improvement only if both lower bounds are positive.",
    "If criterion fails, no default deployment as learned tempo. Still evaluate the non-personalized and own-demonstration alternatives separately on novel 3D maps.",
)


def frozen():
    files = [
        Path(__file__),
        Path(source.__file__),
        Path(t.__file__),
        Path(net.__file__),
        Path(rhythm.__file__),
        Path("bench/motion_tempo_fit.py"),
        Path("shira/optim.py"),
        Path(source.vpt.__file__),
        t.WEIGHTS,
        t.DEV,
        *source.CATALOG.values(),
    ]
    return {
        "criteria": list(CRITERIA),
        "sha256": {p.name: pairs.sha(p) for p in files},
        "controls": list(CONTROLS),
        "bootstrap": {"draws": rhythm.BOOT, "seed": rhythm.SEED},
        "minimum": t.MINIMUM,
        "pairs": list(source.COHORTS["test"]),
    }


def rule(summary):
    scores = summary["eligible_scores"]
    table = summary["improvement_intervals"]

    def total(name):
        return scores[name]["brier"] + scores[name]["share_mae"]

    return {
        "combined": all(total("network") < total(n) for n in CONTROLS),
        "both": all(
            scores["network"][k] < scores[n][k]
            for k in ("brier", "share_mae")
            for n in ("last_state", "fraction")
        ),
        "paired": all(v[0] > 0 for v in table["fraction"].values()),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--freeze", action="store_true")
    p.add_argument("--cache", type=Path)
    p.add_argument(
        "--save",
        type=Path,
        help="Temporary local keys for reproducible private arena scoring",
    )
    p.add_argument("--output", type=Path, default=HELD)
    a = p.parse_args()
    dev = json.loads(t.DEV.read_bytes())
    if pairs.sha(t.WEIGHTS) != dev["weights"]:
        raise ValueError("Weights differ")
    if a.freeze:
        if LOCK.exists() or HELD.exists():
            raise ValueError("Already frozen")
        net.dump(LOCK, frozen())
        return
    if frozen() != json.loads(LOCK.read_bytes()) or a.output.exists():
        raise ValueError("Changed protocol, or results already exist")
    if a.save is not None and (a.save.exists() or a.save.suffix != ".npz"):
        raise ValueError("Use a fresh .npz path")
    data = source.load("test", a.cache)
    result = t.evaluate(data, t.WEIGHTS.read_bytes(), dev["controls"])
    gates = rule(result)
    report = {
        "lock": pairs.sha(LOCK),
        "test_signature": source.signature(data),
        "gates": gates,
        "passed": all(gates.values()),
        "held": result,
    }
    net.dump(a.output, report)
    if a.save is not None:
        import numpy as np

        np.savez_compressed(a.save, actions=data[0], ids=data[1])
    print(gates)


if __name__ == "__main__":
    main()
