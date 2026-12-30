"""Rehearse refusal to invent details on public instructions outside the draft panel."""

from pathlib import Path
import argparse
from collections import Counter
import json
from shira.corpus import internet
from shira.phrase_input import Composer, can_start, plain
from shira.phrasing import ACTS
from shira.semantic import Meaning


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--debug", action="store_true")
    a = p.parse_args()
    model = Composer.open(Path("models"), Meaning(Path(".local/models")))
    assert model
    counts = Counter()
    for source, q, _ in internet(Path("data/raw")):
        counts["requests"] += 1
        u = plain(q)
        if not u:
            continue
        counts["accepted_format"] += 1
        if not can_start(u):
            continue
        counts["envelope"] += 1
        out = model.compose(q)
        if out is None:
            continue
        counts["intercepted"] += 1
        if not out.problem:
            counts["compiled"] += 1
            counts[ACTS[out.plan.act]] += 1
        if a.debug:
            print(("?" if out.problem else "!"), source, u[:116])
    print(counts)
    a.out.write_text(json.dumps(dict(counts), indent=2) + "\n")


if __name__ == "__main__":
    main()
