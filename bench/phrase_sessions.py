"""Play actual corrections. A missed start is counted again on dependent turns."""

from __future__ import annotations
import json
import time
from pathlib import Path
from collections import Counter
import numpy as np
from shira.phrase_input import (
    ACTS,
    SUBJECTS,
    Composer,
    Writer,
    Context,
    Classifier,
    WEIGHTS,
    plain,
)
from shira.semantic import Meaning
from shira.phrase_gate import Gate


def cases(path=Path("data/phrase_sessions.tsv")):
    for line in path.read_text(encoding="utf8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        scene, action, details, text = line.split("\t")
        wanted = {}
        for item in details.split():
            if item == "-":
                continue
            k, v = item.split("=", 1)
            wanted[k] = SUBJECTS.index(v) if k == "topic" else int(v)
        yield int(scene), action, wanted, text


def evaluate(model, verbose, *, path=Path("data/phrase_sessions.tsv")):
    count = Counter()
    last = remember = target = None
    chains = {}
    ms = []
    examples = []
    for sid, action, wanted, query in cases(path):
        if sid != last:
            remember = None
            target = {}
            chains[sid] = True
        last = sid
        if action not in ("edit", "other", "block"):
            target = dict(act=ACTS.index(action))
        target.update(wanted)
        t = time.perf_counter_ns()
        result = model.compose(query, remember)
        ms.append((time.perf_counter_ns() - t) / 1e6)
        remember = result.plan if result else None
        done = result and not result.problem
        kind = action if action in ("edit", "other", "block") else "start"
        count[kind + "_n"] += 1
        if kind == "other":
            ok = result is None
        elif kind == "block":
            ok = not done
        else:
            ok = done and all(getattr(result.plan, k) == v for k, v in target.items())
        if done and not ok:
            count["bad_draft"] += 1
        if not ok:
            chains[sid] = False
            note = " ".join(
                str(k) + "=" + str(getattr(result.plan, k))
                for k, v in target.items()
                if done and getattr(result.plan, k) != v
            )
            name = "-" if result is None else "?" if result.problem else result.text
            pred = model.classifier.predict(plain(query))
            if verbose:
                print(
                    str(sid), query, "→", name, note, ACTS[pred[0]], round(pred[1], 3)
                )
            examples.append(dict(session=sid, request=query, answer=name))
        count[kind + "_correct"] += int(bool(ok))
    count["chains"] = sum(chains[i] for i in chains if i <= 20)
    count["chains_n"] = sum(i <= 20 for i in chains)
    report = dict(
        **count,
        all_cases=len(ms),
        p50_p95_ms=np.percentile(ms, [50, 95]).round(3).tolist(),
        errors=examples,
    )
    print(dict(count), report["p50_p95_ms"])
    return report


def build(folder, enc, threshold=0.7, gate_path=None):
    with np.load(Path("models") / WEIGHTS, allow_pickle=False) as d:
        writer = Writer(d)
    with np.load(folder, allow_pickle=False) as d:
        cl = Context(d, enc) if "center" in d else Classifier(d, enc)
    gate = None
    if gate_path:
        with np.load(gate_path, allow_pickle=False) as z:
            gate = Gate(z, enc)
    return Composer(writer, cl, threshold, gate)


def main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("weights", nargs="+", type=Path)
    p.add_argument("--threshold", default=0.7, type=float)
    p.add_argument("--gate", type=Path)
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--out", type=Path)
    p.add_argument("--data", type=Path, default=Path("data/phrase_sessions.tsv"))
    a = p.parse_args()
    enc = Meaning(Path(".local/models"))
    stats = {}
    for path in a.weights:
        print(path)
        instance = build(path, enc, a.threshold, a.gate)
        stats[path.name] = evaluate(instance, a.verbose, path=a.data)
    if a.out:
        a.out.write_text(
            json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
