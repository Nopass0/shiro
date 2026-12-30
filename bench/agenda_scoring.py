"""Speech assessment at the client/worker boundary. Simulated perfect name
selection is explicitly separate from unaided actions; no user is scored.
"""

import argparse
import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path

from shira.agenda import NAME, Planner, norm, respond
from shira.phrase_input import Composer
from shira.semantic import Meaning


def score(rows, reader, resolver):
    raw = []
    for r in rows:
        h = r["heard"]
        transcript = h[0][0] if len(h[0]) == 1 else "-"
        assert not any("\t" in t or "\n" in t for t in [transcript, *r["lines"]])
        raw.append("\t".join([transcript, *r["lines"]]))
    answers = subprocess.check_output(
        [str(resolver)], input="\n".join(raw) + "\n", text=True, encoding="utf8"
    ).splitlines()
    total = Counter()
    for row, answer in zip(rows, answers, strict=True):
        kind, *options = answer.split("\t")
        correct = norm(row["key"])
        expected = row["expected"]
        enabled = expected is not None
        total["wanted" if enabled else "negative"] += 1
        k = (
            0
            if kind == "AUTO"
            else next(
                (
                    i
                    for i, s in enumerate(options)
                    if norm(NAME.search(s)[1]) == correct
                ),
                None,
            )
        )
        hit = None
        row["state"] = kind
        if not enabled and kind == "ASK":
            # A negative has no valid name to select, including when an
            # unrelated note with a similar name exists.
            row["candidate_if_misselected"] = options
            if any(
                "clock" in respond(reader, {"query": q, "lines": row["lines"]})
                for q in options
            ):
                total["negative_risk_if_explicitly_selected"] += 1
            k = None
        if k is not None:
            query = options[k]
            row["query"] = query
            hit = respond(reader, {"query": query, "lines": row["lines"]})
            if "clock" not in hit:
                row["miss"] = hit["text"]
                hit = None
        if kind == "ASK":
            total["asked" if enabled else "negative_menu"] += 1
        if hit is not None:
            ok = (
                norm(NAME.search(options[k])[1]) == correct
                and hit["clock"] == expected
                and hit["act"] == row["act"]
                and hit["topic"] == row["topic"]
            )
            point = (
                ("auto" if kind == "AUTO" else "assisted")
                if ok
                else ("wrong" if enabled else "spurious")
            )
            row["output"] = hit
        else:
            point = "miss" if enabled else "blocked"
        row["case"] = point
        total[point] += 1
    return dict(total)


def run(raw, resolver, base, weights):
    inputs = json.loads(raw.read_text(encoding="utf8"))
    enc = Meaning(base)
    model = Planner(weights, enc, Composer.open(weights, enc))
    records = []
    for shift in range(2):
        rows = [dict(z, heard=[z["heard"][shift]]) for z in inputs["rows"]]
        summary = score(rows, model, resolver)
        print(shift, summary, flush=True)
        records.append({"totals": summary, "rows": rows})
    return {
        "assets": inputs["assets"],
        "held": inputs["held"],
        "speaker": inputs.get("speaker", "cl15"),
        "source": hashlib.sha256(raw.read_bytes()).hexdigest(),
        "protocol": "T-One with different pre-roll lengths. Synthetic speech. File and resolver per request. A draft is accepted only if kind, project, act and time all agree. For assisted, an oracle picks the requested visible name from the menu. Not an end-to-end UI test. The Rust intent and name gates are included. Negative menus assume the user chooses none. Risk if a user selects a wrong name is separate.",
        "records": records,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("file", type=Path)
    p.add_argument("resolver", type=Path)
    p.add_argument("base", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.write_text(
        json.dumps(
            run(a.file, a.resolver.resolve(), a.base, Path("models")),
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf8",
    )
