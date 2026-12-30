"""Ask the local CPU worker with no desktop attached and no fallback generator."""

import argparse
import json
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

from bench.windows_help_fit import BASE, OUTSIDE, challenges, lines
from shira.windows_help import Help
from shira.worker import Local


def suite(source, model, verbose=False, baseline=False):
    cases = challenges(source)
    if source.stem == "windows_help_test":
        cases += [("", q) for q in lines(OUTSIDE)[36:]]
    cases = [(key if key != "-" else "", q) for key, q in cases]
    with tempfile.TemporaryDirectory() as folder:
        out = []
        client = Local(
            BASE, Path("models"), Path(folder) / "none", Path(folder), out.append
        )
        client.answers.guide = None if baseline else Help(model)
        data = Counter()
        routes = Counter()
        speeds = []
        try:
            for i, (key, q) in enumerate(cases, 1):
                client.history.clear()
                client.actions.cancel()
                out.clear()
                client.command({"cmd": "ask", "id": i, "text": q, "personal": True})
                ans = next(o for o in out if o["event"] == "answer")
                actual = ans.get("evidence", "")
                picked = (
                    actual.removeprefix("help.") if ans.get("source") == "guide" else ""
                )
                route = ans.get("route")
                routes[f"{route}/{ans.get('source') or ans['status']}"] += 1
                status = (
                    "unsuitable"
                    if not key and picked
                    else "declined"
                    if not key
                    else "missing"
                    if not picked
                    else "correct"
                    if picked == key
                    else "incorrect"
                )
                data[status] += 1
                if picked:
                    assert (
                        route == "chat"
                        and client.actions.task is None
                        and ans["status"] == "done"
                    )
                    speeds.append(ans["ms"])
                if ans.get("can_correct"):
                    data["editable"] += 1
                if ans.get("voice_text"):
                    data["spoken_variants"] += 1
                if verbose and (
                    status not in {"declined", "correct"} or route != "chat"
                ):
                    print(status, key, route, ans.get("source"), actual, q, flush=True)
        finally:
            client.close()
        return {
            "examples": len(cases),
            "guide": dict(data),
            "routes": dict(routes),
            "guide_p50_p95_ms": np.round(np.percentile(speeds, [50, 95]), 3).tolist()
            if speeds
            else [],
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--model", type=Path, default=Path("models"))
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--baseline", action="store_true")
    args = p.parse_args()
    result = suite(args.source, args.model, args.verbose, args.baseline)
    args.dest.write_text(json.dumps(result, indent=2) + "\n", "utf8")
    print(result)
