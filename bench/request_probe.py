"""Text in, proposals out. This observer has no input privileges or saved skills."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from time import perf_counter_ns

from shira.actions import Actions
from shira.goals import split_requests
from shira.memory import Memory

ROOT = Path(__file__).resolve().parents[1]


def read_request(host, request):
    attempts = []
    original = host.router.interpret
    stepper = host.router.stepper
    prediction = stepper.predict
    goals = []

    def observe(q, *args, **kwargs):
        result = original(q, *args, **kwargs)
        assert result.query is not None and result.vector is not None
        attempts.append([q, int(result.goal)])
        return result

    def record(goal, state, history):
        assert state.dtype.kind == history.dtype.kind == "i"
        goals.append(int(goal))
        return prediction(goal, state, history)

    host.router.interpret = observe
    stepper.predict = record
    try:
        start = perf_counter_ns()
        if "text" in request:
            assert set(request) == {"screen", "text"}
            host.cancel()
            result = host.begin(request["text"], request["screen"])
        else:
            assert set(request) == {"screen"}
            result = host.advance(request["screen"])
        result["decision_us"] = (perf_counter_ns() - start) // 1000
        result["network_goals"] = goals
        result["read"] = attempts
        return result
    finally:
        host.router.interpret = original
        stepper.predict = prediction


def baseline(router, text):
    pair = router.requests
    assert pair
    router.requests = None
    try:
        return [[s, int(router.interpret(s).goal)] for s in split_requests(text)]
    finally:
        router.requests = pair


def run(directory):
    memory = Memory(directory)
    host = Actions(ROOT / "models", ROOT / ".local/models", memory)
    assert host.router.requests and not memory.skills()
    print(json.dumps({"mode": "direct"}), flush=True)
    for raw in sys.stdin:
        request = json.loads(raw)
        if set(request) == {"ablate"}:
            result = {"base": baseline(host.router, request["ablate"])}
        else:
            result = read_request(host, request)
        print(json.dumps(result), flush=True)
    memory.close()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp:
        run(Path(temp))
