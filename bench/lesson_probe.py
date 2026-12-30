"""Isolated client of the production Windows action planner, no input privileges."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from time import perf_counter_ns

from shira.actions import Actions
from shira.memory import Memory

ROOT = Path(__file__).resolve().parents[1]


def example(name, city):
    return [
        f"Введи в поле «Имя» «{name}»",
        f"Введи в поле «Город» «{city}»",
        f"Введи в поле «Подпись» «{name}, {city}»",
    ]


def forbid(*args, **kwargs):
    raise AssertionError("a saved token program was routed through text")


def run(directory):
    models = ROOT / "models"
    initial = Memory(directory)
    actions = Actions(models, directory, initial)
    pair = actions.suggest_lesson(example("Лада", "Казань"), example("Артём", "Псков"))
    assert pair["lesson_template"] == example("{имя}", "{город}"), pair
    assert not initial.skills() and "action" not in pair
    actions.teach("Карточка участника", pair["lesson_template"])
    initial.close()
    del actions
    memory = Memory(directory)
    (item,) = memory.skills()
    host = Actions(models, directory, memory)
    host.router.interpret = host.router.model.infer = forbid
    stepper = host.router.stepper
    predict = stepper.predict
    goals = []

    def record(goal, state, history):
        assert state.dtype.kind == history.dtype.kind == "i"
        goals.append(int(goal))
        return predict(goal, state, history)

    stepper.predict = record
    print(
        json.dumps({"fields": item["fields"], "program": pair["lesson_template"]}),
        flush=True,
    )
    for raw in sys.stdin:
        line = json.loads(raw)
        goals.clear()
        start = perf_counter_ns()
        if "values" in line:
            host.cancel()
            result = host.run_lesson(
                item["id"], item["version"], line["values"], line["screen"]
            )
        else:
            result = host.advance(line["screen"])
        result["decision_us"] = (perf_counter_ns() - start) // 1000
        result["network_goals"] = goals
        print(json.dumps(result), flush=True)
    memory.close()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp:
        run(Path(temp))
