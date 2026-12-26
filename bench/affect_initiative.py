"""Synthetic recommendation replays and ablations. No real users or devices."""

from __future__ import annotations

import gc
import json
import random
import tracemalloc
from pathlib import Path

from bench.affect import latency
from shira.affect import Affect
from shira.initiative import ACTIVITIES, Initiative

MODELS = Path("models")


def _profiles(mood):
    """Each synthetic user likes one activity and rejects all others."""
    scores = {}
    for train in (False, True):
        rng = random.Random(37)
        hits = [0] * 12
        for i in range(80):
            favorite = ACTIVITIES[i % 4]
            actor = Initiative(MODELS)
            actor.enable(True, now=0)
            for j in range(12):
                t = 1000 * j
                actor.observe("Привет", now=t)
                state = {
                    **mood,
                    "energy": rng.uniform(0.25, 0.56),
                    "focus": rng.uniform(0.15, 0.44),
                    "persona": rng.choice(("auto", "serious", "playful")),
                }
                idea = actor.tick(state, idle_s=120, now=t + 120)
                hit = idea["activity"] == favorite
                hits[j] += hit
                if train:
                    actor.feedback("like" if hit else "dislike", now=t + 122)
        scores["with_ratings" if train else "no_ratings"] = {
            "hits_by_turn": hits,
            "profiles": 80,
            "last_8_hits": sum(hits[-8:]),
            "last_8_total": 80 * 8,
        }
    return scores


def _outcomes(mood):
    """Same contexts, each activity once as the less successful exercise."""
    trials = {}
    for train in (False, True):
        rng = random.Random(170)
        unsuccessful = 0
        for _ in range(100):
            state = {**mood, "energy": rng.random(), "focus": rng.random()}
            for avoid in ACTIVITIES:
                actor = Initiative(MODELS)
                actor.enable(True, now=0)
                if train:
                    for i in range(16):
                        name = ACTIVITIES[i % 4]
                        actor.observe(
                            activity=name, outcome=(name != avoid), now=i * 60
                        )
                idea = actor.tick(state, idle_s=600, now=1500)
                unsuccessful += idea["activity"] == avoid
        trials["with_outcomes" if train else "no_outcomes"] = {
            "selected_less_successful": unsuccessful,
            "trials": 400,
        }
    return trials


def run():
    actor = Initiative(MODELS)
    affect = Affect(MODELS)
    mood = affect.snapshot()
    actor.enable(True, now=0)
    idle = [t for t in range(12 * 3600) if actor.tick(mood, now=t, idle_s=t)]
    assert idle == [120]
    stops = 0
    for t in range(43201, 63201, 200):
        actor.enable(True, now=t)
        actor.observe("Привет", now=t)
        actor.stop(now=t + 119)
        stops += actor.tick(mood, now=t + 130, idle_s=130) is None
    gc.collect()
    tracemalloc.start()
    actor = Initiative(MODELS)
    retained, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    actor.enable(True)
    result = {
        "synthetic_only": True,
        "idle_12h_at_1hz_offer_times_s": idle,
        "suppressed_after_f9": stops,
        "f9_trials": 100,
        "user_ratings": _profiles(mood),
        "exercise_outcomes": _outcomes(mood),
        "tracemalloc_bytes": {"retained": retained, "peak": peak},
        "time_in_memory": {
            "idle": latency(lambda: actor.tick(mood, idle_s=60)),
            "observe": latency(lambda: actor.observe("Оставим это на потом")),
            "opinion": latency(lambda: actor.opinion(mood)),
            "outcome": latency(lambda: actor.observe(activity="chess", outcome=True)),
        },
    }
    path = Path("reports/affect_initiative.json")
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", "utf-8")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    run()
