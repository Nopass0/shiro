"""Offline evaluations of the delivery module. Reports contain aggregates only."""

from __future__ import annotations

import argparse
import gc
import json
import platform
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np

from shira.affect import DELIVERY, NUANCES, STYLES, TURNS, Affect, masked
from shira.ambience import Ambience
from shira.events import AMBIENT, GROUPS, choose
from shira.router import Router
from shira.semantic import Meaning

STYLE = dict(zip(TURNS, ("neutral", "bright", "bright", "calm", "calm", "neutral")))
LENGTH = dict(zip(TURNS, ("normal", "short", "normal", "short", "short", "long")))
CUE = {"warm": "ack", "play": "chuckle", "explore": "hmm"}


def delivery(rows):
    confusion = np.zeros((len(STYLES), len(STYLES)), int)
    lengths = suggestions = unexpected = bright_on_serious = 0
    for label, state in rows:
        confusion[STYLES.index(STYLE[label]), STYLES.index(state["style"])] += 1
        lengths += int(state["length"] == LENGTH[label])
        if state["cue"] != "none":
            suggestions += 1
            unexpected += int(CUE.get(label) != state["cue"])
        if STYLE[label] == "calm" and state["style"] == "bright":
            bright_on_serious += 1
    return {
        "n": len(rows),
        "style_order": STYLES,
        "confusion": confusion.tolist(),
        "style_accuracy": float(np.trace(confusion) / len(rows)),
        "length_agreement": lengths / len(rows),
        "suggestions": suggestions,
        "cue_outside_expected_class": unexpected,
        "bright_on_support_or_repair": bright_on_serious,
    }


def held_out(actor, data, router):
    """Each example starts with a fresh session. Never write the utterances."""
    tests = []
    for row in (data / "affect.tsv").read_text(encoding="utf8").splitlines():
        if row.startswith("test\t"):
            _, label, items = row.split("\t")
            tests.extend((label, s) for s in items.split("|"))
    outputs = {"always_neutral": [], "lexical": []}
    if router is not None:
        outputs.update(joint=[], router=[])
    for label, text in tests:
        outputs["always_neutral"].append((label, actor.reset()))
        outputs["lexical"].append((label, actor.ingest(text, now=0)))
        if router is not None:
            intent = router.interpret(text)
            actor.reset()
            outputs["joint"].append(
                (label, actor.ingest(text, vector=intent.vector, now=0))
            )
            actor.reset()
            outputs["router"].append((label, actor.ingest(text, intent, now=0)))
    return {key: delivery(rows) for key, rows in outputs.items()}


def fine_delivery(actor, data, router):
    """End-to-end nuance agreement including abstentions, routing and guards."""
    tests = []
    for row in (data / "affect_expression.tsv").read_text("utf8").splitlines():
        if row.startswith("test\t"):
            _, label, variants = row.split("\t")
            for text in variants.split("|"):
                tests.append((label, text, router.interpret(text) if router else None))
    modes = ["lexical", "joint", "router"] if router else ["lexical"]
    results = {}
    for mode in modes:
        table = np.zeros((len(NUANCES), len(NUANCES)), int)
        for label, text, intent in tests:
            actor.reset()
            args = {}
            if mode == "router":
                args["intent"] = intent
            if mode == "joint":
                args["vector"] = intent.vector
            state = actor.ingest(text, now=0, **args)
            kind = actor._expression.kind
            # A chess turn routed to the game has the same delivery as a challenge.
            if kind == "game":
                kind = "challenge"
            if (
                kind not in NUANCES
                or state["expression"]["intent"] != DELIVERY[kind][2]
            ):
                kind = "other"
            table[NUANCES.index(label), NUANCES.index(kind)] += 1
        results[mode] = {
            "correct": int(np.trace(table)),
            "n": int(table.sum()),
            "class_order": NUANCES,
            "confusion": table.tolist(),
        }
    return results


def expression_scenarios(actor):
    """Only fixed emotion labels and delivery parameters enter this report."""
    summary = {}

    def record(name, state):
        summary[name] = {
            k: v for k, v in state["expression"].items() if k != "instruction"
        }

    record("initial", actor.reset())
    record("puzzle", actor.ingest("Собери пазл", activity="puzzle", now=0))
    record("waiting", actor.tick(9))
    record("failure", actor.ingest(outcome=False, now=10))
    record("retry", actor.ingest("Ещё раз", activity="puzzle", now=11))
    record("recovery", actor.ingest(outcome=True, now=12))
    for activity in ("task", "puzzle", "game"):
        actor.reset()
        actor.ingest(activity=activity, outcome="pending", now=0)
        record(activity + "_success", actor.ingest(outcome=True, now=1))
    actor.reset()
    record("slow_success", actor.ingest(activity="task", outcome=True, elapsed_ms=7000))
    actor.reset()
    record("first_call", actor.ingest("Широ", now=0))
    record("second_call", actor.ingest("Широ", now=3))
    for name, text in (
        ("praise", "Ты умница"),
        ("encourage", "Подбодри меня"),
        ("play", "Пошути"),
    ):
        actor.reset()
        record(name, actor.ingest(text, now=0))
        record("playful_" + name, actor.feedback("playful", now=0))
        record("serious_" + name, actor.feedback("serious", now=0))
    actor.reset()
    for t, (name, code) in enumerate((("click", 485), ("signal", 476), ("alarm", 317))):
        record(name, actor.ingest(sound={"code": code, "confidence": 0.95}, now=t * 3))
    return summary


def audio_replay(actor, data, models):
    """Evaluate held-out windows in acquisition order. No sound is decoded here."""
    cache = data / "cache/ambient.npz"
    if not cache.is_file() or not (models / "events.npz").is_file():
        return None
    with np.load(cache, allow_pickle=False) as db:
        test = db["fold"] == 5
        labels, preds, features = [db[key][test] for key in ("target", "y", "h")]
    with np.load(models / "events.npz", allow_pickle=False) as db:
        weights = dict(db)
    matched = []
    cue = alerts = speech_alerts = 0
    for label, yy, hh in zip(labels, preds, features):
        actor.reset()
        memory = Ambience(actor.model.discounts)
        previously_seen = False
        for idx, (y, h) in enumerate(zip(yy, hh)):
            t = idx * 0.48
            code, p, basis = choose(y, h, weights)
            sound = {
                "code": code,
                "source": "mic",
                "confidence": round(p, 4),
                "speech": round(float(y[:4].max()), 4),
                "basis": basis,
                "silent": code in AMBIENT,
            }
            state = actor.ingest(sound=sound, now=t)
            cue += int(state["cue"] != "none")
            if state["mood"] == "настороженно":
                alerts += 1
                speech_alerts += int(label == 10)
            event = memory.observe(sound, t)
            if event is None or label >= len(GROUPS) or code not in GROUPS[label]:
                continue
            if previously_seen:
                fixed = Ambience(actor.model.discounts).observe(sound, t)
                matched.append((event.novelty, fixed.novelty))
            previously_seen = True
    adaptive, fixed = np.asarray(matched).mean(0)
    return {
        "fold": 5,
        "clips": len(labels),
        "windows": int(preds.shape[0] * preds.shape[1]),
        "speech_windows": int((labels == 10).sum() * preds.shape[1]),
        "cue_recommendations": cue,
        "alert_mood_windows": alerts,
        "alert_mood_on_speech_windows": speech_alerts,
        "repeat_matched_windows": len(matched),
        "mean_repeat_novelty": float(adaptive),
        "mean_repeat_without_memory": float(fixed),
        "relative_attenuation": float(1 - adaptive / fixed),
    }


def context(actor):
    replay = []
    for first in ("Ура, получилось", "Мне тревожно"):
        actor.reset()
        actor.ingest(first, now=0)
        state = actor.ingest("Что такое радуга", now=3)
        replay.append(state)
    actor.reset()
    cue_count = sum(actor.ingest("Пошути", now=i)["cue"] != "none" for i in range(180))
    no_memory = 0
    for i in range(180):
        actor.reset()
        no_memory += int(actor.ingest("Пошути", now=i)["cue"] != "none")
    actor.reset()
    actor.feedback("playful", now=0)
    rain = {"code": 283, "basis": "custom", "confidence": 0.95, "source": "mic"}
    background = [actor.ingest(sound=rain, now=0.32 * i)["novelty"] for i in range(45)]
    alert = actor.ingest(
        sound={"code": 317, "confidence": 0.97, "source": "mic"}, now=15.0
    )
    after = actor.ingest(sound=rain, now=195.0)
    actor.reset()
    serious = actor.feedback("serious", now=0)
    playful = actor.feedback("playful", now=0)
    interrupted = actor.ingest("Пошути", interrupted=True, now=1)
    auto = actor.feedback("auto", now=3)
    return {
        "same_factual_question": {
            "after_success": replay[0],
            "after_distress": replay[1],
        },
        "refractory_180_requests_at_1hz": {
            "with_memory": int(cue_count),
            "reset_every_turn": no_memory,
        },
        "synthetic": {
            "rain_novelty_first": background[0],
            "rain_novelty_after_45": background[-1],
            "alarm_in_playful_mode": alert,
            "rain_novelty_after_pause": after["novelty"],
        },
        "instant_switch": {
            "serious": serious,
            "playful": playful,
            "interrupted": interrupted,
            "auto": auto,
        },
    }


def stability(actor):
    rng = np.random.default_rng(127)
    actor.reset()
    t = 0.0
    peak = np.full(6, -np.inf)
    low = np.full(6, np.inf)
    fields = ("tone", "strength", "gesture_ms", "check_ms")
    expressive = []
    outcomes = ("success", "blocked", "pending", "cancelled", "failure")
    for _ in range(12000):
        t += float(rng.uniform(0, 2))
        state = actor.ingest(
            sound={"code": int(rng.integers(521)), "confidence": float(rng.random())},
            outcome=outcomes[int(rng.integers(len(outcomes)))],
            now=t,
        )
        assert state["cue"] == "none"
        ex = state["expression"]
        expressive.append([ex[key] for key in fields])
        peak = np.maximum(peak, actor._state)
        low = np.minimum(low, actor._state)
    assert (peak <= 1.0).all() and (low >= [-1, 0, 0, 0, 0, -1]).all()
    observed = np.array(expressive)
    assert (observed <= [1, 1, 180, 90]).all() and (observed >= [-1, 0, 76, 16]).all()
    end = actor.tick(t + 3600)
    # Compare direct integration to 3000 GUI ticks, keeping all inputs identical.
    values = []
    for steps in (1, 3000):
        actor.reset()
        actor.ingest("Ура", sound={"code": 353, "confidence": 0.89}, now=0.0)
        for step in range(1, steps + 1):
            actor.tick(60.0 * step / steps)
        values.append(actor._state.copy())
    return {
        "events": 12000,
        "min": low.round(5).tolist(),
        "max": peak.round(5).tolist(),
        "expression_min": dict(zip(fields, observed.min(0).tolist())),
        "expression_max": dict(zip(fields, observed.max(0).tolist())),
        "after_one_hour_idle": end,
        "tick_partition_error": float(np.max(np.abs(values[0] - values[1]))),
    }


def latency(fn, n=2000):
    for _ in range(min(20, n)):
        fn()
    times = np.empty(n)
    for i in range(n):
        t0 = time.perf_counter_ns()
        fn()
        times[i] = (time.perf_counter_ns() - t0) / 1000.0
    p50, p95, p99 = np.percentile(times, [50, 95, 99]).round(3)
    return {"n": n, "p50_us": float(p50), "p95_us": float(p95), "p99_us": float(p99)}


def profile(models, router):
    phrase = "Как ты считаешь, какие есть способы организовать работу?"
    event = {"code": 283, "source": "mic", "confidence": 0.95, "basis": "custom"}
    gc.collect()
    tracemalloc.start()
    actor = Affect(models)
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    timing = {
        "load": latency(lambda: Affect(models), n=60),
        "tick": latency(actor.tick),
        "sound": latency(lambda: actor.ingest(sound=event)),
        "outcome": latency(lambda: actor.ingest(outcome="success")),
        "text_only": latency(lambda: actor.ingest(phrase)),
    }
    if router is not None:
        intent = router.interpret(phrase)
        timing["reused_intent"] = latency(lambda: actor.ingest(phrase, intent))
        timing["encoder_only"] = latency(
            lambda: router.semantic.encode([masked(phrase)]), n=150
        )
    return {
        "host": platform.system(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "model_bytes": (models / "affect.npz").stat().st_size,
        "warm_load_tracemalloc_bytes": {"retained": current, "peak": peak},
        "timing": timing,
    }


def run(models, data, base, report):
    actor = Affect(models)
    router = (
        Router(models, Meaning(base, threads=1))
        if (base / "semantic.onnx").is_file()
        else None
    )
    result = {
        "held_out": held_out(actor, data, router),
        "fine_delivery": fine_delivery(actor, data, router),
        "expression": expression_scenarios(actor),
        "audio": audio_replay(actor, data, models),
        "context": context(actor),
        "stability": stability(actor),
        "profile": profile(models, router),
    }
    report.parent.mkdir(exist_ok=True, parents=True)
    report.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--base", type=Path, default=Path(".local/models"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--report", type=Path, default=Path("reports/affect.json"))
    run(**vars(parser.parse_args()))
