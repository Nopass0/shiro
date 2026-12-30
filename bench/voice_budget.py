"""One-thread acoustic deadline probe, independent of ASR, IPC and the device.

Use the public synthesis iterator with its real text, flow and Vocos weights.
Compare the CPU service time and elapsed time in this process. A second pass
replays the measured block intervals under a *hypothetical* CPU slowdown.
This is only a sensitivity test. It cannot emulate a particular old CPU.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import platform
import time
from pathlib import Path

import numpy as np

from bench.playout_report import describe, measure
from shira.mel_emphasis import SOURCE
from shira.mel_sampler import DesktopVoice, acoustic_blocks
from shira.playout import Lead, cpu_budget

HZ = 24000
# Retain short opening reactions as well as multi-window sentences. These
# measure startup and continuity under load, not out-of-sample pronunciation.
ROWS = (
    ("ready", "neutral", "Готово."),
    ("move", "focused", "Сейчас перенесу папку."),
    ("look", "joy", "Ой, смотри, за окном появилась радуга!"),
    ("bridge", "calm", "Ты можешь закончить мысль. Я слушаю."),
    ("route", "surprised", "Ух ты! Ты успел пройти весь маршрут с первой попытки?"),
    ("date", "serious", "Перенесли на среду. Встреча начнётся в девять сорок пять."),
    ("detail", "playful", "А может, оставим пару синих деталей для маленькой лодочки?"),
    ("race", "annoyed", "Опять пропустила ворота! Дай мне ещё одну попытку."),
    (
        "mark",
        "neutral",
        "Для начала я выделю два одинаковых слова, а потом покажу тебе разницу между этими абзацами.",
    ),
    (
        "quiet",
        "calm",
        "Можно просто посидеть вместе. А если захочешь поговорить, я тебя выслушаю.",
    ),
    (
        "drawer",
        "curious",
        "Как думаешь, почему все фотографии исчезли из общего альбома, хотя на телефоне они остались?",
    ),
    (
        "play",
        "joy",
        "Я наконец поняла, как это работает! Хочешь, я покажу тебе самый короткий путь через горы?",
    ),
    (
        "tasks",
        "focused",
        "Я просмотрела оба списка, нашла три повторяющиеся записи и пометила нужные строки на экране. Проверь, пожалуйста, правильно ли я выбрала адрес.",
    ),
    (
        "garden",
        "playful",
        "Вот это да! Помнишь маленький росток, который мы посадили в конце зимы? Сегодня на нём распустился первый цветок.",
    ),
    (
        "choice",
        "neutral",
        "Если тебе важнее сохранить исходное расположение рисунков и подписей, сначала сделаем копию, а затем попробуем уменьшить размер фотографий.",
    ),
    (
        "plan",
        "serious",
        "Сначала сравню названия документов с теми, что указаны в письмах. Затем открою таблицу и отмечу, каких документов пока не хватает. Хочешь, я начну с отчёта за март?",
    ),
)


def ceil_quantile(values, q):
    if not values or not 0 < q <= 1:
        raise ValueError("empty sample or invalid quantile")
    return sorted(values)[math.ceil(q * len(values)) - 1]


def budget(rows, clock, factor):
    """Replay the worker's causal reserve on this exact stream of chunk sizes."""
    if (
        not rows
        or clock not in ("cpu", "wall")
        or not math.isfinite(factor)
        or factor <= 0
    ):
        raise ValueError("invalid replay")
    lead = Lead()
    first, rtf, plain, held = [], [], [], []
    for row in rows:
        stamps = [factor * x for x in row[clock]]
        samples = row["samples"]
        duration = sum(samples) * 1000 / HZ
        hint = lead.suggest(stamps[0], samples[0] * 1000 / HZ)
        trace = {
            "ms": stamps,
            "rate": HZ,
            "samples": samples,
            "finished_ms": row[clock + "_end"] * factor,
            "hint_ms": hint,
        }
        first.append(stamps[0])
        rtf.append(trace["finished_ms"] / duration)
        plain.append(measure(trace, False))
        held.append(measure(trace, True))
        lead.finish(max((b - a for a, b in itertools.pairwise(stamps)), default=0))
    return {
        "clock": clock,
        "factor": factor,
        "first_ms_p50": round(ceil_quantile(first, 0.5), 3),
        "first_ms_p95": round(ceil_quantile(first, 0.95), 3),
        "rtf_median": round(ceil_quantile(rtf, 0.5), 5),
        "rtf_p95": round(ceil_quantile(rtf, 0.95), 5),
        "raw": describe(plain),
        "held": describe(held),
    }


def reset(v, policy):
    """Choose one startup state at the very start of the turn, not per window."""
    if policy not in ("short", "buffered", "constrained"):
        raise ValueError("invalid block policy")
    v.fast_cpu = policy != "constrained"
    v.startup = 0.116 if policy == "buffered" else 0.0


def render(v, row):
    key, style, text = row
    begin = time.perf_counter_ns()
    origin = time.process_time_ns()
    blocks, wall, cpu = [], [], []
    for block in v.stream(text, style=style, rate=1.0, expression={}):
        wall.append((time.perf_counter_ns() - begin) * 1e-6)
        cpu.append((time.process_time_ns() - origin) * 1e-6)
        if block.dtype != np.int16 or block.ndim != 1 or not len(block):
            raise ValueError("invalid PCM block")
        blocks.append(block)
    wall_end = (time.perf_counter_ns() - begin) * 1e-6
    cpu_end = (time.process_time_ns() - origin) * 1e-6
    if not blocks:
        raise ValueError("no synthesized audio")
    return {
        "key": key,
        "cpu": cpu,
        "wall": wall,
        "cpu_end": cpu_end,
        "wall_end": wall_end,
        "samples": [len(x) for x in blocks],
        "first_sha256": hashlib.sha256(blocks[0].tobytes()).hexdigest(),
        "sha256": hashlib.sha256(np.concatenate(blocks).tobytes()).hexdigest(),
    }


def interrupt(v, row, prior, policy):
    """Cancel after the first real block. Replay its prefix on a fresh iterator."""
    _, style, text = row
    cut = False

    def stream():
        return v.stream(text, style=style, rate=1.0, expression={}, cancel=lambda: cut)

    first = stream()
    data = next(first)
    cut = True
    if next(first, None) is not None or next(stream(), None) is not None:
        raise ValueError("PCM after cancel")
    if hashlib.sha256(data.tobytes()).hexdigest() != prior["first_sha256"]:
        raise ValueError("non-deterministic acoustic prefix")
    cut = False
    reset(v, policy)
    restarted = stream()
    if not np.array_equal(next(restarted), data):
        raise ValueError("cancelled acoustic state leaked")
    restarted.close()


def run(base, policies, repeat, count):
    if (
        not policies
        or len(set(policies)) != len(policies)
        or not 1 <= repeat <= 32
        or not 1 <= count <= len(ROWS)
    ):
        raise ValueError("invalid repetition count or sample size")
    start = time.perf_counter_ns()
    v = DesktopVoice(base, threads=1, turn_pauses=True)
    loaded = (time.perf_counter_ns() - start) * 1e-6
    if v.identity != SOURCE or not (v.tint and v.clusters and v.diction):
        raise ValueError("expected complete, calibrated cl15")
    prompts = ROWS[:count]
    native = v.fast_cpu
    result = {
        "source": v.identity,
        "platform": platform.platform(),
        "logical_cpu_limit": cpu_budget(),
        "threads": 1,
        "native_vector": native,
        "slow_graph": v.slow_graph,
        "load_ms": loaded,
        "repeat": repeat,
        "prompts": count,
        "prompt_sha256": hashlib.sha256(json.dumps(prompts).encode()).hexdigest(),
        "results": {},
    }
    traces = {p: [] for p in policies}
    # Real first request including lazy graph initialization. Excluded from
    # warm summaries and calibrated reserve histories.
    result["cold"] = render(v, ROWS[5])
    for epoch in range(repeat):
        order = np.random.default_rng(415711 + epoch).permutation(count)
        for i, index in enumerate(order):
            shift = (i + epoch) % len(policies)
            for policy in policies[shift:] + policies[:shift]:
                reset(v, policy)
                traces[policy].append(render(v, prompts[index]))
    for policy, rows in traces.items():
        for prompt in prompts[: min(4, len(prompts))]:
            prior = next(r for r in rows if r["key"] == prompt[0])
            reset(v, policy)
            # The scheduler is keyed by elapsed time. Reset even across the
            # short prefix test so only the same boundaries are compared.
            interrupt(v, prompt, prior, policy)
        result["results"][policy] = {
            "initial_frames": acoustic_blocks(
                policy != "constrained",
                0.116 if policy == "buffered" else 0.0,
                v.slow_graph,
            )[0],
            "rows": rows,
            "cpu": budget(rows, "cpu", 1.0),
            "wall": budget(rows, "wall", 1.0),
            "hypothetical_cpu": [budget(rows, "cpu", x) for x in (2, 3, 4, 6)],
            "cancel_replay_passed": min(len(prompts), 4),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path(".local/models"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=len(ROWS))
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument(
        "--policy",
        nargs="+",
        choices=("short", "buffered", "constrained"),
        default=["short", "constrained"],
    )
    args = parser.parse_args()
    report = run(args.base, args.policy, args.repeat, args.count)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )
    for name, result in report["results"].items():
        cpu = result["cpu"]
        print(
            name,
            cpu["first_ms_p50"],
            cpu["first_ms_p95"],
            cpu["rtf_median"],
            cpu["held"]["turns_with_gaps"],
        )


if __name__ == "__main__":
    main()
