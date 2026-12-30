"""Повторное получение решений из контрольных кадров без исполняемых файлов."""

from __future__ import annotations

import io
import json
import wave
from dataclasses import asdict

from . import papers
from .command import Halt, check, parse
from .narrate import WORDS
from .native import TERMS as NATIVE
from .native import Reviewer, read_card
from .policy import Controller
from .portal import TERMS, Search
from .session import SOURCE, VOCAL, check_outcome, plans
from .vision import Reader, unpack
from .voice import samples


def image(path, step, name):
    check(step["frame"] == name, "wrong_frame")
    raw = papers.local(path, name)
    check(papers.sha(raw) == step["sha256"], "sha256")
    return unpack(raw)


def at(points):
    return [list(pair) for pair in points]


def browser(folder, trial, trace, vision, policy):
    actor = Search(policy, trial.target)
    frames = trace["web"]
    check(2 <= len(frames) <= 52, "frame_count")
    for idx, row in enumerate(frames):
        frame = image(folder, row, f"edge-{idx:02}.png")
        cells = vision.scan(frame, TERMS)
        try:
            op, score, point, state = actor.choose(cells)
        except Halt as exc:
            check(
                str(exc) == row["reason"] == trace["end"]
                and row["action"] == "stop"
                and idx == len(frames) - 1,
                "refusal",
            )
            return
        check(
            op == row["action"]
            and (list(point) if point else None) == row["point"]
            and state == row["state"]
            and abs(score - row["confidence"]) < 1e-3,
            "wrong_click",
        )
        check((op == "fetch") == (idx == len(frames) - 1), "browser_end")


def work(folder, trial, trace, vision, policy):
    books = papers.originals(folder / SOURCE, trace["input"])
    table = papers.read_input(books, papers.fetch(books, trial.target), trial.target)
    agent = Reviewer(policy, table)
    mark = prev = None
    frames = trace["native"]
    check(1 <= len(frames) <= 24 * 7, "native_count")
    for idx, row in enumerate(frames):
        frame = image(folder, row, f"win-{idx:03}.png")
        if prev is not None:
            check(row["role"] == "drag", "no_drag")
            # Кадр середины траектории действительно должен отличаться.
            check(prev != row["sha256"], "stale_drag")
            prev = None
            continue
        check(row["role"] == "observe", "role")
        cells = vision.scan(frame, NATIVE, native=True)
        try:
            card = read_card(cells)
            if card is not None:
                check(
                    [card.number, card.book, card.declared, card.choice]
                    == [row["number"], row["expected"], row["actual"], row["placed"]],
                    "numbers",
                )
                if mark is None:
                    check(
                        row["action"] == "mark" and row["points"] == at(card.anchors()),
                        "marks",
                    )
                    mark = card
                    continue
                check(
                    (card.number, card.book, card.declared)
                    == (mark.number, mark.book, mark.declared),
                    "changed",
                )
            cancelled = trial.fault == "abort" and any(
                s["role"] == "drag" for s in frames[:idx]
            )
            op, score, points, state, event = agent.decide(card, cancelled=cancelled)
        except Halt as exc:
            check(
                str(exc) == trace["end"]
                and idx == len(frames) - 1
                and row.get("action", "stop") == "stop",
                "late_action",
            )
            return
        check(
            row["action"] == op
            and abs(row["score"] - score) <= 0.001
            and row["points"] == at(points)
            and row["state"] == asdict(state)
            and row.get("correction") == event,
            "movement",
        )
        if op == "next":
            mark = None
        elif op == "finish":
            check(
                idx == len(frames) - 1 and trace["end"] in ("ok", "occupied"), "finish"
            )
        else:
            prev = row["sha256"]
    check(frames[-1].get("action") == "finish", "unfinished")


def audio(folder, trace):
    for idx, item in enumerate(trace.get("feedback", []), 1):
        mode, text = WORDS[item["event"]]
        check(item["text"] == text and item["mode"] == mode, "line")
        check(
            0
            <= item["at_ms"]
            <= item["begin_ms"]
            <= item["end_ms"]
            <= trace["elapsed_ms"],
            "timing",
        )
        check(
            item["chunks"]
            and item["begin_ms"]
            <= item["chunks"][0][0]
            <= item["chunks"][-1][0]
            <= item["end_ms"],
            "chunk_timing",
        )
        n = sum(pair[1] for pair in item["chunks"])
        if item["source"] == "cl15-live":
            name = f"say-{idx}-{item['event']}.wav"
            raw = papers.local(folder, name)
            check(
                name == item["file"] and papers.sha(raw) == item["sha256"], "voice_file"
            )
            with wave.open(io.BytesIO(raw), "rb") as f:
                check(f.getparams()[:4] == (1, 2, 24000, n) and n > 1000, "live_voice")
        else:
            from .voice import FIXTURES

            check(
                item["source"] == "cl15-fixture"
                and n == len(samples(item["event"]))
                and item["file"] == item["event"] + ".wav"
                and item["sha256"] == papers.sha(papers.local(FIXTURES, item["file"])),
                "feedback_file",
            )


def single(folder, trial, seed, t, policy):
    check(t["trial"] == asdict(trial) and t["seed"] == seed and t["ok"], "trial")
    check_outcome(folder, trial, seed, t)
    if trial.prompt in VOCAL:
        voice = t["voice"]
        check(
            voice["file"] == trial.prompt + ".wav"
            and round(len(samples(trial.prompt)) / 16000, 3) == voice["seconds"],
            "speech_file",
        )
        instruction = " ".join(voice["heard"])
    else:
        check("voice" not in t, "wrong_type")
        instruction = trial.prompt
    try:
        goal = parse(instruction)
    except Halt as exc:
        check(trial.target is None and str(exc) == t["end"] == "request", "request")
        return
    check(goal == trial.target, "instruction")
    vision = Reader()
    browser(folder, trial, t, vision, policy)
    if "native" in t:
        work(folder, trial, t, vision, policy)
    audio(folder, t)


def replay(out):
    from .summary import metrics

    report = json.loads(papers.local(out, "report.json"))
    policy = Controller()
    rows = []
    cases = plans(report["seed"], report["fresh"], report["limit"])
    check(cases and len(cases) == report["metrics"]["sessions"], "case_count")
    for i, (trial, seed) in enumerate(cases):
        folder = out / f"task-{i:02}"
        t = json.loads(papers.local(folder, "trace.json"))
        single(folder, trial, seed, t, policy)
        rows.append(t)
        print(i, trial.fault, t["end"], "проверено", flush=True)
    check(metrics(rows) == report["metrics"], "summary")
    return report["metrics"]
