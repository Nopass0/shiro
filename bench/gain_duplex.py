"""Check every independent voice question, accepted intent and subsequent gate."""

from __future__ import annotations

import argparse
import hashlib
import json
import wave
from pathlib import Path

import numpy as np

from bench.gain_live import validate
from bench.race_report import stats

CASES = ("half-0", "half-1", "double-1", "double-0")
TEXT = ("какой цвет", "по очереди", "сколько осталось")
NUMBERS = ("шесть", "пять", "четверо", "трое", "двое", "одни", "финиш")


def normalized(t):
    return t.strip(" .!?").lower().replace("ё", "е")


def check_wav(path, expected):
    with wave.open(str(path), "rb") as stream:
        if (stream.getnchannels(), stream.getframerate(), stream.getsampwidth()) != (
            2,
            48000,
            2,
        ):
            raise ValueError("wrong fixture format")
        both = np.frombuffer(stream.readframes(stream.getnframes()), "<i2").reshape(
            -1, 2
        )
    samples = both[:, 1].reshape(-1, 3)
    if (
        not np.all(samples == samples[:, 0:1])
        or hashlib.sha256(samples[:, 0].tobytes()).hexdigest() != expected
    ):
        raise ValueError("different microphone content")
    if np.abs(both[:, 0].astype(int)).max() < 2500:
        raise ValueError("no significant response")


def questions(data, prompts):
    if [normalized(i["text"]) for i in prompts["items"]] != list(TEXT):
        raise ValueError("wrong script")
    frames = {f["ms"]: f["race"] for f in data["frames"]}
    spoken = {ms: t for ms, t in data["labels"] if t.startswith("Ши́ро")}
    heard = data["heard"]
    answer = data["audio"]["active_audio_ms"]
    mute = [t for t, v in data["audio"]["held"] if v]
    marks = [i["onset_ms"] for i in prompts["items"]] + [data["length_ms"]]
    out = []
    for i, text in enumerate(TEXT):
        lo, hi = marks[i : i + 2]
        turns = [r for r in heard if lo <= r[0] < hi]
        result = {
            "prompt": text,
            "heard_count": len(turns),
            "literal": False,
            "achieved": False,
            "separate_hold": False,
        }
        out.append(result)
        if len(turns) != 1:
            continue
        ms, words, intent, clock = turns[0]
        result.update(
            heard=words,
            literal=normalized(words) == text,
            vote=intent,
            tick=clock,
            heard_ms=ms,
        )
        state = frames.get(ms)
        if not state or state[5] != clock:
            continue
        reply = spoken.get(ms, "")
        muted = next((t for t in mute if lo <= t < hi), None)
        audible = next((t for t in answer if ms <= t < hi), None)
        result.update(
            gates=state[0],
            separate_hold=muted is not None,
            asr_after_onset_ms=int(ms - lo),
            audio_after_onset_ms=None if audible is None else int(audible - lo),
            reply=reply,
            hold_ms=None if muted is None else int(muted - lo),
            audio_after_heard_ms=None if audible is None else int(audible - ms),
        )
        if not reply or audible is None:
            continue
        if i == 0:
            colour = ("бирюзовые", "янтарные")[state[3]]
            result["achieved"] = colour in reply and (result["literal"] or intent == 0)
        elif i == 1:
            cross = next(
                (
                    f
                    for f in data["frames"]
                    if f["ms"] > ms and f["race"] and f["race"][0] > state[0]
                ),
                None,
            )
            if cross:
                result.update(
                    next_crossing_ms=cross["ms"], next_colour=cross["race"][3]
                )
                result["achieved"] = bool(
                    intent == 7
                    and state[4]
                    and "чередова" in reply
                    and cross["race"][3] != state[3]
                )
        else:
            result["achieved"] = NUMBERS[state[0]] in reply and (
                result["literal"] or intent == 1
            )
    return out


def episode(path, spec):
    raw = (path / "result.json").read_bytes()
    data = json.loads(raw)
    marks = json.loads(spec.read_bytes())
    if data["scenario"] != "race" or data["scenario"] != marks["scenario"]:
        raise ValueError("scenario")
    check_wav(path / "session.wav", marks["hash"])
    report = validate(data)
    previous = path / "summary.json"
    if previous.exists():
        seen = json.loads(previous.read_bytes())
        if {k: v for k, v in seen.items() if k != "video"} != report:
            raise ValueError("stale report")
        report["video"] = seen["video"]
        report["h264_sha256"] = hashlib.sha256(
            (path / "review.mp4").read_bytes()
        ).hexdigest()
    probes = questions(data, marks)
    moves = np.array(data["moves"])
    if len(moves) != data["scores"][0] or report["fresh"] != data["scores"][1]:
        raise ValueError("sample count")
    arrival = np.cumsum(moves[:, 3])
    shift = report["onset_index"]
    offset = report["lock_ms"]
    lock_wall_ms = None
    if offset is not None:
        lock_wall_ms = round(float(arrival[shift + offset // 50] - arrival[shift]), 3)
    report.update(
        lock_tick_interval_ms=lock_wall_ms,
        tick_span_ms=round(float(arrival[-1]), 3),
        tick_interval_above_50_ms=int((moves[1:, 3] > 50).sum()),
        interval_above_75_ms=int((moves[1:, 3] > 75).sum()),
        input_duration_ms=data["length_ms"],
        end_seen_ms=next(
            (f["ms"] for f in data["frames"] if f["state"] in {"success", "failure"}),
            None,
        ),
        trace_sha256=hashlib.sha256(raw).hexdigest(),
        near_sha256=marks["hash"],
        output_voice_sha256=data["speaker"]["identity"],
        speaker=marks["speaker"],
        prompts=probes,
        literal_count=sum(x["literal"] for x in probes),
        achieved_count=sum(x["achieved"] for x in probes),
        full_turns=sum(x["achieved"] and x["separate_hold"] for x in probes),
        callback_count=len(data["audio"]["callback_cost_ms"]),
        callbacks_over_8ms=data["audio"]["late_callbacks"],
        warning=data["warning"],
        cpu_limit=data["speaker"]["processor_limit"],
        voice_threads=data["speaker"]["voice_threads"],
        asr_threads=data["speaker"]["asr_threads"],
        echo=data["audio"]["echo_coefficient"],
        first_audio_ms=data["audio"]["active_audio_ms"][0],
        steps_over_50ms=int((moves[:, 2] > 50).sum()),
        fresh_step_ms=stats(moves[moves[:, 0] == 1, 2]),
        fresh_activation_ms=stats(moves[moves[:, 0] == 1, 1]),
        replay_count=len(moves) - int(moves[:, 0].sum()),
    )
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--linux", action="store_true")
    args = ap.parse_args()
    if args.linux:
        runs = {
            name: episode(args.folder / source, Path("runs/race-audio/race.json"))
            for name, source in (("debug", "race-dev"), ("optimized", "race-opt-linux"))
        }
    else:
        dirs = {k: args.folder / ("optics-" + k) for k in CASES}
        runs = {k: episode(folder, folder / "input.json") for k, folder in dirs.items()}
        for name, r in runs.items():
            if name != r["mode"] + "-" + str(int(r["adaptive"])) or r["delay_ms"] != 0:
                raise ValueError("protocol")
    if len({r["near_sha256"] for r in runs.values()}) != 1:
        raise ValueError("unpaired prompts")
    with args.output.open("x", encoding="utf8", newline="\n") as f:
        f.write(json.dumps(runs, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    for key, r in runs.items():
        print(
            key,
            r["gates"],
            r["state"],
            r["achieved_count"],
            r["literal_count"],
            r["fresh_step_ms"],
        )


if __name__ == "__main__":
    main()
