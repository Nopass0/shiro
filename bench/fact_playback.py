"""Inspect timings in the real two-worker memory UI replay without assuming success."""

from __future__ import annotations

import argparse
import hashlib
import json
import wave
from pathlib import Path

import numpy as np


def summarize(folder: Path, source=None):
    log = folder / "result.json"
    session = folder / "session.wav"
    result = json.loads(log.read_bytes())
    details = json.loads((source or folder / "input.json").read_bytes())
    case = result["case"]
    scenarios = {
        "voiceart": ("drawing", ("open", "easier", "other")),
        "voicepitch": ("speech", ("open", "doubt", "why")),
        "voicework": ("work", ("open", "listen", "thanks")),
    }
    assert case in (*scenarios, "recalltime", "recallmove", "recallpet")
    assert details["scenario"] == case
    with wave.open(str(session)) as w:
        assert (
            w.getsampwidth() == 2
            and w.getframerate() == 48000
            and w.getnchannels() == 2
        )
        audio = (
            np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
            .reshape(-1, 2)
            .astype(np.int32)
        )
    cb = result["callbacks"]
    start = cb["second_packet_ms"]
    assert start and len(audio) % 384 == 0
    answer = audio[:, 0]
    voice = audio[:, 1]
    last_t = int(len(audio) / 48)

    def onset(track, begin, end, threshold):
        indices = np.flatnonzero(
            np.abs(track[round(begin * 48) : round(end * 48)]) >= threshold
        )
        if not len(indices):
            return None, None
        return (round(begin + indices[0] / 48, 2), round(begin + indices[-1] / 48, 2))

    expected = details["items"]
    final = start + expected[2]["t_ms"] - expected[1]["t_ms"]
    before = 0.0
    replies = []
    refs = []
    for line in result["lines"]:
        (refs if line["user"] else replies).append(line["text"])
    turns = []
    for i, (begin, end) in enumerate([(0, start), (start, final), (final, last_t)]):
        user, finish = onset(voice, begin, end, 450)
        event = result["answers"][i] if len(result["answers"]) > i else {}
        play, last = onset(answer, finish or end, end, 263)
        if finish and play and finish < before:
            raise ValueError("invalid interval")
        before = end
        turns.append(
            {
                "expected_input": expected[i]["text"],
                "heard": refs[i] if len(refs) > i else "",
                "response": replies[i] if len(replies) > i else "",
                "intent": event.get("op"),
                "source": event.get("from"),
                "prepared": event.get("ms"),
                "model_ms": event.get("model_ms"),
                "onset": user,
                "last_voice_ms": finish,
                "reply_start": play,
                "last_reply_ms": last,
                "last_voice_to_sound": round(play - finish, 2)
                if play and finish
                else None,
            }
        )
        if case in scenarios:
            turns[-1].update(
                topic=event.get("topic"),
                move=event.get("transition"),
                tokens=event.get("plan"),
                style=event.get("style"),
                delivery=(event.get("expression") or {}).get("delivery"),
            )
    holds = [(t, m) for t, m in cb["held"] if start <= t < final]
    mute = next((t for t, m in holds if m), None)
    free = next((t for t, m in holds if not m and mute and t > mute), None)
    second = turns[1]["onset"]
    early = next(
        (
            t
            for t, on in cb.get("dips", [])
            if on and second is not None and second <= t < (mute or final)
        ),
        None,
    )
    before_hold = onset(answer, start - 80, mute or start, 267)[1]
    during = onset(answer, mute or start, free or start, 2)[0]
    overlap = bool(before_hold and second and before_hold > second)
    target = {
        "recalltime": ("восемь", 2),
        "recallmove": ("шесть", 2),
        "recallpet": ("барсик", 1),
    }.get(case)
    correct = bool(
        target is not None
        and len(result["answers"]) == 3
        and len(refs) == len(replies) == 3
        and all(
            x.get("source") == "episode"
            and x.get("route") == "chat"
            and x.get("status") == "done"
            for x in result["answers"]
        )
        and turns[-1]["intent"] == "read"
        and turns[-1]["source"] == target[1]
        and target[0] in turns[-1]["response"].lower()
        and all(t["reply_start"] is not None for t in turns)
    )
    if case in scenarios:
        topic, moves = scenarios[case]
        correct = (
            len(result["answers"]) == 3
            and len(refs) == len(replies) == 3
            and all(
                entry.get("source") == "dialogue"
                and entry.get("route") == "chat"
                and entry.get("status") == "done"
                and entry.get("topic") == topic
                and entry.get("transition") == move
                and len(entry.get("plan") or []) == 5
                and turn["reply_start"] is not None
                for entry, turn, move in zip(
                    result["answers"], turns, moves, strict=True
                )
            )
        )
    process = folder / "processes.json"
    memory = {}
    if process.is_file():
        rec = json.loads(process.read_bytes())
        memory = {
            k: rec[k]
            for k in ["platform", "cpu", "affinity", "peak_by_counter", "returncode"]
        }
    return {
        "scenario": case,
        "voice": details["speaker"],
        "input_is_generated": True,
        "near_end_sha256": details.get("hash"),
        "session_sha256": hashlib.sha256(session.read_bytes()).hexdigest(),
        "log_sha256": hashlib.sha256(log.read_bytes()).hexdigest(),
        "cold_ms": result["cold_ms"],
        "turns": turns,
        "overlap": overlap,
        "hold_after_user_ms": round(mute - second, 2) if second and mute else None,
        "last_render_ms": before_hold,
        "held_silent": bool(mute and free and during is None),
        "held_range": [mute, free],
        "dip_ms": round(early - second, 2)
        if early is not None and second is not None
        else None,
        "first_attenuation_or_hold_ms": round(
            (early if early is not None else mute) - second, 2
        )
        if second is not None and (early is not None or mute is not None)
        else None,
        "native_hints": cb.get("native_hints"),
        "max_audio_backlog": cb.get("max_backlog"),
        "echo_coefficient": cb["echo_coefficient"],
        "late_callbacks": cb["late_callbacks"],
        "peak_late_ms": cb["peak_late_ms"],
        "process": memory,
        "lost": result.get("lost"),
        "warning": result.get("warning"),
        "verified_answer": correct,
        "verified_session": bool(
            correct
            and memory
            and memory.get("returncode") == 0
            and not result.get("warning")
            and not any((result.get("lost") or {}).values())
            and overlap
            and mute
            and free
            and during is None
        ),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folders", type=Path, nargs="+")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    results = [summarize(p) for p in a.folders]
    a.out.write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    for r in results:
        print(
            r["scenario"],
            r["voice"],
            r["verified_answer"],
            r["overlap"],
            r["hold_after_user_ms"],
            [t["last_voice_to_sound"] for t in r["turns"]],
        )


if __name__ == "__main__":
    main()
