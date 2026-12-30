"""Summarize per-tick CPU and speech measurements without saving transcripts."""

import argparse
import csv
import json
import wave
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def quant(values):
    if not len(values):
        return None
    return {
        str(q): round(float(np.percentile(values, q)), 3) for q in (50, 95, 99, 100)
    }


def series(path):
    groups = defaultdict(list)
    with path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (row["view"], row["commands"], row["rate"])
            groups[key].append(row)
    expected = {1281501 + 6 * i for i in range(100)}
    assert len(groups) == 16
    report = []
    for key, rows in sorted(groups.items()):
        assert len(rows) == 100 and {int(r["seed"]) for r in rows} == expected
        total = {
            c: sum(int(r[c]) for r in rows)
            for c in (
                "hits",
                "errors",
                "jumps",
                "mixed",
                "turn_move",
                "forward",
                "ticks",
                "frames",
                "stale",
                "changed",
                "request_count",
                "applied",
            )
        }
        assert total["stale"] == 0 and total["applied"] <= total["request_count"]
        states = Counter(r["state"] for r in rows)
        report.append(
            {
                "varied": key[0] == "true",
                "commands": key[1] == "true",
                "rate": key[2],
                "states": dict(states),
                "total": total,
                "completed_ticks": quant(
                    [int(r["ticks"]) for r in rows if r["state"] == "Done"]
                ),
                "max_delay_ticks": max(int(r["peak"]) for r in rows),
            }
        )
    return report


def audio(folder, *, overlaps=None):
    data = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    inp = folder / "input.json"
    if not inp.exists():
        inp = folder.with_suffix(".json")
    cues = json.loads(inp.read_text("utf-8"))
    assert data["scenario"] == cues["scenario"]
    with wave.open(str(folder / "session.wav"), "rb") as wav:
        assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (
            48000,
            2,
            2,
        )
        samples = np.frombuffer(wav.readframes(wav.getnframes()), "<i2").reshape(-1, 2)
        assert len(samples) == 48 * data["length_ms"]
    voice = samples[:, 0]
    loud = (np.abs(voice.astype(np.int32)) > 262).astype(np.int32)
    loud = np.pad(np.cumsum(loud), (1, 0))
    physical = data["audio"]["callback_late_ms"]
    assert len(physical) == len(samples) // 384

    def sample_clock(ms):
        # Some hosts issue a string of late callbacks. Count only replies
        # with actual callback starts within one 8 ms quantum of this tick.
        wall = np.arange(len(physical)) * 8 + np.asarray(physical)
        ix = np.flatnonzero(np.abs(wall - ms) <= 8)
        return any(loud[(i + 1) * 384] - loud[i * 384] >= 8 for i in ix)

    frames = [dict(zip(data["columns"], r, strict=True)) for r in data["motion"]]
    assert frames and all(r["tick"] == i + 1 for i, r in enumerate(frames))
    assert all(
        not r["keys"] and not r["yaw"] and not r["pitch"]
        for r in frames
        if not r["fresh"]
    )
    played = [r for r in frames if sample_clock(r["ready_ms"])]
    moving = [r for r in played if r["keys"] & 1 and abs(r["yaw"]) >= 0.6]
    if overlaps is not None:
        overlaps.extend((r["ready_ms"], bool(r["keys"] & 16)) for r in moving)
    summary = {
        **data["summary"],
        "audio_warning": bool(data.get("warning")),
        "worker_threads": {
            k: v
            for k, v in data.get("speaker", {}).items()
            if k in {"processor_limit", "asr_threads", "voice_threads"}
        },
        "cold_ms": round(data.get("cold_ms", 0), 2),
        "audible_motor_ticks": len(played),
        "confirmed_forward_turn": len(moving),
        "confirmed_takeoff_turn": sum(bool(r["keys"] & 16) for r in moving),
        "max_ui_draw_ms": quant([r[1] for r in data["screen"]]),
        "callback_late_ms": quant(physical),
        "callback_cpu_wall_ms": quant(data["audio"]["callback_cost_ms"]),
        "motor_delta_ms": quant(np.diff([r["ready_ms"] for r in frames])),
        "fresh_delta_ms": quant(np.diff([r["ready_ms"] for r in frames if r["fresh"]])),
        "motor_wall_us": quant([r["cycle_us"] for r in frames]),
        "choice_wall_us": quant([r["last_choice_us"] for r in frames if r["fresh"]]),
        "last_hits": frames[-1]["hits"],
        "last_errors": frames[-1]["mistakes"],
        "jumps": frames[-1]["jumps"],
        "changes": frames[-1]["goal_changes"],
        "turns": [],
    }
    cues = cues["items"]
    for k, cue in enumerate(cues):
        after = cue["onset_ms"]
        before = cues[k + 1]["onset_ms"] if k + 1 < len(cues) else data["length_ms"]
        heard = [r for r in data["heard"] if after <= r[0] < before]
        first = heard[0] if heard else None
        row = {
            "n": k,
            "start_ms": round(after, 2),
            "offset_ms": round(cue["offset_ms"], 2),
            "votes": [r[3] for r in heard],
        }
        if first:
            row["heard_from_offset_ms"] = round(first[1] - cue["offset_ms"], 1)
            apply = next(
                (
                    r
                    for r in frames
                    if first[0] <= r["ready_ms"] < before
                    and r["applied"]
                    and r["tick"] == r["applied"][0]
                ),
                None,
            )
            if apply:
                row["apply_from_offset_ms"] = round(
                    apply["ready_ms"] - cue["offset_ms"], 1
                )
                row["apply_goal"] = apply["applied"][1]
            # Bound by the next utterance. Use callback render index and
            # recorded dispatch lateness, rather than TTS generation time.
            first_out = next(
                (
                    int(j)
                    for j in data["audio"]["active_audio_ms"]
                    if first[0] <= j < before
                ),
                None,
            )
            if first_out is not None:
                row["reply_from_offset_ms"] = round(
                    first_out + physical[first_out // 8] - cue["offset_ms"], 1
                )
        summary["turns"].append(row)
    stop = cues[-1]
    summary["stopped_before_request"] = (
        summary["halted_ms"] is not None and summary["halted_ms"] < stop["onset_ms"]
    )
    if (
        summary["halted_ms"] is not None
        and not summary["stopped_before_request"]
        and summary.get("cancel_seen_ms") is not None
        and not summary["audio_warning"]
    ):
        summary["stop_from_onset_ms"] = round(
            summary["halted_ms"] - stop["onset_ms"], 1
        )
        summary["stop_from_offset_ms"] = round(
            summary["halted_ms"] - stop["offset_ms"], 1
        )
        summary["last_motion_from_stop_ms"] = round(
            frames[-1]["ready_ms"] - stop["onset_ms"], 1
        )
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("path", type=Path)
    ap.add_argument("out", type=Path)
    ns = ap.parse_args()
    result = (
        series(ns.path)
        if ns.path.is_file()
        else {
            p.name: audio(p)
            for p in sorted(ns.path.iterdir())
            if (p / "result.json").exists()
        }
    )
    if not result:
        raise SystemExit("No results")
    ns.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", "utf-8")
