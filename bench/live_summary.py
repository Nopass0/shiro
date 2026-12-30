"""Reduce synthetic conversation replays to per-session timings and process peaks."""

from __future__ import annotations

import argparse
import hashlib
import json
import wave
from pathlib import Path

import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assistant_turns(result):
    # Only the last question must be completed. Barge-in can arrive
    # while the previous answer exists in the audio queue alone.
    lines, answers = result["lines"], result["answers"]
    shape = tuple(p["user"] for p in lines)
    if result["case"] == "interrupt":
        if shape == (True, True, False) and len(answers) == 1:
            return [(lines[0], None, None), (lines[1], lines[2], answers[0])]
        expected = (True, False, True, False)
    else:
        expected = (True, False)
    if shape != expected or len(answers) * 2 != len(lines):
        raise ValueError("missing expected reply")
    return list(zip(lines[::2], lines[1::2], answers, strict=True))


def summarize(folder):
    data, result, profile = [
        json.loads((folder / f"{name}.json").read_text("utf8"))
        for name in ("input", "result", "processes")
    ]
    cb = result["callbacks"]
    follow = cb.get("second_packet_ms")
    if data["scenario"] != result["case"] or profile["returncode"] != 0:
        raise ValueError("bad replay")
    if len(data["items"]) != (2 if follow else 1):
        raise ValueError("missing or unexpected replay")
    # The microphone harness writes a stereo WAV. The two channels are
    # model audio and the injected microphone signal, not a prerecorded mix.
    with wave.open(str(folder / "session.wav"), "rb") as file:
        if file.getnchannels() != 2 or file.getsampwidth() != 2:
            raise ValueError("invalid channels")
        hz = file.getframerate()
        x = np.frombuffer(file.readframes(file.getnframes()), "<i2").reshape(-1, 2)
    replies = []
    turns = assistant_turns(result)
    if len(turns) != len(data["items"]):
        raise ValueError("inconsistent turn count")
    for i, item in enumerate(data["items"]):
        start = follow if i else item["t_ms"]
        end = start + item["len_ms"]
        onset = start + item["onset_ms"] - item["t_ms"]
        first = next((v for v in cb["active_audio_ms"] if v >= onset), None)
        hold = next((v for v, muted in cb["held"] if muted and v >= onset), None)
        # Also measure from the last non-silent 10 ms window. Duration
        # metadata alone includes the speech synthesizer's trailing silence.
        begin = round(hz * start / 1000)
        speech = x[begin : begin + round(hz * item["len_ms"] / 1000), 1].astype(
            np.float64
        )
        n = hz // 100
        power = np.square(speech[: len(speech) // n * n].reshape(-1, n)).mean(1)
        active = np.flatnonzero(power >= max(80**2, power.max() * 0.006))
        if not len(active):
            raise ValueError("empty speech")
        offset = start + int(active[-1] + 1) * 10
        user, response, answer = turns[i]
        if response is None and (first is None or follow is None or first >= follow):
            raise ValueError("first reply was not audible before interruption")
        replies.append(
            {
                "prompt": item["text"],
                "transcript": user["text"],
                "text": response["text"] if response else None,
                "info": response["info"] if response else None,
                "answer": answer,
                "interrupted_before_final_text": response is None,
                "t_ms": start,
                "onset_ms": onset,
                "last_active_frame_ms": offset,
                "end_ms": end,
                "playback_ms": first,
                "latency_including_tail_ms": first - offset
                if first is not None
                else None,
                "latency_from_packet_end_ms": round(first - end, 1)
                if first is not None
                else None,
                "hold_from_onset_ms": hold - onset if hold is not None else None,
            }
        )
    peaks = profile["peak_by_counter"]
    return {
        "scenario": data["scenario"],
        "platform": profile["platform"],
        "affinity": profile["affinity"],
        "frames": profile["frames"],
        "sample_delay_s": profile["sample_delay"],
        "samples": len(profile["samples"]),
        "input_sha256": data["hash"],
        "sha256": {
            k: digest(folder / k)
            for k in ("processes.json", "result.json", "session.wav")
        },
        "peak_mib": {
            k: round(peaks[k] / 1048576, 2)
            for k in ("rss_sum", "private_committed_win", "children_rss")
            if peaks[k]
        },
        "peak_processes": peaks["processes"],
        "peak_late_ms": cb["peak_late_ms"],
        "late_callbacks": cb["late_callbacks"],
        "p99_callback_cost_ms": round(
            float(np.percentile(cb["callback_cost_ms"], 99)), 3
        ),
        "cold_ms": result["cold_ms"],
        "warmup_ms": result["warmup_ms"],
        "total_ms": result["total_ms"],
        "replies": replies,
    }


def report(root):
    files = sorted(root.glob("*/processes.json"))
    if not files:
        raise ValueError("no replays")
    return [summarize(p.parent) for p in files]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--label", required=True)
    args = parser.parse_args()
    runs = report(args.folder)
    args.out.write_text(
        json.dumps(
            {"environment": args.label, "runs": runs}, ensure_ascii=False, indent=2
        )
        + "\n",
        "utf8",
    )
    for r in runs:
        print(
            r["scenario"],
            r["peak_mib"]["rss_sum"],
            r["late_callbacks"],
            r["peak_late_ms"],
            [
                (
                    p["latency_from_packet_end_ms"],
                    p["latency_including_tail_ms"],
                    p["hold_from_onset_ms"],
                )
                for p in r["replies"]
            ],
        )
