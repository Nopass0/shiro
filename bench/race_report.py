"""Separate speech, motor and egui latency from a Rust race trace.

Counts callbacks and UI refreshes on their respective clocks. Only the first
near-end gate after each onset is paired. A stop has no outgoing response.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def stats(x):
    if not len(x):
        return None
    p = np.percentile(x, [50, 95, 99, 100]).round(4)
    return dict(zip(("p50", "p95", "p99", "max"), p.tolist(), strict=True))


def summary(path, spec, with_words=True):
    rec = json.loads(path.read_text(encoding="utf-8"))
    prompts = json.loads(spec.read_text(encoding="utf-8"))
    assert rec["scenario"] == prompts["scenario"]
    audio = rec["audio"]
    frame = rec["frames"]
    voice = rec["speaker"]
    input_t = [r["onset_ms"] for r in prompts["items"]]
    active = [t for t, v in audio["held"] if v]
    logical = rec["scores"][0]
    fresh = rec["scores"][1]
    moves = np.array(rec["moves"])
    assert len(moves) == logical
    assert fresh == moves[:, 0].sum()
    # The fourth column is measured within the physics step, before any
    # mailbox delivery, and is independent of UI and callback sampling.
    intervals = moves[1:, 3] if moves.shape[1] == 4 else None
    wall = np.array([r["ms"] for r in frame], np.int32)
    times = np.diff(wall)
    assert not (times < 0).any()
    game = np.array([r["stats"][0] for r in frame], np.int32)
    # Dates of count increments are quantized to one egui sample. Two
    # catch-up steps on one repaint produce a single interval here.
    ix = np.r_[0, np.flatnonzero(np.diff(game) > 0) + 1]
    gaps = np.diff(wall[ix])
    mute = []
    contexts = []
    for i, at in enumerate(input_t):
        label = prompts["items"][i]["text"]
        until = input_t[i + 1] if i + 1 < len(input_t) else rec["length_ms"]
        occupied = [t for t in active if at <= t < until]
        muted = occupied[0] if occupied else None
        heard = next((e for e in rec["heard"] if at <= e[0] < until), None)
        speaker = next(
            (t for t in audio["active_audio_ms"] if heard and heard[0] <= t < until),
            None,
        )
        if label != "10.pcm":
            mute.append(
                {
                    "signal": label,
                    "onset_ms": at,
                    "mute_ms": muted - at if muted is not None else None,
                    "asr_ms": heard[0] - at if heard else None,
                    "heard": heard[1] if heard else None,
                    "vote": heard[2] if heard else None,
                    "reply_from_asr_ms": speaker - heard[0]
                    if speaker is not None
                    else None,
                    "before_stop_ms": next(
                        (
                            r["ms"] - at
                            for r in frame
                            if at <= r["ms"] < until and r["state"] == "paused"
                        ),
                        None,
                    )
                    if label == "00.pcm"
                    else None,
                }
            )
    for row in frame:
        if not contexts or contexts[-1][1] != row["activity"]:
            contexts.append([row["ms"], row["activity"], row["tone"]])
    after = [r for r in frame if r["state"] == "paused" and r["stats"][4] != 0]
    if after:
        raise ValueError("input remained active after stop")
    return {
        "scenario": rec["scenario"],
        "trace": hashlib.sha256(path.read_bytes()).hexdigest(),
        "input_pcm": prompts["hash"],
        "voice": voice["identity"],
        "cpus": voice.get("processor_limit"),
        "voice_threads": voice.get("voice_threads"),
        "asr_threads": voice.get("asr_threads"),
        "duration_ms": rec["length_ms"],
        "echo": audio["echo_coefficient"],
        "init_ms": rec["cold_ms"],
        "steps": logical,
        "refresh": fresh,
        "moving_turns": rec["scores"][2],
        "jumps_with_turn": rec["scores"][3],
        "gates": rec["last"][0],
        "contacts": rec["last"][2],
        "final": frame[-1]["state"],
        "engine": stats(moves[:, 1]),
        "with_render": stats(moves[:, 2]),
        "observed": stats(moves[moves[:, 0] == 1, 1]),
        "cached": stats(moves[moves[:, 0] == 0, 1]),
        "egui_ms": stats([r["draw_ms"] for r in frame]),
        "egui_gap_ms": stats(times),
        "move_update_gap_ms": stats(gaps),
        "threaded": rec.get("parallel", False),
        "stalls_ms": rec.get("stalls_ms", []),
        "step_interval_ms": stats(intervals) if intervals is not None else None,
        "step_gap_over_75ms": int((intervals > 75).sum())
        if intervals is not None
        else None,
        "step_gap_under_25ms": int((intervals < 25).sum())
        if intervals is not None
        else None,
        "step_backlog": int(np.sum(np.maximum(np.diff(game) - 1, 0))),
        "over_50ms": int((moves[:, 2] > 50).sum()),
        "over_100ms_gap": int((gaps > 100).sum()),
        "callbacks": len(audio["callback_cost_ms"]),
        "callbacks_late_8ms": audio["late_callbacks"],
        "callback_elapsed": stats(audio["callback_cost_ms"]),
        "callback_delay": stats(audio["callback_late_ms"]),
        "first_sound_ms": audio["active_audio_ms"][0]
        if audio["active_audio_ms"]
        else None,
        "mutes": mute,
        "events": contexts,
        "warning": rec["warning"],
        "replies": [s for s, user in rec["messages"] if not user]
        if with_words
        else None,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--prefix", default="")
    p.add_argument("--inputs", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--env", required=True)
    p.add_argument("--omit-replies", action="store_true")
    p.add_argument("--scenarios", nargs="+", default=["race", "stop", "ears", "talk"])
    a = p.parse_args()
    runs = []
    for name in a.scenarios:
        source = a.root / (a.prefix + name)
        spec = (
            source / "input.json" if a.inputs is None else a.inputs / (name + ".json")
        )
        row = summary(source / "result.json", spec, not a.omit_replies)
        runs.append(row)
        print(
            name,
            row["gates"],
            row["steps"],
            row["refresh"],
            "step",
            row["with_render"],
            "callback",
            row["callback_elapsed"],
            "late",
            row["callbacks_late_8ms"],
            "stop",
            row["mutes"][-1]["before_stop_ms"],
        )
    a.out.write_text(
        json.dumps(
            {"environment": a.env, "runs": runs},
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
