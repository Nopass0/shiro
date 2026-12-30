"""Summarize a saved Lite microphone test and validate the playback channel."""

from __future__ import annotations

import argparse
import hashlib
import json
import wave
from pathlib import Path

import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def active(samples, threshold):
    idx = np.where(np.abs(samples.astype(np.int32)) >= threshold)[0]
    if not len(idx):
        raise ValueError("missing signal")
    return int(idx[0])


def outcome(path):
    raw = path / "session.wav"
    f = path / "result.json"
    r = json.loads(f.read_text("utf8"))
    cb = r["callbacks"]
    with wave.open(str(raw)) as src:
        if (
            src.getnchannels() != 2
            or src.getframerate() != 48000
            or src.getsampwidth() != 2
        ):
            raise ValueError("expected stereo PCM16 at 48 kHz")
        samples = np.frombuffer(src.readframes(src.getnframes()), "<i2").reshape(-1, 2)
    chunk = cb["second_packet_ms"]
    if not 1000 < chunk < 10000:
        raise ValueError("the first response did not trigger the second question")
    # Use absolute PCM thresholds for comparability across calls. This is
    # a measurement definition, independent of the app's acoustic gate.
    onset = chunk + active(samples[chunk * 48 :, 1], 450) / 48
    held = next(t for t, mute in cb["held"] if t >= chunk and mute)
    resume = next(t for t, mute in cb["held"] if t > held and not mute)
    if held < onset or np.any(samples[held * 48 : resume * 48, 0]):
        raise ValueError("held playback channel not silent")
    edits = []
    prior = None
    for event in r["events"]:
        state = event["state"]
        doc = state["reader"]
        if state["warning"] or not doc["enabled"]:
            raise ValueError("unexpected failure")
        action = (doc["query"], doc["quote"], doc["choices"])
        if action != prior:
            edits.append(
                {
                    "ms": event["ms"],
                    "query": action[0],
                    "quote": action[1],
                    "options": action[2],
                }
            )
            prior = action
    expected = (
        ["84 390 рублей"]
        if path.name == "clarify"
        else ["84 300 рублей", "52 410 рублей"]
    )
    if [e["quote"] for e in edits if e["quote"]] != expected or r["quotes"] != expected:
        raise ValueError("missing verified quote")
    answer = resume + active(samples[resume * 48 :, 0], 263) / 48
    return {
        "session_wav_sha256": digest(raw),
        "state_sha256": digest(f),
        "speaker": r["speaker"],
        "synthetic": True,
        "echo": cb["echo_coefficient"],
        "workers_start_ms": r["cold_ms"],
        "input_text": r["heard"],
        "quotes": r["quotes"],
        "events": edits,
        "first_output_ms": cb["active_audio_ms"][0],
        "second_packet_ms": chunk,
        "onset_at_450_ms": round(onset, 2),
        "muted_ms": held,
        "response_to_interruption_ms": round(held - onset, 2),
        "unmuted_ms": resume,
        "next_sound_at_263_ms": round(answer, 2),
        "last_output_ms": cb["last_audio_ms"],
        "late_callbacks": cb["late_callbacks"],
        "peak_late_ms": cb["peak_late_ms"],
        "p50_p95_p99_late_ms": np.percentile(cb["callback_late_ms"], [50, 95, 99])
        .round(3)
        .tolist(),
    }


def main(args):
    cases = json.loads((args.typed / "cases.json").read_text("utf8"))
    if len(cases) != 4 or len({r["case"] for r in cases}) != 4:
        raise ValueError("expected four independent button presses")
    record = {
        "github_run": args.run,
        "commit": args.commit,
        "os": args.platform,
        "typed": cases,
    }
    for name in ("budget", "clarify"):
        row = outcome(args.spoken / name)
        record[name] = row
        print(name, row["response_to_interruption_ms"], row["quotes"])
    args.out.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", "utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("typed", type=Path)
    p.add_argument("spoken", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--run", type=int)
    p.add_argument("--commit", required=True)
    p.add_argument("--platform", required=True)
    main(p.parse_args())
