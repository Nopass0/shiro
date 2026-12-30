"""Check real output, including silence and pause, and export one test recording."""

from __future__ import annotations

import argparse
import json
import wave
from pathlib import Path

import numpy as np

from bench.agenda_playback import digest, film, load, summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--video", type=Path)
    p.add_argument("--answer", type=Path)
    a = p.parse_args()
    r, fixture, audio = load(a.source)
    report = summary(r, fixture, audio)
    report["archive"] = digest(a.source.with_suffix(".zip"))
    report["session"] = digest(a.source / "agenda/session.wav")
    report["inputs"] = fixture
    assert report["texts"] == [
        "Здравствуйте! Подтверждаю, что буду на встрече в 13:15.",
        "Подтверждаю встречу в 13:15.",
    ]
    cues = report["turns"]
    assert (
        len(cues) == 5
        and cues[3]["text"] == "Сожми до одной фразы."
        and cues[4]["text"] == "Озвучь этот черновик."
    )
    start = round(48 * (cues[4]["end"] + report["playback"]["resume_after_input_ms"]))
    end = 48 * report["playback"]["last_8ms_block_end_ms"]
    assert (
        len(audio) > end > start + 48000
        and np.abs(audio[start:end, 0].astype("i")).max() > 2000
    )
    assert not np.any(np.abs(audio[start - 8 * 48 : end, 1].astype("i")) > 262)
    report["spoken_samples"] = [start, end]
    a.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
    )
    print(report["playback"], flush=True)
    if a.answer:
        with wave.open(str(a.answer), "wb") as f:
            f.setsampwidth(2)
            f.setnchannels(1)
            f.setframerate(48000)
            f.writeframes(audio[start - 80 * 48 : end + 180 * 48, 0].tobytes())
    if a.video:
        film(a.source, a.video, report)


if __name__ == "__main__":
    main()
