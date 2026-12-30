"""Audit two native sessions and illustrate the second at the original speed.

The only audio source here is the recorded stereo callback. Captions identify
the synthetic user's intended input and the uncorrected CTC transcript.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import wave
from bisect import bisect_right
from pathlib import Path

import numpy as np


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def load(folder):
    trace = json.loads((folder / "agenda/conversation.json").read_text("utf8"))
    fixture = json.loads((folder / "agenda-input/stimulus.json").read_text("utf8"))
    with wave.open(str(folder / "agenda/session.wav"), "rb") as stream:
        assert (
            stream.getframerate() == 48000
            and stream.getnchannels() == 2
            and stream.getsampwidth() == 2
        )
        audio = np.frombuffer(stream.readframes(stream.getnframes()), "<i2").reshape(
            -1, 2
        )
    return trace, fixture, audio


def gates(record, fixture):
    return [
        {
            "text": r["text"],
            "start": offset + r["start_ms"],
            "end": offset + r["end_ms"],
        }
        for tag, offset in (
            ("first", 0),
            ("next", record["callbacks"]["second_packet_ms"]),
        )
        for r in fixture["stimuli"][tag]["items"]
    ]


def summary(record, fixture, audio):
    cb = record["callbacks"]
    events = record["events"]
    words = gates(record, fixture)
    out = {
        "initialized_ms": record["cold_ms"],
        "late_over_8ms": cb["late_callbacks"],
        "max_backlog": cb["max_backlog"],
        "peak_late_ms": cb["peak_late_ms"],
        "callbacks": len(cb["callback_cost_ms"]),
        "cost_ms_p50_95_99": np.round(
            np.percentile(cb["callback_cost_ms"], [50, 95, 99]), 4
        ).tolist(),
        "turns": [],
        "texts": record["texts"],
        "menu": record["menu"],
    }
    assert len(audio) == out["callbacks"] * 384 and len(words) == 5
    for i, (w, pair) in enumerate(zip(words, record["heard"], strict=True)):
        a, b = (round(w[name] * 48) for name in ("start", "end"))
        assert abs(int(audio[a, 1])) >= 256 and abs(int(audio[b, 1])) >= 256
        final = next(e["ms"] for e in events if e["state"]["heard"] == i + 1)
        out["turns"].append(
            dict(w, raw=pair[0], recognized_ms=final, after_ms=final - w["end"])
        )
    out["first_choice_ms"] = next(
        e["ms"]
        for e in events
        if e["state"]["draft"].get("options") == ["Родник", "Родники"]
    )
    out["first_text_ms"] = next(
        e["ms"] for e in events if e["state"]["draft"].get("style") == 5
    )
    if cb["active_audio_ms"]:
        audible = cb["active_audio_ms"]
        begin = words[3]["start"]
        dip = next(t for t, y in cb["dips"] if y and t > begin)
        hold = next(t for t, y in cb["held"] if y and t > begin)
        active = np.flatnonzero(np.abs(audio[:, 0].astype(np.int32)) > 262) / 48.0
        assert len(active) and audible[0] <= active[0] < audible[0] + 8
        changed = next(e["ms"] for e in events if e["state"]["draft"].get("style") == 3)
        restart = min(t for t in audible if t > words[4]["end"])
        assert (
            words[2]["end"]
            < audible[0]
            < begin
            < dip
            < hold
            < changed
            < words[4]["start"]
        )
        # The beginning of the next reply contains a quiet fade-in below
        # the audible-block threshold. Check for digital silence only up to
        # the request for the next reply, then require no audible leakage.
        new_input = int(words[4]["start"])
        assert hold <= begin + 500 and not np.any(
            audio[48 * (hold + 16) : 48 * new_input, 0]
        )
        assert not np.any((active >= new_input) & (active < restart))
        assert record["texts"][-1] == "Подтверждаю встречу в 13:15."
        out["playback"] = {
            "first_8ms_block_ms": audible[0],
            "last_8ms_block_end_ms": cb["last_audio_ms"],
            "first_after_input_ms": audible[0] - words[2]["end"],
            "dip_after_interruption_ms": dip - begin,
            "hold_after_interruption_ms": hold - begin,
            "changed_ms": changed,
            "changed_after_input_ms": changed - words[3]["end"],
            "resume_after_input_ms": restart - words[4]["end"],
            "last_peak_before_hold_ms": round(float(active[active < hold + 16][-1]), 3),
        }
    return out


def compare(before, after):
    results = {}
    inputs = None
    for tag, base in [("before", before), ("after", after)]:
        r, fixture, audio = load(base)
        if inputs:
            assert fixture == inputs
        inputs = fixture
        report = summary(r, fixture, audio)
        report["archive"] = digest(base.with_suffix(".zip"))
        report["session"] = digest(base / "agenda/session.wav")
        results[tag] = report
    assert "playback" in results["after"] and "playback" not in results["before"]
    results["inputs"] = inputs
    return results


def film(base, dest, report):
    from PIL import Image, ImageDraw, ImageFont

    trace, fixture, audio = load(base)
    words = gates(trace, fixture)
    pictures = sorted((int(p.stem[1:]), p) for p in (base / "agenda").glob("f*.png"))
    assert pictures[0][0] == 0
    ticks = [t for t, _ in pictures]
    fps = 16
    count = len(audio) // (48000 // fps)
    card = report["playback"]
    line = ImageFont.truetype("DejaVuSans.ttf", 22)
    bold = ImageFont.truetype("DejaVuSans-Bold.ttf", 20)
    small = ImageFont.truetype("DejaVuSans.ttf", 17)
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-nostdin",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1184x1000",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        "-i",
        str(base / "agenda/session.wav"),
        "-map",
        "0:v",
        "-map",
        "1:a",
        "-af",
        "pan=mono|c0=0.92*c0+0.65*c1",
        "-ar",
        "48000",
        "-c:a",
        "aac",
        "-b:a",
        "144k",
        "-c:v",
        "libx264",
        "-threads",
        "1",
        "-filter_threads",
        "1",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "veryfast",
        "-movflags",
        "+faststart",
        str(dest),
    ]
    ink = "#eff6ff"
    green = "#6ce3c5"
    warning = "#ffcf84"
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        idx = -1
        for k in range(count):
            t = 1000 * k / fps
            j = bisect_right(ticks, t) - 1
            if j != idx:
                with Image.open(pictures[j][1]) as outer:
                    assert outer.size == (1184, 838)
                    img = Image.new("RGB", (1184, 1000), "#131c2b")
                    img.paste(outer.convert("RGB"), (0, 0))
                idx = j
            frame = img.copy()
            draw = ImageDraw.Draw(frame)
            draw.rectangle((0, 838, 1184, 841), fill="#2c3b52")
            draw.rectangle((0, 838, int(1184 * k / count), 841), fill=green)
            i = max(0, bisect_right([w["start"] - 300 for w in words], t) - 1)
            w = words[i]
            playing = w["start"] <= t <= w["end"]
            event = report["turns"][i]
            raw = (
                event["raw"]
                if t >= event["recognized_ms"]
                else ("слушаю…" if t >= w["start"] else "—")
            )
            title = "Жду команду"
            when = words[3]["start"]
            if report["first_choice_ms"] <= t < report["first_text_ms"]:
                title = "Похожие названия · нужен выбор"
            elif report["first_text_ms"] <= t < card["first_8ms_block_ms"]:
                title = "Время проверено · 13:15"
            elif card["first_8ms_block_ms"] <= t < when:
                title = "Ши́ро читает"
            elif when <= t < card["changed_ms"]:
                title = (
                    f"Прерывание · пауза через {card['hold_after_interruption_ms']:.0f} мс"
                    if t >= when + card["hold_after_interruption_ms"]
                    else "Прерывание"
                )
            elif t >= card["changed_ms"]:
                title = "Текст сокращён · 13:15 сохранено"
                if t >= words[-1]["end"] + card["resume_after_input_ms"]:
                    title = (
                        "Ши́ро читает короткий вариант"
                        if t < card["last_8ms_block_end_ms"]
                        else "Время совпало с источником"
                    )
            draw.text(
                (24, 854),
                "WINDOWS SERVER 2025    /    4 CPU    /    1×",
                fill="#a3b7d6",
                font=small,
            )
            draw.text(
                (1149, 854), f"{t / 1000:05.2f} с", font=bold, fill=ink, anchor="ra"
            )
            draw.text((581, 854), title, font=bold, fill=green)
            draw.text(
                (24, 891), "Вход", font=bold, fill=green if playing else "#b3bfd4"
            )
            draw.text((212, 889), w["text"], font=line, fill=ink)
            draw.text((24, 927), "Расшифровка", font=bold, fill="#b3bfd4")
            draw.text(
                (212, 925),
                raw,
                font=line,
                fill=warning
                if t >= event["recognized_ms"] and raw != w["text"].lower().rstrip(".")
                else ink,
            )
            draw.text(
                (24, 967),
                "Тестовый собеседник — Piper Denis. Ши́ро отвечает в реальном времени. В программный микрофон добавлено эхо.",
                font=small,
                fill="#9cb2cf",
            )
            proc.stdin.write(frame.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("ffmpeg failed")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("before", type=Path)
    p.add_argument("after", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--video", type=Path)
    a = p.parse_args()
    report = compare(a.before, a.after)
    a.out.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    if a.video:
        film(a.after, a.video, report["after"])


if __name__ == "__main__":
    main()
