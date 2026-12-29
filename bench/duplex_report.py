"""Paired device-period audit using actual device buffers saved by Rust.

No OS capture, private hardware recordings or desktop data. The two-channel
audition is opt-in and references the original CC BY attribution in its metadata.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import wave
from pathlib import Path

import numpy as np

from bench.playout_report import compare

CREDIT = """Shiro. Проверка перебивания

Левый канал содержит сигнал из выходного буфера Rust на Windows.
Правый канал содержит близкий голос из размеченного корпуса.
Вход с 16 кГц повторён по три раза до 48 кГц, масштабирован по пику.
Блоки совмещены на виртуальной шкале устройства, без монтажа пауз.
Эхо и шум служили входом для распознавателя и в прослушивание не подмешаны.

Kuzdeuov, Askat and Varol, Huseyin Atakan, Multilingual Speech Command
Recognition for Voice Controlled Robots and Smart Systems, ICCAR 2025.
Коллекция Artur Muratov. Лицензия CC BY 4.0.
https://creativecommons.org/licenses/by/4.0/
https://huggingface.co/datasets/artur-muratov/multilingual-speech-commands-3lang-raw
"""


def read(p):
    return json.loads(p.read_bytes())


def pcm(path):
    with wave.open(str(path), "rb") as w:
        if (w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()) != (
            1,
            2,
            48000,
            130560,
        ):
            raise ValueError("expected a complete 2.72 s output trace")
        raw = w.readframes(w.getnframes())
        if len(raw) != 2 * w.getnframes():
            raise ValueError("truncated audio")
        return np.frombuffer(raw, "<i2")


def med(items):
    return round(statistics.median(items), 2) if items else None


def brief(frames):
    if not frames:
        raise ValueError("no control")
    control = frames[0]
    trials = frames[1:]
    if (
        len(trials) != 10
        or control["id"] is not None
        or [r["id"] for r in trials] != [f"{i:02d}" for i in range(10)]
    ):
        raise ValueError("not the controlled set of ten commands")
    normal = [
        r
        for r in trials
        if r["quiet_output_ms"] is not None and r["quiet_output_ms"] >= 0
    ]

    return {
        "control_held": control["held"],
        "correct_words": sum(r["recognized"] == r["expected"] for r in trials),
        "held_after_start": len(normal),
        "early_holds": sum(
            r["quiet_output_ms"] is not None and r["quiet_output_ms"] < 0
            for r in trials
        ),
        "quiet_median_ms": med([r["quiet_output_ms"] for r in normal]),
        "quiet_max_ms": round(max(r["quiet_output_ms"] for r in normal), 2)
        if normal
        else None,
        "first_median_ms": med([r["first_ms"] for r in frames]),
        "stop_ms": [
            round(r["stop_after_onset_ms"], 2)
            if r.get("stop_after_onset_ms") is not None
            else None
            for r in trials
            if r["expected"] == "стой"
        ],
        "empty_callbacks": sum(r["starved_callbacks"] for r in frames),
        "busy_callbacks": sum(r["busy_callbacks"] for r in frames)
        if "busy_callbacks" in control
        else None,
        "render_callbacks": sum(r["rendered_callbacks"] for r in frames)
        if "rendered_callbacks" in control
        else None,
    }


def clips(base, report, output=None, inputs=None):
    records = []
    if output:
        output.mkdir(parents=True, exist_ok=True)
    for k in ("turns", "device50"):
        if k not in report:
            continue
        for entry in report[k]:
            name = entry["clip"]
            if (
                not isinstance(name, str)
                or Path(name).name != name
                or "\\" in name
                or ":" in name
                or not name.endswith(".wav")
            ):
                raise ValueError("unsafe clip")
            x = pcm(base / "callbacks" / name)
            stamp = round(entry["near_ms"] + entry["onset_ms"], 3)
            data = {
                key: entry[key]
                for key in (
                    "id",
                    "device_ms",
                    "expected",
                    "recognized",
                    "quiet_output_ms",
                    "word_after_onset_ms",
                    "stop_after_onset_ms",
                    "first_ms",
                    "held",
                    "starved_callbacks",
                )
            }
            for key in (
                "prevoice_ms",
                "dip_ms",
                "keyword",
                "keyword_ms",
                "partial_after_onset_ms",
            ):
                if key in entry:
                    data[key] = entry[key]
            data["output_sha256"] = hashlib.sha256(x.tobytes()).hexdigest()
            data["onset_ms"] = stamp
            if entry["held"]:
                # A 50 ms block may begin up to 8 ms after a dispatch tick.
                # Use only the rendered PCM for the last above-threshold sample.
                active = np.flatnonzero(abs(x.astype("i")) > 33)
                data["last_gt_minus60dB_ms"] = (
                    round(float(1 + active[-1]) / 48 - stamp, 3)
                    if len(active)
                    else None
                )
            records.append(data)
            if not output or entry["id"] is None:
                continue
            if entry["id"] not in {f"{i:02d}" for i in range(10)} or inputs is None:
                raise ValueError("invalid public audio id or missing inputs")
            idx = int(entry["id"])
            raw = inputs / (entry["id"] + ".pcm")
            near = np.frombuffer(raw.read_bytes(), "<i2").astype(np.float32)
            if len(near) != 16000 or not np.isfinite(near).all():
                raise ValueError("bad fixture")
            src = read(Path("data/audio_lab.json"))[idx]
            from bench.audio_lab import resolve

            with wave.open(str(resolve(src)), "rb") as handle:
                if handle.readframes(16000) != raw.read_bytes():
                    raise ValueError("input is not the pinned public command")
            near = np.repeat(near, 3)
            near *= 0.47 * 32768 / max(1, max(abs(near)))
            speech = np.zeros(len(x), np.float32)
            t = int(entry["near_ms"] * 48)
            speech[t : t + len(near)] = near
            stereo = np.column_stack([x, speech]).round().astype("<i2")
            with wave.open(str(output / name), "wb") as w:
                w.setparams((2, 2, 48000, 0, "NONE", "not compressed"))
                w.writeframes(stereo.tobytes())
    if output:
        names = read(Path("data/audio_lab.json"))[:10]
        (output / "SOURCES.txt").write_text(
            CREDIT
            + "\n"
            + "\n".join(
                f"{i + 2:02d}  {r['expected']}  ru/{r['category']}/{r['filename']}"
                for i, r in enumerate(names)
            )
            + "\n",
            encoding="utf8",
        )
    return records


def gain_summary(rows):
    valid = [r for r in rows if r["id"] is not None]
    control = [r for r in rows if r["id"] is None]
    dipped = [r for r in valid if r.get("dip_ms") is not None]
    ordinary = [r for r in valid if r["expected"] != "стой"]
    hint = [r for r in ordinary if r.get("keyword") is not None]
    early = [r for r in dipped if r["dip_ms"] < 0]
    advances = [
        r["quiet_output_ms"] - r["dip_ms"]
        for r in dipped
        if r["quiet_output_ms"] is not None and 0 <= r["dip_ms"] < r["quiet_output_ms"]
    ]
    return {
        "controls_dipped": sum(r.get("dip_ms") is not None for r in control),
        "spoken": len(valid),
        "dipped": len(dipped),
        "premature": len(early),
        "before_pause": len(advances),
        "first_dip_ms": med([r["dip_ms"] for r in dipped if r["dip_ms"] >= 0]),
        "max_dip_ms": round(max((r["dip_ms"] for r in dipped), default=0), 3)
        if dipped
        else None,
        "advance_ms": med(advances),
        "ordinary": len(ordinary),
        "preview": len(hint),
        "preview_exact": sum(r["keyword"] == r["expected"] for r in hint),
        "preview_ms": med([r["keyword_ms"] for r in hint]),
        "ordinary_ms": med(
            [
                r["word_after_onset_ms"]
                for r in ordinary
                if r["word_after_onset_ms"] is not None
            ]
        ),
    }


def collect(base, previous=None, first=None, room=None, output=None, inputs=None):
    j = read(base / "session.json")
    results = {
        "worker": j["worker"],
        "lab_seconds": j["seconds"],
        "scenes": j["scenes"],
    }
    for key, path in (
        ("locked", first),
        ("short_history", previous),
        ("current", base),
    ):
        if not path:
            continue
        entry = read(path / "session.json")
        results[key] = {k: brief(entry[k]) for k in ("turns", "device50") if k in entry}
    results["replay"] = clips(base, j, output, inputs)
    if any("dip_ms" in row for row in results["replay"]):
        results["gain"] = {
            name: gain_summary(j[name]) for name in ("turns", "device50") if name in j
        }
    for name in ("voice", "single", "gestures"):
        p = base if name == "voice" else base / name
        if (p / "playout.json").is_file():
            data = read(p / "playout.json")
            out = compare(data)
            out.pop("details")
            out["warm"] = data["warm"]
            out["threads"] = data["voice_threads"]
            out["affinity"] = data["processor_limit"]
            results[name] = out
    if room is not None:
        results["echo"] = {
            t: {
                k: {field: value for field, value in row.items() if field != "rows"}
                for k, row in read(room / f"transfer-{t}.json").items()
            }
            for t in ["old", "new"]
        }
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("base", "out", "previous", "first", "room", "output", "inputs"):
        p.add_argument("--" + arg, type=Path, required=arg in ("base", "out"))
    a = vars(p.parse_args())
    target = a.pop("out")
    results = collect(**a)
    target.write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    print(results["current"])
