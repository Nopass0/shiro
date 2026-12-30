"""Три локальные реплики cl15, одна новая книга и проверка результата по файлам.

В CI звук синтезируется заново на подготовленном пакете модели.
После чтения заголовков нажимать кнопки и принимать выбор вправе только тест.
"""

import argparse
import io
import json
import struct
import wave
from pathlib import Path

from .office_outbox import digest, prepare, read, require, verify
from .office_request_stream import delivery

IDENTITY = "44069a7bec1383d13f0e3549b41d104f5b9a0f48f3d1a4f0a5e70b922e5196a5"
SPEC = (
    (14, 146283, "neutral", "Сравни прокат и доставку.", None, "absent"),
    (
        15,
        730515,
        "calm",
        "Итоги в рублях, два самых больших.",
        "Итоги ₽ наибольшие 2",
        "ranking",
    ),
    (
        16,
        146282,
        "focused",
        "Проверь печать бирок и прокат.",
        "Сверь печать бирок и прокат",
        "column",
    ),
)


def manifest(reference, raw):
    index, seed, mode, text, expected, _ = reference
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        len(raw) - 8,
        b"WAVE",
        b"fmt ",
        16,
        1,
        1,
        16000,
        32000,
        2,
        16,
        b"data",
        len(raw) - 44,
    )
    require(
        raw[:44] == header and 31000 < len(raw) < 160000 and len(raw) % 2 == 0,
        "Только учебная реплика PCM16",
    )
    return {
        "source": "Учебный синтез cl15. Без записи с микрофона.",
        "identity": IDENTITY,
        "seed": seed,
        "mode": mode,
        "text": text,
        "expected": None if not expected else {"query": expected, "confirmed": False},
        "sha256": digest(raw),
        "wav": f"spoken-{index}.wav",
        "seconds": (len(raw) - 44) / 32000,
    }


def setup(folder, seed, base):
    from .office_repair_data import synthesizer

    synth = synthesizer("cl15", base, None)
    prepare(folder, seed, "columns")
    for spec in SPEC:
        index, number, mode, text, *_ = spec
        samples = synth({"seed": number, "mode": mode, "text": text})
        raw = io.BytesIO()
        with wave.open(raw, "wb") as file:
            file.setparams((1, 2, 16000, 0, "NONE", "NONE"))
            file.writeframes(samples.tobytes())
        payload = raw.getvalue()
        ref = manifest(spec, payload)
        with (folder / ref["wav"]).open("xb") as wav:
            wav.write(payload)
        with (folder / f"spoken-{index}.json").open("x", encoding="utf8") as out:
            json.dump(ref, out, indent=2, ensure_ascii=False)


def audit(folder, log):
    frames = log["events"]
    require(
        all(
            e["kind"] != "driver" or "пример" not in e["detail"]["label"].lower()
            for e in frames
        ),
        "Подстановка задания",
    )
    armed = [
        i
        for i, e in enumerate(frames)
        if e["kind"] == "frame" and e["detail"]["stage"] == "armed"
    ]
    require(len(armed) == 3, "Ожидались три голосовых запроса")
    spoken = {}
    for spec, at in zip(SPEC, armed, strict=True):
        index, _, _, _, _, name = spec
        reference = manifest(spec, read(folder / f"spoken-{index}.wav", 160000))
        require(
            reference == json.loads(read(folder / f"spoken-{index}.json", 2048)),
            "Подмена задания",
        )
        sample = json.loads(read(folder / f"{name}.json", 64 << 10))
        entry = delivery(sample, reference)
        require(entry["voiced_segments"] == 1, "Реплика была прервана")
        if index == 14:
            require(
                entry["text"] == "сравни прокат и доставку",
                "Для проверки отказа нужна верно распознанная фраза",
            )
        tick = sample["stream_start_ms"]
        require(
            sample["goal_matches"]
            and sample["worker_reused"] == (index != 14)
            and sample["proposal"] == reference["expected"]
            and frames[at]["ms"]
            <= tick
            <= tick + sample["proposal_ms"]
            <= frames[at + 1]["ms"]
            and not sample["question"],
            "Нет привязки команды к её собственному ответу",
        )
        spoken[name] = {
            "source": reference["text"],
            "result": sample["proposal"],
            **entry,
        }
    review = armed[-1] + 1
    require(
        all(
            e["kind"] != "frame" or not e["detail"]["capture"]
            for e in frames[: review + 1]
        )
        and frames[review]["detail"]["stage"] == "command"
        and frames[review + 1]["detail"]["label"] == "Выбрать по окну"
        and frames[review + 2]["detail"]["capture"],
        "Ранний снимок или нет подтверждения",
    )
    return spoken


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", type=int)
    mode.add_argument("--verify", action="store_true")
    parser.add_argument("--base", type=Path, default=Path(".local/models"))
    parser.add_argument("--browser", action="store_true")
    parser.add_argument("--pair-apps", action="store_true")
    args = parser.parse_args()
    if args.prepare is not None:
        setup(args.folder, args.prepare, args.base)
    else:
        report = verify(args.folder, args.browser, "columns", pair_apps=args.pair_apps)
        with (args.folder / "verified.json").open("x", encoding="utf8") as file:
            json.dump(report, file, ensure_ascii=False, indent=2)
        print(report["frames"], report["clicks"], report["ms"])
