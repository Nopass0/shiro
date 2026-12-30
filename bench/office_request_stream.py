"""Проверка связи входного учебного WAV, журнала событий приложения и итоговой цели."""

import argparse
import hashlib
import json
import struct
from pathlib import Path

from bench.office_mail_verify import check
from shira.office_request import Clarify, load, plan
from shira.office_unbound import QUESTION


def source(index):
    from bench.office_request_audio import SAMPLES, SEED

    if index == 4:
        record = ref = json.loads(Path("reports/office-clarify-cl15.json").read_bytes())
        text = "Учебная почта. Пересчитай заявки, затем покажи расписание."
        seed = 646261
        check(
            ref["expected"] is None
            and ref["question"] == QUESTION
            and ref["mode"] == "focused",
            "Пример должен запросить уточнение",
        )
    else:
        check(0 <= index < 4, "Неизвестный учебный сигнал")
        record = json.loads(Path("reports/office-request-cl15.json").read_bytes())
        ref = record["samples"][index]
        text, seed = SAMPLES[index], SEED + index
    name = f"task-{index + 1:02}.wav"
    path = Path("bench/fixtures/office") / name
    check(
        path.is_file() and not path.is_symlink() and 44 < path.stat().st_size <= 655360,
        "Нужна штатная синтетическая фраза",
    )
    raw = path.read_bytes()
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
    check(
        raw[:44] == header
        and not len(raw) % 2
        and ref["wav"] == name
        and hashlib.sha256(raw).hexdigest() == ref["sha256"]
        and ref["text"] == text
        and ref["seed"] == seed
        and (index != 4 or ref["sha256_pcm"] == hashlib.sha256(raw[44:]).hexdigest())
        and record["identity"]
        == "44069a7bec1383d13f0e3549b41d104f5b9a0f48f3d1a4f0a5e70b922e5196a5",
        "Посторонние данные или другая версия акустической модели",
    )
    return ref


def delivery(packet, ref):
    check(
        packet["sha256"] == ref["sha256"] and packet["no_device"],
        "Источник аудиофрагмента",
    )
    check(
        packet["block_size"] == 512
        and (packet["prefix_blocks"], packet["suffix_blocks"]) == (8, 36),
        "Параметры потока",
    )
    length = round(packet["pcm_samples"] / 16)
    check(abs(ref["seconds"] * 1000 - length) <= 1, "Длина PCM")
    events = packet["events"]
    ts = [e["ms"] for e in events]
    check(ts == sorted(ts) and ts[0] > 0, "Порядок речевых событий")
    turns = []
    current = {}
    partials = 0
    for event in events:
        tag = event["event"]
        if tag == "voicing":
            check(
                event["id"] not in current and len(current) < 2,
                "Пропущено завершение высказывания",
            )
            if current:
                check(max(current) + 1 == event["id"], "Несоседние события речи")
            elif turns:
                check(
                    turns[-1]["id"] + 1 == event["id"]
                    and 0 <= event["ms"] - turns[-1]["ms"] < 1100,
                    "Превышено окно склейки соседних высказываний",
                )
            current[event["id"]] = event
        else:
            check(
                event["id"] in current and tag in ("partial", "heard", "keyword"),
                "Порядок высказываний",
            )
            partials += int(tag == "partial")
            if tag == "heard":
                check(
                    0 <= event["ms"] - current[event["id"]]["ms"] < 25000,
                    "Слишком долгое высказывание",
                )
                if len(current) == 2:
                    check(
                        event["id"] == min(current)
                        and event["ms"] - current[max(current)]["ms"] <= 1100,
                        "Запоздалое событие потеряло связь с командой",
                    )
                turns.append(event)
                del current[event["id"]]
    check(
        not current
        and 0 < len(turns) <= 5
        and partials == packet["partials"]
        and partials > 0,
        "Оборванная фраза",
    )
    text = " ".join(t["text"] for t in turns)
    last = turns[-1]["ms"]
    check(
        last == packet["last_heard_ms"] <= packet["proposal_ms"]
        and packet["sent_ms"] >= length,
        "Метки передачи",
    )
    return {
        "wav": ref["wav"],
        "sha256": ref["sha256"],
        "text": text,
        "voiced_segments": len(turns),
        "partials": partials,
        "pcm_duration_ms": length,
        "startup_ms": packet["startup_ms"],
        "sent_ms": packet["sent_ms"],
        "skew_p95_ms": packet["p95_delivery_skew_ms"],
        "skew_max_ms": packet["max_delivery_skew_ms"],
        "events_sound": packet["sound_events"],
        "last_heard_ms": last,
        "plan_ms": packet["proposal_ms"],
        "after_last_heard_ms": packet["proposal_ms"] - last,
        "after_pcm_ms": packet["proposal_ms"] - 8 * 32 - length,
    }


def audit(packet, index):
    ref = source(index)
    report = delivery(packet, ref)
    try:
        proposal = plan(report["text"], 419956091, load("models"))
    except Clarify as message:
        check(
            index == 4
            and str(message) == QUESTION
            and packet.get("question") == QUESTION,
            "Уточнение должно относиться к потере цели",
        )
        proposal = None
    else:
        check(
            index != 4 and packet.get("question") is None,
            "Ожидалось уточнение, а получен план",
        )
        proposal.pop("score", None)
    check(
        packet["goal_matches"] and proposal == ref["expected"] == packet["proposal"],
        "Ожидались другие поля или условие",
    )
    return report | {"goal": proposal}


def inspect(folder):
    cases = []
    for i in range(4):
        trial = folder / f"{i + 1:02}"
        report = audit(json.loads((trial / "voice.json").read_bytes()), i)
        record = json.loads((trial / "route.json").read_bytes())
        check(
            [e["kind"] for e in record["events"]] == ["frame"],
            "Ожидался только показ плана",
        )
        cases.append(report)
    return {
        "transport": "Rust IPC to local audio_worker and planner, recorded synthetic 16 kHz mono PCM, no mic.",
        "cases": cases,
    }


def clarify(folder):
    packets = [
        json.loads((folder / path).read_bytes())
        for path in ("blocked.json", "repeated.json")
    ]
    reports = [audit(p, i) for p, i in zip(packets, (4, 0), strict=True)]
    report = json.loads((folder / "route.json").read_bytes())
    check([report["width"], report["height"]] == [892, 832], "Размер учебного окна")
    events = report["events"]
    check(
        [e["kind"] for e in events]
        == ["frame", "blocked", "driver", "frame", "frame", "awaiting"],
        "Ожидалось одно подтверждение очистки между двумя диктовками",
    )
    check(
        [e["ms"] for e in events] == sorted(e["ms"] for e in events), "Порядок событий"
    )
    check(
        events[1]["detail"] == {"plan": False, "button": False, "running": False}
        and events[5]["detail"]
        == {"plan": True, "button": True, "running": False, "confirmed": False},
        "Нарушена последовательность уточнения",
    )
    click = events[2]["detail"]
    check(
        click["label"] == "Очистить" and 0 < click["x"] < 892 and 0 < click["y"] < 832,
        "Разрешена только локальная очистка текста",
    )
    first, second = packets
    check(
        first["worker_reused"] is False
        and second["worker_reused"] is True
        and second["events"][0]["id"] > first["events"][-1]["id"]
        and first["stream_start_ms"] + first["proposal_ms"] <= events[0]["ms"]
        and events[3]["ms"] <= second["stream_start_ms"]
        and second["stream_start_ms"] + second["proposal_ms"] <= events[4]["ms"],
        "План получен до повторной диктовки",
    )
    frames = {}
    for n, stage in ((0, "clarify"), (3, "cleared"), (4, "proposal")):
        name = f"{n:02}-{stage}.png"
        frame = folder / name
        check(
            events[n]["detail"]["file"] == name
            and frame.stat().st_size < 3 << 20
            and not frame.is_symlink(),
            "Нет кадра программы",
        )
        data = frame.read_bytes()
        check(
            data.startswith(b"\x89PNG\r\n\x1a\n")
            and struct.unpack(">II", data[16:24]) == (892, 832),
            "Неверный размер кадра",
        )
        frames[name] = hashlib.sha256(data).hexdigest()
    check(len(set(frames.values())) == 3, "Окно не изменилось")
    expected = set(frames) | {
        "blocked.json",
        "repeated.json",
        "route.json",
        "verified.json",
    }
    check(
        all(
            x.name in expected and not x.is_symlink() and x.is_file()
            for x in folder.iterdir()
        ),
        "Неожиданные выходные файлы",
    )
    return {
        "transport": report["transport"],
        "cases": reports,
        "frames": frames,
        "driver": click,
        "started": False,
        "confirmed": False,
        "question": QUESTION,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--clarify",
        action="store_true",
        help="Проверить отказ и повтор в одном процессе",
    )
    mode.add_argument(
        "--route", action="store_true", help="Проверить полную сцену до файлов"
    )
    args = p.parse_args()
    if args.route:
        from bench.office_request_verify import episode

        report = episode(args.folder, True)
        check(
            report["mode"] == "stream" and "audio" in report, "Требуется настоящий PCM"
        )
    elif args.clarify:
        report = clarify(args.folder)
    else:
        report = inspect(args.folder)
    with (args.folder / "verified.json").open("x", encoding="utf8") as stream:
        print(json.dumps(report, indent=2, ensure_ascii=False), file=stream)
    for r in [report["audio"]] if args.route else report["cases"]:
        print(r["wav"], r["voiced_segments"], r["after_last_heard_ms"])
