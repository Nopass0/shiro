"""Диктовка с ошибкой ASR на собственном синтезе cl15 и две явные развилки.

Запись создаётся заново на машине опыта. Только вымышленные идентификаторы.
Модель, ударения, стиль и seed известны до синтеза. Выбран один пример
из серии с согласованной по акустике поправкой.
"""

import argparse
import io
import json
import struct
import wave
from pathlib import Path

from bench.office_request_stream import delivery

from .grid_client import (
    BOOK,
    GROUP,
    IDENTITY,
    LEAF,
    MARK,
    RESULT,
    browser_source,
    bundle,
    card,
    digest,
    require,
)

SPEC = {
    "seed": 943572,
    "mode": "calm",
    "text": "Заявка н+оль н+оль три один семь н+оль, столбец долг.",
}
WAV = "grid-repair.wav"
HEARD = "звявка ноль ноль три один семь ноль столбец долг"
EXPECTED = {"code": "003170", "label": "Долг", "confirmed": False}
PHRASES = {
    "book": "Книга готова.",
    "difference": "Есть разница.",
    "unrelated": "Проверь названия столбцов.",
    "matched": "Сумма совпала.",
}


def synth(base):
    from bench.office_repair_data import synthesizer

    pcm = synthesizer("cl15", base, None)(SPEC)
    raw = io.BytesIO()
    with wave.open(raw, "wb") as file:
        file.setparams((1, 2, 16000, 0, "NONE", "NONE"))
        file.writeframes(pcm.tobytes())
    return raw.getvalue()


def manifest(pcm):
    h = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        len(pcm) - 8,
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
        len(pcm) - 44,
    )
    require(
        pcm[:44] == h and len(pcm) % 2 == 0 and 80000 < len(pcm) <= 160000,
        "Учебный WAV должен содержать только короткий одноканальный PCM16",
    )
    return {
        **SPEC,
        "identity": IDENTITY,
        "expected": EXPECTED,
        "seconds": (len(pcm) - 44) / 32000,
        "wav": WAV,
        "sha256": digest(pcm),
        "sha256_pcm": digest(pcm[44:]),
        "source": "Вымышленный номер. Синтез cl15 в этом опыте, без микрофона.",
    }


def prepare(root, seed, base):
    raw = browser_source(root.parent / "office-grid", seed)
    pcm = synth(base)
    meta = manifest(pcm)
    root.mkdir(exist_ok=False)
    (root / GROUP).mkdir()
    for name, data in (
        ("fixture", MARK),
        (WAV, pcm),
        (Path(GROUP) / LEAF, raw),
        ("matched.png", card("two", "Долг", code="003170")),
        ("changed.png", card("different", "Долг", code="003170")),
    ):
        with (root / name).open("xb") as f:
            f.write(data)
    with (root / "prompt.json").open("x", encoding="utf8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return meta


def evidence(root, route):
    frames = []
    chain = []
    when = 0
    require((route["width"], route["height"]) == (892, 832), "Размер окна")
    for i, e in enumerate(route["events"]):
        require(when <= e["ms"] < 240_000, "Метки переходов")
        when = e["ms"]
        if e["kind"] != "frame":
            continue
        stage = e["detail"]["stage"]
        name = e["detail"]["file"]
        require(
            stage.isascii() and stage.isalpha() and name == f"{i:02}-{stage}.png",
            "Посторонний файл",
        )
        png = bundle.read(root / name, 2 << 20)
        require(
            png.startswith(b"\x89PNG\r\n\x1a\n")
            and struct.unpack(">II", png[16:24]) == (892, 832),
            "Потерян кадр",
        )
        frames.append(stage)
        chain.append(digest(png))
    require(
        frames[frames.index("book") :]
        == [
            "book",
            "choice",
            "listed",
            "armed",
            "suggested",
            "cancelled",
            "listed",
            "armed",
            "repeated",
            "lookup",
            "difference",
            "unrelated",
            "withheld",
            "blocked",
            "again",
            "income",
            "matched",
        ],
        "Снимки действий идут не в том порядке",
    )
    if route["transport"].startswith("Win32"):
        require(
            route["print_window"] + route["wm_printclient"] == len(frames),
            "Пропущен кадр Win32",
        )
    return digest("".join(chain).encode("ascii"))


def verify(root, seed, *, browser=None):
    from integrations.office.receipt import decode
    from integrations.office.receipt_scan import Reader

    raw = browser_source(browser or root.parent / "office-grid", seed)
    ref = manifest(bundle.read(root / WAV, 160000))
    require(
        bundle.read(root / "fixture") == MARK
        and json.loads(bundle.read(root / "prompt.json")) == ref,
        "Проверяется только собственный синтез",
    )
    parent = root / GROUP
    dest = parent / RESULT
    require(
        not parent.is_symlink()
        and not dest.is_symlink()
        and {p.name for p in parent.iterdir()} == {LEAF, RESULT}
        and {p.name for p in dest.iterdir()} == {BOOK}
        and bundle.read(parent / LEAF) == raw,
        "Изменился оригинал или появился другой файл",
    )
    book = bundle.read(dest / BOOK)
    route = json.loads(bundle.read(root / "route.json"))
    events = route["events"]
    screen = evidence(root, route)
    speech = bundle.check_pcm(root, route, IDENTITY, PHRASES)
    require(
        events[-1]["kind"] == "repair"
        and events[-1]["detail"]
        == {
            "source": digest(raw),
            "book": digest(book),
            "sent": False,
            "draft": False,
        },
        "Некорректная фиксация результата",
    )
    drivers = [e["detail"]["label"] for e in events if e["kind"] == "driver"]
    require(
        drivers
        == [
            "Голос",
            "Выдача.csv",
            "Например, «Сверь выручку и возвраты»",
            "Открыть и сверить по окну",
            "Сохранить новый XLSX",
            "Сверить со снимком",
            "Продиктовать строку",
            "Отменить диктовку",
            "Продиктовать строку",
            "Подставить поля",
            "К книге и письму",
            "Подготовить письмо",
            "Сверить со снимком",
            "Долг",
        ]
        and drivers.count("Подставить поля") == 1,
        "Ожидались отказ и отдельная подстановка полей",
    )
    checks = [e["detail"] for e in events if e["kind"] == "check"]
    require(
        checks
        == [
            {
                "stage": "difference",
                "confirmed": False,
                "blocked": True,
                "amount": 75051,
            },
            {
                "stage": "unrelated",
                "confirmed": False,
                "blocked": True,
                "amount": 75050,
            },
            {"stage": "matched", "confirmed": True, "blocked": False, "amount": 75050},
        ],
        "Не проверены суммы после диктовки",
    )
    files = [e["detail"]["fixture"] for e in events if e["kind"] == "provide"]
    require(
        files == ["changed.png", "matched.png", "matched.png"],
        "Изменился набор снимков",
    )
    reader = Reader()
    positions = []
    for e, caption, file, start in zip(
        checks, ("Долг", "Долг", "Доход"), files, (345, 345, 654), strict=True
    ):
        v, _, box = reader.observation(
            decode(bundle.read(root / file)), caption, code="003170"
        )
        require(
            v.reason == "read"
            and v.amount == e["amount"]
            and v.unit == "₽"
            and box
            and start - 12 <= box[0] <= start + 12
            and start + 70 < box[2] < start + 190
            and 290 <= box[1] < box[3] <= 350,
            "Данные или позиция снимка",
        )
        positions.append([round(x) for x in box])
    require(
        positions[1][2] < positions[2][0], "Числа должны относиться к разным столбцам"
    )
    reports = []
    last = 0
    for i, stage in enumerate(("declined", "accepted")):
        packet = json.loads(bundle.read(root / f"{stage}.json"))
        report = delivery(packet, ref)
        require(
            packet["goal_matches"]
            and packet["worker_reused"] == bool(i)
            and packet["proposal"] == EXPECTED
            and packet["pcm_samples"] == round(16000 * ref["seconds"])
            and report["voiced_segments"] == 1
            and (
                report["text"] == HEARD
                or (i and report["text"] == HEARD.replace("звявка", "заявка"))
            ),
            "Не воспроизведены обе проверки поправки",
        )
        active = [e for e in events if e["kind"] == "driver"][6:10]
        start = packet["stream_start_ms"]
        end = start + packet["proposal_ms"]
        require(
            last <= active[2 * i]["ms"] <= start < end <= active[2 * i + 1]["ms"],
            "Нарушен порядок подтверждений",
        )
        last = active[2 * i + 1]["ms"]
        reports.append({**report, "corrected": report["text"] == HEARD})
    return {
        "transport": route["transport"],
        "wav": ref,
        "replays": reports,
        "voice": speech,
        "frames_sha256": screen,
        "positions": positions,
        "clicks": len(drivers),
        "checks": checks,
        "frames": sum(e["kind"] == "frame" for e in events),
        "ms": events[-1]["ms"],
        "final": events[-1]["detail"],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seed", required=True, type=int)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--prepare", type=Path, metavar="MODELS")
    g.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if args.prepare:
        out = prepare(args.root, args.seed, args.prepare)
    else:
        out = verify(args.root, args.seed)
        with (args.root / "verified.json").open("x", encoding="utf8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
    print(out)
