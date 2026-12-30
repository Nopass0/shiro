"""Внешний искусственный документ для однократной проверки клиентом."""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import random
import struct
from email import policy
from email.parser import BytesParser
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from bench.office_proof.client import (
    BOOK,
    GROUP,
    LEAF,
    RESULT,
    artifacts,
    require,
    source,
)
from integrations.office.totals import inspect
from scripts.angled_ocr import capture

DRAFT = "Черновик сверки 01.eml"


def face(size, bold=False):
    style = "Bold" if bold else "Regular"
    return ImageFont.truetype(f"assets/fonts/NotoSans-{style}.ttf", size)


def statement(seed, mode):
    gen = random.Random(seed)
    w, h = 1280, 720
    image = Image.new("RGB", (w, h), "#e8e8e3")
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((85, 28, 1195, 690), radius=11, fill="#ffffff")
    ink = "#0c2437"
    mint = "#02655d"
    muted = "#5b6d73"
    draw.text((149, 71), "Лист закрытия смены", font=face(31, True), fill=ink)
    draw.text((891, 78), "ТЕСТОВАЯ КОПИЯ", font=face(22, True), fill=mint)
    draw.text(
        (151, 139),
        "Отдел выдачи     ·     Москва     ·     11 апреля",
        font=face(21),
        fill=muted,
    )
    draw.line((151, 193, 1126, 193), fill="#c4cfd2", width=2)
    rows = [
        ("Закрыто в начале", 72950),
        ("Перевод", 7050),
        ("Кассовый сбор", -4950),
        ("Подытог", 75050),
        ("Итого без НДС", 62542),
        ("Итого", 75050),
        ("Возврат", 90000),
    ]
    target = gen.choice([3, 4, 5])
    rows[5], rows[target] = rows[target], rows[5]
    if mode == "duplicate":
        rows[(target + 2) % 7] = ("Итого", 75051)
    if mode == "changed":
        rows[target] = ("Итого", 75051)
    offset = gen.randint(-4, 4)
    for i, (name, amount) in enumerate(rows):
        y = 230 + i * 53 + offset
        bold = name == "Итого"
        if bold:
            draw.rounded_rectangle(
                (130, y - 23, 1145, y + 25), radius=6, fill="#e6f8f3"
            )
        f = face(31 if bold else 24, bold)
        draw.text((155, y), name, font=f, fill=mint if bold else ink, anchor="lm")
        raw = f"{abs(amount) // 100},{abs(amount) % 100:02d} ₽"
        if amount < 0:
            raw = "-" + raw
        draw.text((1124, y), raw, font=f, fill=mint if bold else ink, anchor="rm")
    draw.line((151, 596, 1126, 596), fill="#c4cfd2", width=2)
    draw.text(
        (151, 620), "Суммы в рублях. Учебный документ.", font=face(18), fill=muted
    )
    buf = io.BytesIO()
    if mode == "monitor":
        frame, _ = capture(
            cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR), seed, near=True
        )
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        image.save(buf, "JPEG", quality=95, subsampling=0, optimize=True)
    else:
        image.save(buf, "PNG")
    return buf.getvalue()


MAP = {
    "matched.png": "regular",
    "changed.png": "changed",
    "duplicate.png": "duplicate",
    "monitor.jpg": "monitor",
}
LEGACY = b"shiro-office-receipt-01"
MARK = b"shiro-office-receipt-02"
FISCAL = b"shiro-office-receipt-03"
SCAN = {
    "code-shift.png": "code_off",
    "code-prices.png": "hidden_total",
    "code-transfer.png": "payment",
    "code-matched.png": "side",
}


def prepare(folder, seed, *, fiscal=False):
    from .paper import synthetic

    folder.mkdir(parents=True, exist_ok=False)
    root = folder / GROUP
    root.mkdir()
    (root / LEAF).write_bytes(source())
    (root / "Поставки.csv").write_text("Счёт;Расход\nA;100\n", encoding="utf8")
    (root / "Доход.csv").write_text("Счёт;Доход\nB;2500\n", encoding="utf8")
    (folder / "fixture").write_bytes(FISCAL if fiscal else MARK)
    for name, mode in MAP.items():
        (folder / name).write_bytes(statement(seed, mode))
    till, _ = synthetic(seed, "clear", value=75050)
    (folder / "till.png").write_bytes(cv2.imencode(".png", till)[1].tobytes())
    if fiscal:
        from .fiscal import draw

        for name, variant in SCAN.items():
            page, _ = draw(seed, variant, value=75050)
            (folder / name).write_bytes(cv2.imencode(".png", page)[1].tobytes())
    (folder / "inputs.json").write_text(
        json.dumps(
            {
                "seed": seed,
                "sha256": {
                    s: hashlib.sha256((folder / s).read_bytes()).hexdigest()
                    for s in [*MAP, "till.png"] + (list(SCAN) if fiscal else [])
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf8",
    )


def verify(folder, seed):
    marker = (folder / "fixture").read_bytes()
    require(marker in (LEGACY, MARK, FISCAL), "Неизвестные файлы")
    present = set(MAP) | ({"till.png"} if marker != LEGACY else set())
    if marker == FISCAL:
        present.update(SCAN)
    inputs = json.loads((folder / "inputs.json").read_bytes())
    require(
        inputs["seed"] == seed and set(inputs["sha256"]) == present, "Не тот комплект"
    )
    for item, digest in inputs["sha256"].items():
        require(
            hashlib.sha256((folder / item).read_bytes()).hexdigest() == digest,
            "Изменён снимок",
        )
    src = folder / GROUP
    require((src / LEAF).read_bytes() == source(), "Изменён исходник")
    dst = src / RESULT
    require({p.name for p in dst.iterdir()} == {BOOK, DRAFT}, "Лишняя запись")
    require(
        (dst / BOOK).read_bytes() == artifacts(source())[0],
        "Результат не воспроизведён",
    )
    message = BytesParser(policy=policy.default).parsebytes((dst / DRAFT).read_bytes())
    require(
        not any(
            message.get_all(k)
            for k in ["To", "Cc", "Bcc", "From", "Received", "Sender", "Return-Path"]
        ),
        "Обнаружен адрес",
    )
    require(str(message.get("X-Unsent")) == "1", "Не черновик")
    body = message.get_body().get_content()
    require(
        "750,50" in body
        and "900,00" in body
        and "750,51" not in body
        and "Снимок" not in body,
        "Неверный текст",
    )
    attachments = list(message.iter_attachments())
    require(
        len(attachments) == 1 and attachments[0].get_filename() == BOOK,
        "Не то вложение",
    )
    audit = inspect(
        {
            "kind": "xlsx",
            "sheet": 0,
            "encoding": "auto",
            "separator": "auto",
            "data": base64.b64encode(source()).decode(),
            "selected": [1, 3],
            "audit": True,
        }
    )["audit"]
    require(
        attachments[0].get_payload(decode=True)
        == base64.b64decode(audit, validate=True)
        and len(list(message.walk())) == 3,
        "Вложение отличается от сводки или найдены другие части письма",
    )
    route = json.loads((folder / "route.json").read_bytes())
    events = route["events"]
    times = [e["ms"] for e in events]
    require(
        sorted(times) == times and 0 <= times[0] <= times[-1] < 260000, "Метки времени"
    )
    frames = []
    controls = []
    selected = []
    clicks = []
    attached = []
    independent = []
    supplied = []
    for i, e in enumerate(events):
        detail = e["detail"]
        if e["kind"] == "frame":
            name = detail["file"]
            require(
                name == f"{i:02}-{detail['stage']}.png"
                and "/" not in name
                and "\\" not in name,
                "Неверный кадр",
            )
            raw = (folder / name).read_bytes()
            require(
                raw.startswith(b"\x89PNG\r\n\x1a\n")
                and struct.unpack(">II", raw[16:24]) == (892, 832),
                "Не тот размер",
            )
            frames.append(raw)
        elif e["kind"] == "check":
            controls.append(
                (
                    detail["stage"],
                    detail["amount"],
                    detail["confirmed"],
                    detail["blocked"],
                )
            )
        elif e["kind"] == "driver":
            require(0 <= detail["x"] < 892 and 0 <= detail["y"] < 832, "Ввод вне окна")
            clicks.append(detail["label"])
        elif e["kind"] == "selection":
            selected.append(detail)
        elif e["kind"] == "attach":
            attached.append(detail)
        elif e["kind"] == "independent":
            independent.append(detail)
        elif e["kind"] == "provide":
            supplied.append(detail["fixture"])
    expected = [
        ("photo", 75050, True, False),
        ("ambiguous", None, False, True),
        ("difference", 75051, False, True),
    ]
    if marker != LEGACY:
        expected.insert(2, ("paper", 75050, False, True))
    if marker == FISCAL:
        expected[3:3] = [
            ("code_shift", None, False, True),
            ("code_prices", None, False, True),
            ("code_transfer", 75050, False, True),
            ("code_matched", 75050, False, True),
        ]
        require(clicks.count("Чек с QR") == 1, "Нужен явный выбор чтения QR")
    native = route["transport"].startswith("Win32")
    if native:
        expected.append(("window", 75050, True, False))
        require(
            route["print_window"] + route["wm_printclient"] == len(frames),
            "Не все кадры из окна",
        )
        require((folder / "window.png").is_file(), "Нет отдельного окна")
        require(
            attached == [{"via": "F8 handler", "owned": True}]
            and independent
            == [{"application": "Win32 GDI", "frame": "window.png", "unchanged": True}]
            and clicks.count("Получить кадр окна") == 1,
            "Нет подтверждения другого окна и единственного запроса к нему",
        )
    else:
        expected.append(("file", 75050, True, False))
        require(not attached and not independent, "Неожиданный переход в другое окно")
    require(
        supplied
        == ["monitor.jpg", "duplicate.png"]
        + (["till.png"] if marker != LEGACY else [])
        + (list(SCAN) if marker == FISCAL else [])
        + ["changed.png"]
        + ([] if native else ["matched.png"])
        and len(selected) == 1
        and selected[0]["matched"] == [1, 3]
        and selected[0]["pages"] >= 2
        and clicks.count("Подготовить письмо") == 2
        and clicks.count("Сохранить черновик EML") == 1,
        "Не воспроизведены последовательный выбор, блокировка и повтор",
    )
    require(controls == expected, "Не все проверки пройдены")
    require(
        events[-1]["kind"] == "complete"
        and events[-1]["detail"]
        == {"blocked": True, "draft": True, "original": True, "sent": False},
        "Нет подтверждения",
    )
    return {
        "seed": seed,
        "viewport": [892, 832],
        "transport": route["transport"],
        "frames": len(frames),
        "frames_sha256": hashlib.sha256(b"".join(frames)).hexdigest(),
        "elapsed_ms": times[-1],
        "steps": [list(v) for v in expected],
        "original": True,
        "book": True,
        "draft": True,
        "sent": False,
        "direct": native,
        "synthetic_camera": True,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--seed", type=int, required=True)
    options = p.add_mutually_exclusive_group(required=True)
    options.add_argument("--prepare", action="store_true")
    options.add_argument("--verify", action="store_true")
    p.add_argument("--fiscal", action="store_true")
    args = p.parse_args()
    folder = args.folder
    require(
        folder.name == "office-receipt" and not folder.is_symlink(),
        "Только отдельная папка",
    )
    if args.prepare:
        prepare(folder, args.seed, fiscal=args.fiscal)
    else:
        require(
            (folder / "fixture").read_bytes() == (FISCAL if args.fiscal else MARK),
            "Нужен полный сценарий",
        )
        result = verify(folder, args.seed)
        target = folder / "verified.json"
        if target.exists():
            require(
                result == json.loads(target.read_bytes()), "Новая проверка отличается"
            )
        else:
            target.write_text(
                json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf8"
            )
        print(result)
