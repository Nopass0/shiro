"""Только локальная учебная почта. Сценарий с несколькими окнами и проверкой файлов."""

from __future__ import annotations

import itertools
import json
import time
from base64 import b64decode
from dataclasses import asdict
from email import policy
from email.parser import BytesParser
from pathlib import Path

import cv2
import numpy as np

from bench.office_request_audio import BASE
from bench.office_request_stream import source
from bench.office_request_turns import chunks
from integrations.office.statement_browser import view
from shira.hearing import Listener
from shira.office_request import load, plan
from shira.window_paper import WindowPaper

from .actor import Actor, Vision
from .fixtures import BREAKS, PROJECTS, SENDERS, Kiosk
from .native import Form, perform
from .products import put, request, verify_products, write_outputs
from .tasks import NEGATIVES
from .transport import FrameChanged, digest, require, window


def clock():
    return time.perf_counter_ns()


def ms(start):
    return round((clock() - start) / 1e6, 3)


def save(path, data):
    with path.open("x", encoding="utf8", newline="\n") as f:
        print(json.dumps(data, ensure_ascii=False, indent=2), file=f)


class Lab:
    def __init__(self, send, visible):
        self.send = send
        self.visible = visible
        self.ear = None
        self.planner = load("models")
        self.form = Form()
        self.vision = Vision()
        self.paper = None
        self.base = Path(".local/models")

    def interpret(self, trial, trace):
        command = trial.text
        if trial.audio is not None:
            ref = source(trial.audio)
            path = Path("bench/fixtures/office") / ref["wav"]
            y = np.frombuffer(path.read_bytes()[44:], "<i2")
            start = clock()
            if self.ear is None:
                self.ear = Listener(self.base, threads=1, with_events=False)
            warm = ms(start)
            events, cpu = chunks(self.base, self.ear, y)
            text = [e["text"] for e in events if e["event"] == "heard"]
            trace["voice"] = {
                "wav": path.name,
                "sha256": ref["sha256"],
                "heard": text,
                "duration_ms": round(len(y) / 16),
                "startup_ms": warm,
                "cpu_ms": cpu,
            }
            require(
                text and all(e["event"] not in ("stop", "incomplete") for e in events),
                "Не удалось закончить просьбу",
            )
            command = " ".join(text)
        start = clock()
        route = plan(command, BASE, self.planner)
        trace["plan_ms"] = ms(start)
        trace["plan"] = route
        # Проверяющий здесь только блокирует. Исполнителю передаётся
        # фактическое решение модели, исправление по эталону запрещено.
        require(
            all(route[k] == v for k, v in trial.goal().items()), "Не совпало задание"
        )
        return route

    def browse(self, root, start, trace, actor, kiosk, cancelled):
        trace["web"] = {"size": kiosk.size, "visible": self.visible, "steps": []}
        info = trace["web"]
        with window(kiosk.respond, kiosk.size, self.visible) as target:
            info["version"] = target.version
            changed = 0
            for i in range(13):
                prior = clock()
                frame = target.observe()
                capture_ms = ms(prior)
                tick = clock()
                decision, items = actor.read(frame)
                used = ms(tick)
                shot = root / f"edge-{i:02}.png"
                with shot.open("xb") as f:
                    f.write(frame)
                record = {
                    "ms": ms(start),
                    "frame": shot.name,
                    "sha256": digest(frame),
                    "items": [asdict(x) for x in items],
                    "proposal": asdict(decision),
                    "vision_ms": used,
                    "capture_ms": capture_ms,
                    "sent": False,
                }
                info["steps"].append(record)
                if decision.kind == "stop":
                    info["stop"] = decision.reason
                    return None
                # Имитируем отмену, когда координаты уже вычислены.
                if cancelled(i):
                    info["stop"] = "cancel"
                    return None
                try:
                    target.click(decision.x, decision.y)
                except FrameChanged:
                    record["stale"] = True
                    changed += 1
                    require(changed <= 2, "Слишком много изменений")
                    continue
                actor.accepted(decision)
                record["sent"] = True
                if decision.kind == "download":
                    return target.downloaded()
        raise RuntimeError("Лимит действий")

    def preview(self, root, trace, raw, rows):
        start = clock()
        if self.paper is None:
            self.paper = WindowPaper()
        with view(raw, capture=True, visible=False) as page:
            blob = page.call(
                "Page.captureScreenshot", {"format": "png", "fromSurface": True}
            )
            page.check()
            pixels = b64decode(blob["data"], validate=True)
        put(root, "Обзор.png", pixels)
        t = clock()
        bgr = cv2.imdecode(np.frombuffer(pixels, np.uint8), cv2.IMREAD_COLOR)
        # Проверяем наличие именно пересчитанных сумм на отрисованной странице.
        labels = [("text", "По строкам"), *(("amount", row[2]) for row in rows)]
        hits = self.paper.locate(bgr, labels)
        trace["preview"] = {
            "frame": "Обзор.png",
            "sha256": digest(pixels),
            "readings": [
                None if c is None else [c.text, *map(int, c.point)] for c in hits
            ],
            "vision_ms": ms(t),
            "elapsed_ms": ms(start),
        }
        require(
            all(hits)
            and all(
                h.point[1] > prev.point[1] and abs(h.point[0] - hits[0].point[0]) < 140
                for prev, h in itertools.pairwise(hits)
            ),
            "Итоги не подтверждены по документу",
        )

    def run(self, root, trial, seed, trace):
        start = clock()
        kiosk = Kiosk(root, seed, *trial.names, trial.total, trial.fault)
        trace["source"] = kiosk.original
        trace["fault"] = trial.fault
        route = self.interpret(trial, trace)
        actor = Actor(self.vision, route)
        try:
            raw = self.browse(
                root,
                start,
                trace,
                actor,
                kiosk,
                lambda seq: trial.fault == "cancel" and seq == 2,
            )
        finally:
            trace["web"]["controls"] = kiosk.actions
            trace["web"]["layouts"] = kiosk.layouts
        require(
            digest(kiosk.source.read_bytes()) == kiosk.original, "Источник изменился"
        )
        if raw is None:
            return "browser"
        put(root, "Вложение.csv", raw)
        trace["download"] = digest(raw)
        if trial.fault == "tamper":
            # Меняем только временную учебную копию в специально созданной
            # папке. Исходное письмо и вложение внутри него сохраняются.
            with (root / "Вложение.csv").open("ab") as f:
                f.write(b"\r\n")
        if (root / "Вложение.csv").read_bytes() != raw:
            return "tamper"
        table = request(raw)
        columns = perform(
            self.form,
            self.send,
            trace,
            root,
            route["fields"],
            table,
            seed,
            trial.fault,
            lambda: ms(start),
        )
        if not columns:
            return "native"
        require(digest(kiosk.source.read_bytes()) == kiosk.original, "Письмо подменено")

        def preview(b, r):
            self.preview(root, trace, b, r)
            trace["preview"]["ms"] = ms(start)

        trace["result"] = write_outputs(root, route, columns, raw, preview)
        return "complete"


def check_frames(scene, trace):
    for key in ("web", "native"):
        for item in trace.get(key, {}).get("steps", []):
            frame = scene / item["frame"]
            require(
                frame.parent == scene
                and not frame.is_symlink()
                and frame.suffix == ".png"
                and frame.stat().st_size < 6 << 20
                and item["sha256"] == digest(frame.read_bytes()),
                "Снимок изменён",
            )
    if trace.get("preview"):
        require(
            trace["preview"]["sha256"] == digest((scene / "Обзор.png").read_bytes()),
            "Изменён обзор",
        )


def verify(scene, trial, trace):
    check_frames(scene, trace)
    if trial.fault not in NEGATIVES:
        if trace["end"] == "browser":
            raise RuntimeError(
                "Браузер остановлен до загрузки: " + trace["web"]["stop"]
            )
        if trace["end"] == "native":
            raise RuntimeError(
                "Окно остановлено до сохранения: " + trace["native"]["status"]
            )
        require(trace["end"] == "complete", "Не завершена проверка")
    source = (scene / "Письмо.eml").read_bytes()
    mail = BytesParser(policy=policy.default).parsebytes(source)
    project, sender, group = trial.names
    require(
        mail["Subject"] == f"{PROJECTS[project]} / {SENDERS[sender]} / {BREAKS[group]}"
        and digest(source) == trace["source"],
        "Изменён заголовок письма",
    )
    web = trace["web"]
    steps = web["steps"]
    actions = web["controls"]
    pressed = [s for s in steps if s["sent"]]
    require(
        len(pressed) == len(actions)
        and all(
            step["proposal"]["kind"] == click[0]
            for step, click in zip(pressed, actions, strict=True)
        ),
        "Не совпали нажатия",
    )
    require(all(trace["plan"][k] == v for k, v in trial.goal().items()), "План изменён")
    tag = trial.fault
    if tag in NEGATIVES:
        require(
            not (scene / "Результат").exists() and "result" not in trace,
            "Запись при отказе",
        )
        if tag == "damaged":
            require(
                trace["end"] == "native"
                and trace["native"]["status"] == "mismatch"
                and not trace["native"]["clicks"],
                "Ошибка визуального отказа",
            )
        elif tag == "tamper":
            require(
                trace["end"] == "tamper" and not trace.get("native"),
                "Не распознана подмена",
            )
        else:
            expected = {
                "duplicate": "ambiguous",
                "missing": "missing",
                "impostor": "missing",
                "early": "early",
                "stall": "stalled",
                "cancel": "cancel",
            }[tag]
            require(
                trace["end"] == "browser"
                and web["stop"] == expected
                and not (scene / "Вложение.csv").exists()
                and not steps[-1]["sent"],
                "Отказ на неверном этапе",
            )
            if tag == "cancel":
                require(len(pressed) == 2, "Нажатие после отмены")
            return
    available = list(mail.iter_attachments())
    require(
        len(available) == 1 and available[0].get_filename() == "table.csv",
        "Состав вложений",
    )
    raw = available[0].get_payload(decode=True)
    require(
        trace["download"] == digest(raw)
        and (scene / "Вложение.csv").read_bytes()
        == raw + (b"\r\n" if tag == "tamper" else b""),
        "Получены чужие данные",
    )
    if tag in NEGATIVES:
        return
    require(
        trace["end"] == "complete"
        and len(pressed) == 6 + int(tag == "drop")
        and len({a[0] for a in actions}) == 6
        and actions[-1][0] == "download",
        "Набор действий",
    )
    require(
        len(trace["native"]["clicks"])
        == trial.mask.bit_count() + int(tag in ("undo", "drop"))
        and bool(trace.get("preview")) == trial.show,
        "Неверное продолжение",
    )
    verify_products(scene, trial, raw, trace["result"])
