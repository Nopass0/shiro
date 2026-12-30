"""Независимый повтор по файлам. Не открывает окон и не отправляет ввод."""

from __future__ import annotations

from dataclasses import asdict

import cv2
import numpy as np

from bench.office_request_audio import BASE
from bench.office_request_stream import source
from shira.office_request import load, plan
from shira.window_paper import WindowPaper, amount

from .actor import Actor, Vision, key
from .native import Form, Gate, equivalent, labels
from .products import request
from .transport import digest, require


def read(scene, filename):
    blob = (scene / filename).read_bytes()
    frame = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)
    require(frame is not None, "Нет изображения")
    return frame


class Replay:
    """Сверяем полученные по сохранённым пикселям решения с действиями ОС."""

    def __init__(self):
        self.planner = load("models")
        self.vision = Vision()
        self.form = Form()
        self.paper = None

    def repeat(self, scene, trial, data):
        text = trial.text
        if trial.audio is not None:
            ref = source(trial.audio)
            voice = data["voice"]
            require(
                voice["sha256"] == ref["sha256"]
                and voice["wav"] == ref["wav"]
                and abs(voice["duration_ms"] - ref["seconds"] * 1000) <= 1,
                "Запись запроса изменилась",
            )
            text = " ".join(voice["heard"])
        else:
            require("voice" not in data, "Неверный тип ввода")
        route = plan(text, BASE, self.planner)
        require(all(route[k] == v for k, v in trial.goal().items()), "План не совпал")
        actor = Actor(self.vision, route)
        web = data["web"]
        n = 0
        last = 0
        for i, record in enumerate(web["steps"]):
            require(record["frame"] == f"edge-{i:02}.png", "Порядок снимков")
            decision, _ = actor.read((scene / record["frame"]).read_bytes())
            require(
                asdict(decision) == record["proposal"]
                and last < record["ms"] <= data["elapsed_ms"],
                "Другое решение при повторном просмотре",
            )
            last = record["ms"]
            if record["sent"]:
                role, label = web["controls"][n]
                require(
                    decision.kind == role and key(label) == key(decision.label),
                    "Другая кнопка",
                )
                n += 1
                actor.accepted(decision)
            else:
                require(
                    record.get("stale") or i == len(web["steps"]) - 1,
                    "Продолжение после остановки",
                )
        require(n == len(web["controls"]), "Не совпало число нажатий в браузере")
        if "native" not in data:
            return
        raw = (scene / "Вложение.csv").read_bytes()
        numbers = {k: v["present"] for k, v in labels(request(raw)).items()}
        guard = Gate(numbers, route["fields"])
        self.form.start(route["fields"])
        presses = []
        for i, record in enumerate(data["native"]["steps"]):
            require(record["frame"] == f"form-{i:02}.png", "Порядок окон")
            picture = read(scene, record["frame"])
            proposal, counts = self.form.see(picture)
            status = guard.decide(proposal, counts)
            require(
                status == record["state"]
                and asdict(proposal) == record["proposal"]
                and last < record["ms"] <= data["elapsed_ms"],
                "Изменение при воспроизведении флажков",
            )
            last = record["ms"]
            if "changed" in record:
                replacement = record["changed"]
                name = replacement["frame"]
                require(
                    name == f"updated-{i:02}.png"
                    and digest((scene / name).read_bytes()) == replacement["sha256"]
                    and equivalent(self.form, picture, read(scene, name)),
                    "Не подтверждён новый снимок",
                )
            if status in ("click", "retry"):
                presses.append(key(proposal.label))
        require(
            presses == list(map(key, data["native"]["clicks"])),
            "Другая отметка в форме",
        )
        if "preview" in data:
            preview = data["preview"]
            require(last < preview["ms"] <= data["elapsed_ms"], "Время просмотра")
            if self.paper is None:
                self.paper = WindowPaper()
            targets = [
                ("text", "По строкам"),
                *(("amount", r[2]) for r in data["result"]["rows"]),
            ]
            hits = self.paper.locate(read(scene, "Обзор.png"), targets)
            require(
                all(hits)
                and len(hits) == len(preview["readings"])
                and all(
                    amount(hit.text) == amount(label) == amount(match[0])
                    and abs(hit.point[0] - hits[0].point[0]) < 140
                    and hit.point[1] > upper.point[1]
                    for upper, hit, (_, label), match in zip(
                        hits[:-1],
                        hits[1:],
                        targets[1:],
                        preview["readings"][1:],
                        strict=True,
                    )
                ),
                "Не подтверждены видимые значения сводки",
            )
