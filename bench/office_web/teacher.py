"""Read demonstrations without a browser or any machine-learning packages.

The public records deliberately exclude DOM selectors, resource IDs, internal
state and scores. A policy receives only the current viewport and a text cue.
"""

from __future__ import annotations

import json
import re
import struct
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

Point = tuple[int, int]
Box = tuple[int, int, int, int]
Policy = Callable[[bytes, str], Point | None]
PNG = b"\x89PNG\r\n\x1a\n"
FIELDS = {"image", "width", "height", "goal", "action", "point", "box", "value"}
MAX_PNG = 12 * 1024 * 1024
MAX_STEPS = 256


@dataclass(frozen=True, slots=True)
class Step:
    image: str
    width: int
    height: int
    goal: str
    action: str
    point: Point | None
    box: Box | None
    value: int | str | None
    _folder: Path | None = field(default=None, repr=False)
    _pixels: bytes | None = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        if not isinstance(self.image, str) or not re.fullmatch(
            r"[0-9]{4}\.png", self.image
        ):
            raise ValueError("Некорректное имя кадра.")
        if not all(
            type(n) is int and 1 <= n <= 8192 for n in (self.width, self.height)
        ):
            raise ValueError("Некорректные размеры кадра.")
        if (
            not isinstance(self.goal, str)
            or not 1 <= len(self.goal) <= 512
            or not self.goal.isprintable()
        ):
            raise ValueError("Нужна короткая подсказка.")
        if self.action not in ("click", "scroll", "type", "key"):
            raise ValueError("Неизвестный тип действия.")
        if self.action in ("click", "scroll"):
            if not (
                isinstance(self.point, tuple)
                and len(self.point) == 2
                and isinstance(self.box, tuple)
                and len(self.box) == 4
            ):
                raise ValueError("Не указана видимая цель.")
            x, y, w, h = self.box
            i, j = self.point
            if not all(type(n) is int for n in (*self.box, *self.point)) or not (
                0 <= x <= i < x + w <= self.width and 0 <= y <= j < y + h <= self.height
            ):
                raise ValueError("Цель выходит за границы снимка.")
            if self.action == "scroll":
                if type(self.value) is not int or not 1 <= abs(self.value) <= 4096:
                    raise ValueError("Некорректная прокрутка.")
            elif self.value is not None:
                raise ValueError("У клика нет текстового значения.")
        elif (
            self.point is not None
            or self.box is not None
            or not (
                isinstance(self.value, str)
                and self.value.isprintable()
                and 0 < len(self.value) <= 512
            )
        ):
            raise ValueError("Некорректная запись клавиатуры.")

    def png(self) -> bytes:
        data = self._pixels
        if data is None:
            if self._folder is None:
                raise ValueError("Нет источника изображения.")
            path = self._folder / self.image
            if not path.is_file() or path.is_symlink() or path.stat().st_size > MAX_PNG:
                raise ValueError("Некорректный файл кадра.")
            data = path.read_bytes()
        if not (
            24 <= len(data) <= MAX_PNG
            and data.startswith(PNG)
            and data[12:16] == b"IHDR"
            and struct.unpack(">II", data[16:24]) == (self.width, self.height)
        ):
            raise ValueError("Кадр не согласуется с разметкой.")
        return data

    def record(self):
        return {
            k: getattr(self, k)
            for k in (
                "image",
                "width",
                "height",
                "goal",
                "action",
                "point",
                "box",
                "value",
            )
        }


class Teacher:
    """Replay pre-action images and labels from one completed demonstration."""

    def __init__(self, directory):
        self.directory = Path(directory).resolve(strict=True)

    def __iter__(self) -> Iterator[Step]:
        path = self.directory / "steps.jsonl"
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 2_000_000:
            raise ValueError("Повреждён файл разметки.")
        with path.open("r", encoding="utf-8") as f:
            for i, line in enumerate(f, 1):
                if i > MAX_STEPS or len(line) > 8000:
                    raise ValueError("Слишком много данных в записи.")
                raw = json.loads(line)
                if (
                    not isinstance(raw, dict)
                    or raw.keys() != FIELDS
                    or raw["image"] != f"{i:04d}.png"
                ):
                    raise ValueError("Нарушен порядок кадров или формат записи.")
                for k in ("point", "box"):
                    if isinstance(raw[k], list):
                        raw[k] = tuple(raw[k])
                yield Step(**raw, _folder=self.directory)

    def clicks(self) -> Iterator[Step]:
        return (s for s in self if s.action == "click")


class Recorder:
    """Write an optional demonstration and/or stream labels to a caller."""

    def __init__(
        self,
        directory=None,
        callback: Callable[[Step], None] | None = None,
        limit=68_000_000,
    ):
        self.directory = Path(directory) if directory is not None else None
        self.callback = callback
        self.limit = limit
        self.size = 0
        self.count = 0
        if self.directory is not None:
            self.directory.mkdir(exist_ok=False)
            (self.directory / "steps.jsonl").touch(exist_ok=False)

    def emit(
        self, pixels, width, height, goal, action, *, point=None, box=None, value=None
    ):
        if self.count >= MAX_STEPS:
            raise RuntimeError("Сеанс превысил лимит действий.")
        step = Step(
            f"{self.count + 1:04d}.png",
            width,
            height,
            goal,
            action,
            point,
            box,
            value,
            _pixels=pixels,
        )
        data = step.png()
        line = (
            json.dumps(step.record(), ensure_ascii=False, separators=(",", ":")) + "\n"
        ).encode()
        if self.directory is not None:
            if self.size + len(data) + len(line) > self.limit:
                raise RuntimeError("Превышен размер записи стенда.")
            with (self.directory / step.image).open("xb") as file:
                file.write(data)
            with (self.directory / "steps.jsonl").open("ab") as out:
                out.write(line)
            self.size += len(data) + len(line)
        self.count += 1
        if self.callback:
            self.callback(step)
        return step
