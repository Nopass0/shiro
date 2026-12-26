"""Perception loop for one explicitly attached ShiroBlocks exercise.

Only one RGB snapshot survives across steps. Coordinates never come from the
language model. Progress requires a verified placement. A visible refusal in
the same exercise can authorize a single freshly calculated retry proposal.
"""

from __future__ import annotations

import re
import time
from pathlib import Path

from .language import clean


def mode_for(phrase):
    q = re.sub(
        r"^(?:(?:широ|shiro|давай|пожалуйста|можешь|попробуй|быстро|теперь) )+",
        "",
        clean(phrase),
    )
    if not re.fullmatch(
        r"(?:собери|собрать|сложи|реши|распредели|отсортируй|рассортируй|разложи|перетащи|перенеси|размести) (?:(?:все|этот|эту|мне|быстро|самостоятельно) )?(?:кусочки|детали|фрагменты|пазз?л|мозаику|картинку|карточки|фигуры|блоки|элементы)(?: (?:быстро|сама|без образца|без подсказки|по цветам|по форме|по образцу|по местам|на поле|на сетке|по цвету и форме|по форме и цвету|пожалуйста|мышью|перетаскиванием|в ячейки|по ячейкам|из фрагментов))*",
        q,
    ):
        return None
    if "без образца" in q or "без подсказки" in q:
        return "jigsaw"
    if re.search(r"карточки|фигуры|по цвет|по форм", q):
        return "cards"
    if "по образцу" in q:
        return "puzzle"
    return "auto"


def exercise(screen):
    win = screen.get("win") if isinstance(screen, dict) else None
    return bool(
        isinstance(win, dict)
        and win.get("class") == "ShiroBlockLab"
        and str(win.get("app", "")).casefold() == "shiroblocks.exe"
        and screen.get("protected") is False
        and screen.get("pixels")
    )


def issue(text):
    return {"status": "ask", "route": "board", "source": "board", "text": text}


class Boards:
    def __init__(self, models: Path):
        self.models = models
        self.matcher = None
        self.reset()

    def reset(self):
        if self.matcher is not None:
            self.matcher.reset()
        self.prev = None
        self.retried = False
        self.last_pair = None
        self.kind = None
        self.left = self.total = 0
        self.at = 0.0

    def _stop(self, text):
        self.reset()
        return issue(text)

    def begin(self, screen, mode, cancel):
        self.reset()
        if not exercise(screen):
            return issue(
                "Открой ShiroBlocks, выбери окно клавишей F8 и разреши его снимок."
            )
        if not (self.models / "drag.onnx").is_file():
            return issue("В этой сборке нет модели для переноса фрагментов.")
        if self.matcher is None:
            from .drag import Drag

            self.matcher = Drag(self.models)
        return self._plan(screen, mode, cancel, False)

    def advance(self, screen, cancel):
        # Human approval can take a while. Windows checks a fresh copy of
        # the actual source and destination before the first press.
        if self.at == 0.0:
            self.at = time.monotonic()
        if not self.prev or not exercise(screen) or time.monotonic() - self.at > 90:
            self.reset()
            return issue("Нужно заново проверить задачу и выбранное окно.")
        return self._plan(screen, self.kind, cancel, True)

    def _plan(self, screen, mode, cancel, advance):
        t0 = time.perf_counter()
        prev = self.prev
        self.prev = None
        result = self.matcher.solve(
            screen, mode, cancel, before=prev, allow_retry=advance and not self.retried
        )
        if cancel():
            return self._stop("Перенос остановлен.")
        if result["status"] not in ("ready", "done"):
            return self._stop(result["text"])
        n, left, kind = result["total"], result["remaining"], result["kind"]
        retry = result.get("retry", False)
        if not (
            n in (4, 9, 16)
            and 0 <= left <= n
            and len(result["pairs"]) == left
            and result["placed_match"] is True
            and result["placed"] == n - left
            and type(retry) is bool
            and kind in ("cards", "puzzle", "jigsaw")
        ):
            return self._stop("Не удалось проверить всё поле.")
        if retry and (not advance or self.retried or not left):
            return self._stop("Перенос не принят повторно. Проверь поле.")
        if advance and not (
            n == self.total
            and left == (self.left if retry else self.left - 1)
            and kind == self.kind
            and result["move_match"] is (not retry)
        ):
            return self._stop(
                "После переноса поле изменилось не так, как ожидалось. Я остановилась."
            )
        self.kind, self.total, self.left = kind, n, left
        info = {
            "kind": kind,
            "total": n,
            "left": left,
            "placed": n - left,
            "retry": retry,
            "score": result["confidence"],
            "ms": round((time.perf_counter() - t0) * 1000, 2),
        }
        if not left:
            self.reset()
            return {
                "status": "done",
                "route": "board",
                "board": info,
                "source": "board",
                "text": f"Готово. Проверила все ячейки, совпало {n} из {n}.",
            }
        first = result["pairs"][0]
        pair = tuple(
            tuple(first[k]) for k in ("start", "end", "source_box", "target_box")
        )
        if retry and pair != self.last_pair:
            return self._stop("Изменилась пара для переноса. Останавливаюсь.")
        self.last_pair = pair
        self.retried |= retry
        self.prev = screen
        action = {
            "op": 33,
            "proof": "board",
            "point": first["start"],
            "end": first["end"],
            "source_box": first["source_box"],
            "target_box": first["target_box"],
            "label": "Повторный перенос" if retry else "Перенос",
        }
        desc = {
            "puzzle": "Пазл по образцу",
            "cards": "Сортировка карточек",
            "jigsaw": "Пазл без образца",
        }[kind]
        return {
            "status": "confirm",
            "route": "board",
            "source": "board",
            "action": action,
            "board": info,
            "silent": advance,
            "text": (
                "Перенос не принят. Перепроверила поле и предлагаю повторить медленнее."
                if retry
                else f"{desc}. Осталось {left} из {n}."
                if advance
                else f"{desc}. Разреши серию из {left} переносов в ShiroBlocks. Каждый ход проверю по новому снимку."
            ),
        }
