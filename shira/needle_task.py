"""One read-only sequence of proposals for an attached ShiroNeedle window."""

from __future__ import annotations

import re
import time
import unicodedata
from pathlib import Path

# Keep spelling and case in a user-supplied query. Never turn screen text into
# instructions. Ordinary search and mail commands retain their existing routes.
_PREFIX = re.compile(
    r"^(?:(?:широ|shiro|можешь|пожалуйста|давай|попробуй)[, ]+)*", re.IGNORECASE
)
_VERB = re.compile(
    r"^(?:найди|найти|поищи|отыщи|ищи|покажи|выбери)(?:,? пожалуйста,?)? (?:мне )?",
    re.IGNORECASE,
)
_QUOTES = {"«": "»", '"': '"', "“": "”", "„": "“"}
_KINDS = {"word": "Слово", "phrase": "Выражение", "visual": "Рисунок"}
_START = "Открой «Иголку в стоге», нажми F8 в окне задания и разреши снимки."
_HELP = "Скажи «Найди по образцу», «Найди слово», «Найди фразу» или «Найди рисунок»."
_SAMPLES = {
    "по образцу",
    "по видимому образцу",
    "из рамки",
    "из верхней рамки",
    "сверху",
}


def attached(screen):
    win = screen.get("win") if isinstance(screen, dict) else None
    return bool(
        isinstance(win, dict)
        and win.get("class") == "ShiroNeedleLab"
        and str(win.get("app", "")).casefold() == "shironeedle.exe"
    )


def request_for(phrase, selected=False):
    text = " ".join(unicodedata.normalize("NFC", phrase).split()).rstrip(".!?")
    body = _PREFIX.sub("", text)
    cmd = _VERB.match(body)
    if not cmd:
        return None
    tail = body[cmd.end() :]
    key = tail.casefold()
    if re.fullmatch(r"иголку(?: в стоге(?: сена)?)?(?: по образцу)?", key):
        return "auto", ""
    if not selected and not (key.endswith("по образцу") or key.startswith("в стоге ")):
        return None
    tail = re.sub(r"^в стоге (?:сена )?", "", tail, flags=re.IGNORECASE)
    key = tail.casefold()
    if key in _SAMPLES or key in {
        "совпадение",
        "точное совпадение",
        "такой же образец",
    }:
        return "auto", ""
    visual = re.fullmatch(
        r"(?:(?:такой же|такую же|такое же|похожий) )?"
        r"(?:рисунок|картинку|объект|иллюстрацию|фигуру|изображение|кораблик)"
        r"(?: (?:по образцу|как в рамке|из рамки|сверху|на картинке))?",
        key,
    )
    if visual:
        return "visual", ""
    match = re.fullmatch(r"(слово|фразу|выражение)(?: +(.+))?", tail, re.IGNORECASE)
    if match:
        mode = "word" if match[1].casefold() == "слово" else "phrase"
        target = match[2] or ""
        if not target or target.casefold() in _SAMPLES:
            return mode, ""
    elif tail.startswith(tuple(_QUOTES)):
        mode, target = "auto", tail
    else:
        return None
    if target.startswith(tuple(_QUOTES)):
        if target[-1] != _QUOTES[target[0]]:
            return None
        target = target[1:-1]
    if not 2 <= len(target) <= 54 or not re.fullmatch(
        r"[а-яёa-z0-9_-]+(?: [а-яёa-z0-9_-]+)*", target, re.IGNORECASE
    ):
        return None
    actual = "phrase" if " " in target else "word"
    if mode not in ("auto", actual):
        return None
    return actual, target


def _issue(text, status="ask"):
    return {"status": status, "route": "needle", "source": "needle", "text": text}


class Search:
    """Hold at most one previous RGB snapshot until verification or cancellation."""

    def __init__(self, models: Path, base: Path):
        self.models = models
        self.base = base
        self.reader = None
        self.reset()

    def reset(self):
        self.before = None
        self.expiry = 0.0
        if self.reader is not None:
            self.reader.cancel()

    def expire(self):
        if self.before is not None and time.monotonic() > self.expiry:
            self.reset()

    def begin(self, screen, request, cancel):
        self.reset()
        if not attached(screen) or not screen.get("pixels"):
            return _issue(_START)
        if request is None:
            return _issue(_HELP)
        return self._step(screen, cancel, *request)

    def advance(self, screen, cancel):
        self.expire()
        if self.before is None:
            return _issue("Нет ожидаемого шага поиска. Начни заново.")
        return self._step(screen, cancel)

    def _step(self, screen, cancel, mode="auto", query=""):
        start = time.monotonic()
        before, self.before = self.before, None
        if (
            not attached(screen)
            or not screen.get("pixels")
            or screen.get("via") != "RGB"
            or screen.get("focus") != "none"
            or screen.get("protected") is not False
            or screen.get("nodes") != []
        ):
            self.reset()
            return _issue(_START)
        if self.reader is None:
            from .needle import Needle

            self.reader = Needle(self.models, self.base)
        result = self.reader.solve(
            screen, mode=mode, before=before, query=query, cancel=cancel
        )
        if cancel():
            self.reset()
            return _issue("Поиск остановлен.", "blocked")
        state = result["status"]
        if state not in {"ready", "done"}:
            self.reset()
            return _issue(result["text"], state)
        kind = result["kind"]
        page, total = result["page"], result["pages"]
        if (
            kind not in _KINDS
            or not 1 <= page <= total <= 1000
            or (before is not None and result["move_match"] is not True)
        ):
            self.reset()
            return _issue("Переход на новую страницу не подтверждён.", "blocked")
        info = {
            "kind": kind,
            "page": page,
            "pages": total,
            "step": result["step"],
            "reason": result["reason"],
            "found": result["found"],
            "move_match": result["move_match"],
            "score": result["confidence"],
            "ms": round(1000 * (time.monotonic() - start), 2),
        }
        response = {
            "route": "needle",
            "source": "needle",
            "needle": info,
            "text": result["text"],
        }
        if state == "done":
            self.reset()
            response["status"] = "done"
        else:
            self.before = screen
            self.expiry = time.monotonic() + (120 if before is None else 30)
            response.update(
                status="confirm", action=result["action"], silent=before is not None
            )
            if before is None:
                scope = (
                    f"Проверю страницы по порядку, всего их {total}. Нажму только на точное совпадение."
                    if result["step"] == "scroll"
                    else "Вижу точное совпадение. Нажму на него один раз."
                )
                response["text"] = (
                    f"{_KINDS[kind]} в верхней рамке. {scope} Для запуска нажми F10. Для остановки — F9."
                )
        return response
