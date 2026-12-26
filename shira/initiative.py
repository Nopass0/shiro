"""Opt-in, local suggestions. No timers, applications, capture or speech APIs.

Only the caller knows whether a person is busy, an unfinished local task can
be mentioned, or a separate practice mode is enabled. A suggestion grants no
permission. The user can request an opinion with background suggestions off.
"""

from __future__ import annotations

import math
import re
import threading
import time
from pathlib import Path

from .affect import (
    DELIVERY,
    GENTLE,
    HALT,
    URGENT,
    load_preferences,
    masked,
    save_preferences,
)
from .memory import sensitive

ACTIVITIES = ("chess", "reflex", "arc", "mosaic")
OUTCOMES = ("success", "failure", "pending", "blocked", "cancelled")
IDLE = 120.0
INTERVAL = 900.0
SNOOZE = 1800.0
RATE_WINDOW = 300.0
# Two independent Beta(1, 1) models per activity. Never equate a lost game
# with a negative vote. Halve each pair separately at the sample limit.
LIMIT = 32
EMPTY = (0,) * (4 * len(ACTIVITIES))
LIMITS = ((0, LIMIT),) * len(EMPTY)
SAFE_INTENTS = tuple(
    DELIVERY[kind][2]
    for kind in (
        "neutral",
        "warm",
        "play",
        "explore",
        "praise",
        "victory",
        "calling",
        "again",
        "challenge",
        "success",
        "relief",
        "puzzle",
        "game",
        "task",
    )
) + ("сдержанно", "озорно")
STOP = re.compile(
    r"^(?:широ )?(?:не (?:беспокой|отвлекай|мешай|предлагай|приставай)"
    r"|оставь меня в покое|выключи инициативу|больше не надо|помолчи)\b"
)
LATER = re.compile(
    r"^(?:широ )?(?:не сейчас|позже|потом|давай потом|подожди|пока не надо"
    r"|сделаем паузу|я занят[а]?)(?: пожалуйста)?$"
)

# Preferred energy, focus, name after "выбрала", invitation and purpose.
OPTIONS = (
    (
        0.44,
        0.89,
        "шахматы",
        "Сыграем в шахматы?",
        "Можно обдумать несколько ходов вперёд.",
    ),
    (
        0.86,
        0.46,
        "тренировку реакции",
        "Проверим реакцию?",
        "Для этого хватит одного короткого раунда.",
    ),
    (
        0.55,
        0.62,
        "задачу на закономерности",
        "Попробуем одну задачу ARC?",
        "Мне интересно найти правило по нескольким примерам.",
    ),
    (
        0.28,
        0.19,
        "мозаику",
        "Соберём мозаику?",
        "Можно подбирать детали в своём темпе.",
    ),
)


def _number(value):
    if type(value) not in (int, float) or not -1.0e15 <= value <= 1.0e15:
        raise ValueError("expected a finite number")
    return float(value)


def _context(mood):
    """Accept a fresh Affect snapshot. Unknown or malformed input stays quiet."""
    if not isinstance(mood, dict) or not isinstance(mood.get("expression"), dict):
        return None
    try:
        energy, focus, novelty, valence = (
            _number(mood[key]) for key in ("energy", "focus", "novelty", "valence")
        )
    except (KeyError, ValueError, OverflowError):
        return None
    if (
        not 0 <= energy <= 1
        or not 0 <= focus <= 1
        or not -1 <= valence <= 1
        or not 0 <= novelty < 0.25
        or mood.get("mood") not in ("ровно", "спокойно", "сосредоточенно", "радостно")
        or mood.get("persona") not in ("auto", "playful", "serious")
        or mood["expression"].get("intent") not in SAFE_INTENTS
    ):
        return None
    return energy, focus, valence, mood["persona"]


def _result(kind, text, reason, activity=None):
    return {
        "kind": kind,
        "activity": activity,
        "text": text + " " + reason,
        "reason": reason,
    }


def _update(counts, index, positive):
    result = list(counts)
    if result[index] + result[index + 1] >= LIMIT:
        result[index] //= 2
        result[index + 1] //= 2
    result[index + int(not positive)] += 1
    return tuple(result)


class Initiative:
    """One owner per settings file. Optional storage contains only 16 counts."""

    def __init__(self, models: Path, *, path: Path | None = None, clock=time.monotonic):
        # The encoder and its weights belong to Affect, whose view is supplied
        # by the caller. Reuse it rather than loading another copy for idle ticks.
        del models
        self.path = None if path is None else Path(path)
        self._clock = clock
        self._lock = threading.Lock()
        self._updates = threading.Lock()
        self._counts = load_preferences(self.path, defaults=EMPTY, limits=LIMITS)
        if any(sum(self._counts[i : i + 2]) > LIMIT for i in range(0, len(EMPTY), 2)):
            self._counts = EMPTY
        self.reset()

    def _clear(self):
        self._enabled = self._armed = self._pending = False
        self._last = self._failed_at = self._failed_activity = None
        self._available = self._blocked = self._unfinished = self._break = -math.inf
        self._recent = None

    def reset(self):
        """Clear the session. Explicit feedback('reset') also erases learning."""
        with self._updates, self._lock:
            self._clear()
            self._t = self._ready = self._pause = self._due = -math.inf
            self._history = []
            return self._status()

    def _time(self, now):
        self._t = max(self._t, _number(self._clock() if now is None else now))
        return self._t

    def _status(self):
        live = self._last and self._t < self._available
        return {
            "enabled": self._enabled,
            "learned": any(self._counts),
            "last": self._last.copy() if self._last else None,
            "selected": self._last["activity"]
            if live and self._enabled and self._t >= self._pause
            else None,
            "can_undo": bool(self._history),
            "paused": self._enabled and self._t < self._pause,
        }

    def state(self, *, now=None):
        with self._lock:
            self._time(now)
            return self._status()

    def next_tick(self, *, now=None):
        """Minimum delay for the owner. None means wait for another human turn."""
        with self._lock:
            t = self._time(now)
            if not self._enabled or not self._armed:
                return None
            return math.ceil(max(0, max(self._ready, self._due, self._pause) - t))

    def enable(self, value: bool, *, now=None):
        if type(value) is not bool:
            raise ValueError("expected boolean")
        with self._lock:
            t = self._time(now)
            if not value:
                self._clear()
            elif not self._enabled:
                self._last = self._recent = None
                self._available = -math.inf
                self._enabled = self._armed = True
                self._ready = t + IDLE
            return self._status()

    def stop(self, *, now=None):
        """F9 also revokes the selected suggestion. Never wait on file I/O."""
        return self.enable(False, now=now)

    def _defer(self, t):
        self._pause = max(self._pause, t + SNOOZE)
        self._available = -math.inf
        self._armed = False

    def observe(
        self, text="", *, activity=None, outcome=None, unfinished=None, now=None
    ):
        """One completed human turn and/or trusted result. Never inspect a window."""
        if not isinstance(text, str) or len(text) > 4096:
            raise ValueError("invalid turn")
        if unfinished is not None and type(unfinished) is not bool:
            raise ValueError("expected boolean")
        if isinstance(outcome, bool):
            outcome = "success" if outcome else "failure"
        if outcome is not None and outcome not in OUTCOMES:
            raise ValueError("unknown outcome")
        # Keep only the canonical enum even if a caller passes an unknown label.
        index = (
            ACTIVITIES.index(activity)
            if isinstance(activity, str) and activity in ACTIVITIES
            else None
        )
        turn = masked(text) if text.strip() else ""
        with self._updates:
            with self._lock:
                t = self._time(now)
                if turn or outcome:
                    self._ready = t + IDLE
                same_activity = (
                    self._last
                    and index is not None
                    and self._last["activity"] == ACTIVITIES[index]
                    and outcome in ("success", "failure")
                )
                if turn or (outcome and not same_activity):
                    self._available = -math.inf
                if LATER.fullmatch(turn):
                    self._defer(t)
                    return self._status()
                if HALT.match(turn) or STOP.match(turn):
                    self._clear()
                    return self._status()
                if turn:
                    self._armed = self._enabled
                    if sensitive(text) or URGENT.search(turn) or GENTLE.search(turn):
                        self._blocked = t + RATE_WINDOW
                        self._armed = False
                        return self._status()
                if outcome == "cancelled":
                    self._pending = self._armed = False
                    self._unfinished = self._break = -math.inf
                    self._failed_at = None
                    return self._status()
                if outcome is not None:
                    self._pending = outcome == "pending"
                elif unfinished is not None:
                    # A fresh planner verdict supersedes the previous approval.
                    self._pending = False
                if outcome == "blocked":
                    self._blocked = t + RATE_WINDOW
                    self._unfinished = -math.inf
                    self._armed = False
                if outcome == "failure":
                    if (
                        self._failed_at is not None
                        and t - self._failed_at <= 180
                        and self._failed_activity == index
                    ):
                        self._break = t + RATE_WINDOW
                    self._failed_at, self._failed_activity = t, index
                elif outcome == "success":
                    self._failed_at = None
                    self._blocked = self._break = -math.inf
                    if index is None:
                        self._unfinished = -math.inf
                if unfinished is not None and outcome != "blocked":
                    self._unfinished = t + SNOOZE if unfinished else -math.inf
                if not (
                    self._enabled
                    and index is not None
                    and outcome in ("success", "failure")
                ):
                    return self._status()
                counts = _update(self._counts, 4 * index + 2, outcome == "success")
            # Serialize writers, but don't hold the decision lock during disk I/O.
            save_preferences(self.path, counts)
            with self._lock:
                self._counts = counts
                return self._status()

    def feedback(self, value, *, now=None):
        """Only a fresh recommendation accepts one rating. Undo preserves outcomes."""
        with self._updates:
            with self._lock:
                t = self._time(now)
                counts, history = self._counts, self._history
                last = self._last
                if value == "later":
                    self._defer(t)
                    return self._status()
                if value == "reset":
                    counts, history = EMPTY, []
                elif value == "undo":
                    if not history:
                        return self._status()
                    i, pair = history[-1]
                    counts = counts[:i] + pair + counts[i + 2 :]
                    history = history[:-1]
                elif value in ("like", "dislike"):
                    if not last or t >= self._available or not last["activity"]:
                        return self._status()
                    i = 4 * ACTIVITIES.index(last["activity"])
                    history = history[-15:] + [(i, counts[i : i + 2])]
                    counts = _update(counts, i, value == "like")
                else:
                    raise ValueError("unknown initiative preference")
            save_preferences(self.path, counts)
            with self._lock:
                self._counts, self._history = counts, history
                if value == "reset":
                    self._last = self._recent = None
                if last is self._last:
                    self._available = -math.inf
                return self._status()

    def _suggest(self, context, t, explicit):
        energy, focus, valence, persona = context
        choices = []
        for i, (e, f, _, _, _) in enumerate(OPTIONS):
            likes, dislikes, wins, losses = self._counts[4 * i : 4 * i + 4]
            if dislikes > likes:
                continue
            approval = (1 + likes) / (2 + likes + dislikes)
            ability = (1 + wins) / (2 + wins + losses)
            fit = 1 - 0.6 * abs(energy - e) - 0.4 * abs(focus - f)
            score = 0.62 * approval + 0.18 * ability + 0.24 * fit
            if persona == "serious" and i in (0, 2):
                score += 0.055
            if persona == "playful" and i == 1:
                score += 0.08
            if i == 3:
                score += 0.06 * max(0, -valence)
            if self._recent and self._recent[0] == i:
                score -= 0.07 * math.exp(-(t - self._recent[1]) / 3600)
            choices.append((score, i))
        if not choices:
            return None
        _, i = max(choices)
        _, _, name, invitation, reason = OPTIONS[i]
        likes, dislikes, wins, losses = self._counts[4 * i : 4 * i + 4]
        if likes > dislikes:
            reason = "Тебе уже нравилась эта идея."
        elif wins > losses:
            reason = "В этом упражнении уже были удачные попытки."
        opening = "Я бы выбрала " + name + "." if explicit else invitation
        self._recent = i, t
        return _result("suggestion", opening, reason, ACTIVITIES[i])

    def _propose(self, context, t, explicit):
        if self._pending:
            if not explicit:
                return None
            proposal = _result(
                "pause",
                "Я бы не продолжала без проверки.",
                "Сначала нужно разобраться с прошлым шагом.",
            )
        elif context is None or t < self._blocked:
            if not explicit:
                return None
            proposal = _result(
                "pause",
                "Я бы пока отложила игры.",
                "Сейчас лучше не отвлекаться.",
            )
        elif t < self._break:
            proposal = _result(
                "pause",
                "Давай сделаем паузу?",
                "Несколько попыток подряд не удались.",
            )
        elif self._unfinished > t and not explicit:
            proposal = _result(
                "reminder",
                "Вернёмся к задаче или оставим её на потом?",
                "У нас остался незавершённый шаг.",
            )
            self._unfinished = -math.inf
        else:
            proposal = self._suggest(context, t, explicit)
            if proposal is None:
                self._armed = False
                if not explicit:
                    return None
                proposal = _result(
                    "pause",
                    "Не буду повторять старые предложения.",
                    "Судя по оценкам, эти занятия не подошли.",
                )
        self._last = proposal
        self._available = t + RATE_WINDOW if proposal["activity"] else -math.inf
        self._armed = False
        self._due = t + INTERVAL
        return proposal.copy()

    def opinion(self, mood, *, now=None):
        """An explicit request works even if unsolicited suggestions are disabled."""
        with self._lock:
            return self._propose(_context(mood), self._time(now), True)

    def tick(self, mood, *, idle_s, busy=False, now=None):
        """At most one proposal per quiet spell. No unattended periodic loop."""
        if type(busy) is not bool or _number(idle_s) < 0:
            raise ValueError("invalid idle state")
        with self._lock:
            t = self._time(now)
            if not self._enabled:
                return None
            context = _context(mood)
            if busy or context is None:
                self._available = -math.inf
                self._ready = t + IDLE
                return None
            if (
                not self._armed
                or idle_s < IDLE
                or t < max(self._ready, self._due, self._pause)
            ):
                return None
            return self._propose(context, t, False)
