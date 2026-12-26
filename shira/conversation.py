"""Russian speaker roles, bounded response shaping and cooperative CPU cancellation.

Nothing in this module parses actions. It has no I/O and stores no user profile.
"""

from __future__ import annotations

import ctypes as ct
import re

from .affect import DELIVERY, PLAYFUL
from .draft_data import END, PAD, chat_prompt
from .language import QUOTES

SYSTEM = (
    "Ты — Широ, виртуальная помощница. С собеседником на «ты», о себе в женском роде. "
    "Отвечай на последнюю реплику по-русски, кратко и естественно, в одной-двух фразах. "
    "Учитывай уточнения. Не придумывай личный опыт и результаты действий."
)
PROFILE = (
    "Сведения о тебе: Широ — имя виртуальной помощницы на компьютере. "
    "У неё нет тела, чувств или человеческого опыта.\n"
)
SECOND_PERSON = re.compile(
    r"\b(?:ты|теб[ея]|тобо[йю]|тво(?:[йяю]|[её](?:го|му|м|й|ю)?|и(?:х|м|ми)?)|сама|самой)\b",
    re.IGNORECASE,
)
CORRECTION = re.compile(
    r"^(?:поправ\w*|ошиб\w*|я (?:ошиб\w*|передум\w*)|вместо|отмени\w*|"
    r"измени\w*|уточн\w*|нет|давай лучше|замени\w*)\b",
    re.IGNORECASE,
)

# Only the worker's finite set of delivery hints can become a cue after the
# assistant header. Unrecognized text always remains in the user message.
DELIVERY_CUES = {desc: label for _, _, label, desc in DELIVERY.values()}
DELIVERY_CUES.update({desc: "игриво" for desc in PLAYFUL.values()})
DELIVERY_CUES.update(
    {
        DELIVERY["neutral"][-1]: "",
        "Говори спокойно и мягко.": "спокойно",
        "Ответь по существу, без шуток и восклицаний.": "серьёзно",
    }
)
REPEAT = re.compile(
    r"\b(?:повтор(?:и|ите|ить)|дословн\w*|цитир\w*|без изменений|как есть)\b",
    re.IGNORECASE,
)
REPHRASE = re.compile(
    r"\b(?:не (?:надо )?(?:повтор|цитир)\w*|без повтор\w*|иначе|другими словами|"
    r"по-другому|перефраз\w*)\b",
    re.IGNORECASE,
)
ALTERNATIVE = re.compile(
    r"^(?:ещ[её]|попробуй снова|другой вариант)[.?!]*$|\b(?:ещ[её] (?:один|одн\w*|вариант\w*|пример\w*|иде\w*)|совсем друго\w*|"
    r"друг\w* (?:смысл\w*|пример\w*|иде\w*|вариант\w*|ответ\w*|шутк\w*)|"
    r"не (?:используй|бери) (?:те же )?слов\w*)\b",
    re.IGNORECASE,
)
KEEP_FORM = re.compile(
    r"\b(?:(?:с |под |в )?(?:тем|той|теми|таким|такой|такими) же "
    r"(?:слов|имен|назван|начал|фраз|букв|форм|строк)\w*|"
    r"(?:оставь|сохрани|не меняй|обязательно используй|должн\w* быть) "
    r"(?:то же |ту же |те же |это |эту )?(?:слов|имя|назван|начал|фраз|форм|букв|строк)\w*)\b",
    re.IGNORECASE,
)
EXTENDED = re.compile(
    r"\b(?:подробн\w*|развернут\w*|развёрнут\w*|пошагов\w*|пункт\w*|"
    r"спис\w*|пример\w*|план\w*|истори\w*|рассказ\w*|стих\w*|код\w*|таблиц\w*|"
    r"несколько|три|четыре|пять|шесть|семь|восемь|девять|десять|[3-9]|\d{2,})\b",
    re.IGNORECASE,
)


def split_delivery(query):
    first, sep, body = query.partition("\n")
    if sep and body.strip() and first in DELIVERY_CUES:
        return DELIVERY_CUES[first], body
    return "", query


def assistant(cue):
    return f"Широ ({cue}):" if cue else "Широ:"


def user(body):
    """Keep role hints local to the turn. No entity or biography is inferred."""
    spoken = QUOTES.sub(" ", body).strip()
    profile = PROFILE if SECOND_PERSON.search(spoken) else ""
    label = "Уточнение собеседника: " if CORRECTION.match(spoken) else "Собеседник: "
    return profile + label + body


def render(text, context, history, cues):
    """Create a single ChatML turn using only the supplied history and notes."""
    rows = []
    for (role, body), cue in zip(history, cues, strict=True):
        if role == "user":
            rows.append(("user", user(body)))
        elif role == "assistant":
            rows.append(("assistant", assistant(cue) + " " + body))
    cue, query = split_delivery(text)
    return chat_prompt(user(query), context, rows, system=SYSTEM) + assistant(cue)


def prompt(engine, query, context, history, length, previous, hints):
    """Preserve delivery on a cache hit, never reinstate an old user turn.

    A previous hint may only survive if *all* previous model input tokens and
    the visible reply match. Truncated history, edited replies and unprovided
    memory notes therefore invalidate the old context. The caller still
    checks the actual recurrent state position before reusing it.
    """
    h = [(r, t) for r, t in history[-8:] if r in ("user", "assistant")]
    cue, _ = split_delivery(query)
    room = engine.context - length - 4
    current = ("", cue)
    if h and len(h) == len(hints) and previous:
        ids = engine.tokenize(render(query, context, h, hints))
        if (
            len(ids) <= room
            and len(ids) > len(previous)
            and ids[: len(previous)] == previous
        ):
            return ids, hints + current, h
    while True:
        empty = ("",) * len(h)
        ids = engine.tokenize(render(query, context, h, empty))
        if len(ids) <= room:
            return ids, empty + current, h
        if h:
            h = h[1:]
            while h and h[0][0] != "user":
                h = h[1:]
        elif context:
            context = context[len(context) // 2 + 1 :]
        else:
            raise ValueError("Запрос слишком длинный. Раздели его на несколько частей.")


def winner(logits):
    normal = int(logits[:PAD].argmax())
    return normal if logits[normal] > max(logits[END], logits[PAD]) else END


class Response:
    """Sparse n-gram discounts applied identically at anchors and verifier rows.

    No token is forced. A name, an explicit quotation or highly probable wording
    can still be repeated. The current user's vocabulary is never penalized.
    """

    def __init__(self, engine, query, history, length):
        _, body = split_delivery(query)
        self.repeat = bool(REPEAT.search(body) and not REPHRASE.search(body))
        self.extended = bool(EXTENDED.search(body) or body.count("?") > 1)
        self.length = length
        self.index = {}
        self.openings = {}
        vary = bool(
            (REPHRASE.search(body) or ALTERNATIVE.search(body))
            and not KEEP_FORM.search(body)
            and not QUOTES.search(body)
        )
        if not self.repeat:
            for role, text in history:
                if role == "assistant":
                    ids = engine.tokenize(" " + text.strip())
                    if vary:
                        for i, token in enumerate(ids[:6]):
                            self.openings.setdefault(tuple(ids[:i]), set()).add(token)
                    for i in range(3, len(ids)):
                        for k in (3, 6):
                            if i >= k:
                                self.index.setdefault(tuple(ids[i - k : i]), set()).add(
                                    ids[i]
                                )
        self.ends = {
            t[-1]
            for s in (
                ".",
                "?",
                "!",
                "…",
                ".\n",
                "!\n",
                "?\n",
                ".\n\n",
                "!\n\n",
                "?\n\n",
            )
            if (t := engine.tokenize(s))
        }

    def choose(self, logits, out):
        if not out and not self.openings:
            return winner(logits)
        stop = float(max(logits[END], logits[PAD]))
        # Prefer complete voice turns over starting a new clause at the cap.
        if out and out[-1] in self.ends and not self.repeat:
            left = self.length - len(out)
            if left < 18:
                stop += 6.0
            elif not self.extended and len(out) >= 22:
                stop += min(8.0, 1.6 + (len(out) - 22) * 0.17)
        chosen = int(logits[:PAD].argmax())
        if stop >= logits[chosen]:
            return END
        if self.repeat or (len(out) < 3 and not self.openings):
            return chosen
        penalties = {}
        if len(out) < 6:
            for token in self.openings.get(tuple(out), ()):
                penalties[token] = 2.4 if not out else 4.0
        for k, amount in ((3, 1.4), (6, 4.4)):
            if len(out) >= k:
                for tok in self.index.get(tuple(out[-k:]), ()):
                    penalties[tok] = max(amount, penalties.get(tok, 0.0))
        if len(out) >= 8:
            # Check the verified history and the tentative tokens in the same
            # block without committing any state on a rejected proposal.
            for j in range(len(out) - 5):
                if out[j : j + 5] == out[-5:]:
                    penalties[out[j + 5]] = 6.0
        if chosen not in penalties:
            return chosen
        scores = logits[:PAD].copy()
        for tok, cost in penalties.items():
            if tok < PAD:
                scores[tok] -= cost
        other = int(scores.argmax())
        if scores[other] > stop:
            return other
        # Varying an opening should never be the reason to emit an empty
        # answer or a single punctuation token instead of a sentence.
        return chosen if len(out) < 3 else END


class Interrupt:
    """Install the pinned llama.cpp CPU cancellation hook for one call.

    A newer request invalidates the current serial on the worker's input
    thread. The CPU backend can then stop *inside* a long llama_decode. Keep
    the callback alive until it has been removed, including on errors.
    """

    def __init__(self, engine, cancel):
        self.engine = engine
        self.cancel = cancel
        self.aborted = False
        self.failure = None
        self.install = None
        self.callback = None

    def _check(self, _):
        if not self.aborted:
            try:
                self.aborted = bool(self.cancel())
            except BaseException as exc:  # noqa: BLE001 -- re-raise outside the C callback
                self.failure = exc
                self.aborted = True
        return self.aborted

    def __enter__(self):
        if self.cancel and self.engine.backend == "cpu":
            self.install = getattr(
                getattr(self.engine, "api", None), "llama_set_abort_callback", None
            )
            if self.install is not None:
                self.install.argtypes = (ct.c_void_p, ct.c_void_p, ct.c_void_p)
                self.install.restype = None
                self.callback = ct.CFUNCTYPE(ct.c_bool, ct.c_void_p)(self._check)
                self.install(self.engine.ctx, self.callback, None)
        return self

    def __exit__(self, *exc):
        if self.install is not None:
            self.install(self.engine.ctx, None, None)
            self.callback = None
        if self.failure is not None:
            raise self.failure
        return False
