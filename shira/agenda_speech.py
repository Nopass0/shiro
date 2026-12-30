"""Acoustic hints scoped to the displayed file draft. No general transcript changes.

Each pass compares the total probability of the entire utterance under
a small vocabulary of edit intents and closely related non-commands.
Cache only the public vocabulary, never the caller's transcript.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from .one_value import edits
from .race_ear import ALPHABET, trim_outer_spaces
from .race_prefix import marginal
from .slot_ear import lattice

COMMANDS = (
    (
        "read",
        "прочти черновик|прочитай черновик|озвучь черновик|прочитай текст черновика|прочитай мне черновик|прочитай черновик вслух|прочитайте черновик|прочти текст черновика|озвучь текст черновика|прочти мне черновик",
    ),
    (
        "brief",
        "сделай короче|покороче|короче|сократи|сделай покороче|сократи текст|сделай кратко|сократи черновик|напиши короче|перепиши короче|делай короче|давай короче|сделайте короче",
    ),
    ("full", "сделай подробнее|подробнее|перепиши подробнее|напиши подробнее"),
    (
        "hello",
        "добавь приветствие|верни приветствие|с приветствием|добавь в начале приветствие",
    ),
    ("plain", "убери приветствие|без приветствия|убери привет|давай без приветствия"),
    ("thanks", "добавь спасибо|поблагодари|добавь благодарность|поблагодари в конце"),
    ("remove", "убери спасибо|убери благодарность|без благодарности|без спасибо"),
    (
        "formal",
        "сделай официально|напиши официально|на вы|давай на вы|сделай повежливее|повежливее",
    ),
    ("informal", "на ты|давай на ты|сделай неформально|перепиши на ты"),
)
FORMS = tuple((phrase, tag) for tag, group in COMMANDS for phrase in group.split("|"))
BANK = dict(FORMS)
RIVALS = [
    "не читай черновик",
    "не читай",
    "не прочитай черновик",
    "не озвучивай черновик",
    "не надо читать черновик",
    "не читайте черновик",
    "не прочти черновик",
    "прочти не черновик",
    "черновик не читай",
    "кто прочитал черновик",
    "я прочитал черновик",
    "прочитаю черновик",
    "прочитала черновик",
    "прочитали черновик",
    "прочитал черновик",
    "читать черновик",
    "прочитать черновик",
    "прочитав черновик",
    "прочитай чужой черновик",
    "что за черновик",
    "какой черновик",
    "черновик",
    "покажи черновик",
    "проверь черновик",
    "отправь черновик",
    "найди черновик",
    "пиши черновик",
    "прочитай черновик потом",
    "удали черновик",
    "закрой черновик",
    "убери черновик",
    "измени черновик",
    "открой черновик",
    "сохрани черновик",
    "напиши черновик",
    "черновой",
    "прочти письмо",
    "прочитай",
    "прочитай мне",
    "озвучь",
    "прочитай текст",
    "прочитай учебник",
    "прочитай ценник",
    "прочти учебник",
    "прочитай дневник",
    "прочитай справочник",
    "прочитай сборник",
    "прочитай мне стихи",
    "прочитай заголовок",
    "прочитай вопрос",
    "прочитай новость",
    "прочти",
    "не сокращай",
    "не короче",
    "не делай короче",
    "все короче",
    "сделай не короче",
    "сделай погромче",
    "сделай громче",
    "делай громче",
    "срок короче",
    "этот путь короче",
    "погромче",
    "короче говоря",
    "спасибо",
    "не говори спасибо",
    "скажи спасибо",
    "добавь час",
    "добавь время",
    "перенеси встречу",
    "сделай кофе",
    "сделай попроще",
    "что ты",
    "а ты",
    "а вы",
    "это ты",
    "это вы",
    "мы на ты",
    "привет",
    "сделай тише",
    "потише",
    "попозже",
    "ничего",
    "прекрати",
    "хватит",
    "стой",
    "стоп",
    "отмена",
]
NAMES = tuple(BANK) + tuple(RIVALS)
TAGS = tuple(BANK.values())
NO = re.compile(
    r"\b(?:не|ни|нет|нельзя|позже|потом|кто|когда|что|почему|сначала|зачем|ли|или|если|я|стоп|отмен\w*|стой|хватит|пауза|как|был\w*|уже|прочита[юл]\w*|прочесть|прочитать|читат\w*|кроме|вместо|встреч\w*|время|звон\w*|проект\w*)\b"
)


@dataclass(frozen=True)
class Match:
    tag: str
    target: str
    excess: float
    margin: float
    distance: int
    ratio: float


def evidence(raw, y):
    if not (
        isinstance(raw, str)
        and 5 <= len(raw) <= 40
        and re.fullmatch(r"[а-яё]+(?: [а-яё]+){0,4}", raw)
        and not NO.search(raw)
        and isinstance(y, np.ndarray)
        and y.ndim == 2
        and 10 <= len(y) <= 125
        and (pair := lattice(raw, y)) is not None
    ):
        return None
    x = trim_outer_spaces(pair[0])
    if x is None:
        return None
    scores = marginal(x, NAMES, ALPHABET)
    if scores is None or not np.isfinite(scores[: len(BANK)]).any():
        return None
    winner = int(scores[: len(BANK)].argmax())
    tag, target = TAGS[winner], NAMES[winner]
    runner = max(float(s) for s, t in zip(scores, TAGS) if t != tag)
    other = max(float(scores[len(BANK) :].max()), runner)
    best = float(scores[winner])
    penalty = float(x.max(axis=1).sum(dtype=np.float64)) - best
    a, b = (q.replace("ё", "е").replace(" ", "") for q in (raw, target))
    d = edits(a, b)
    return Match(tag, target, penalty, best - other, d, d / max(len(a), len(b)))


def choose(raw, m):
    if m is None:
        return None
    if m.tag != "read" and m.distance == 0 and m.margin >= 1.0:
        return m.tag
    if m.margin < 4.0 or m.excess > 20.0:
        return None
    if m.distance > 4 or m.ratio > 0.34 or len(m.target) < 7 and m.distance:
        return None
    if m.tag == "read" and (
        m.margin < 5.0
        or m.excess > 20
        or m.ratio > 0.30
        or not raw.startswith(("проч", "озву", "почита"))
        or not raw.endswith(("вик", "вика", "вслух"))
    ):
        return None
    return m.tag


def suggest(raw, frames, net=None, *, beam=True):
    """Extend the fixed bank only on a matching local acoustic trace."""
    if (
        not isinstance(raw, str)
        or not isinstance(frames, (list, tuple))
        or not 1 <= len(frames) <= (18 if net is not None else 12)
    ):
        return None
    if any(not isinstance(row, np.ndarray) or row.shape != (10, 35) for row in frames):
        return None
    short = (
        len(frames) <= 12
        and 5 <= len(raw) <= 40
        and re.fullmatch(r"[а-яё]+(?: [а-яё]+){0,4}", raw)
    )
    if not short and (net is None or not 4 <= len(raw) <= 72):
        return None
    y = np.concatenate(frames)
    if lattice(raw, y) is None:
        return None
    e = evidence(raw, y) if short else None
    tag = choose(raw, e)
    if tag == "read":
        from .draft_intent import READ_FORM, ending_ok

        # Adjacent Russian words can collapse into a single CTC word.
        # Accept a complete imperative glued to a short draft determiner
        # or the object itself. Never guess over a verb suffix.
        word = raw.split()[0]
        verb = READ_FORM.fullmatch(word) or any(
            word.endswith(suffix) and READ_FORM.fullmatch(word[: -len(suffix)])
            for suffix in ("этот", "это", "мне", "текст", "черновик")
        )
        if not verb or not ending_ok(raw, y):
            return "repeat"
    if tag:
        return tag
    if net is not None and not NO.search(raw):
        from .draft_intent import learned

        extension = learned(net, raw, y, beam=beam)
        uncertain_read = (
            extension == "read"
            and e is not None
            and e.tag == "read"
            and e.distance <= 1
            and e.margin < 5.0
        )
        if extension and not uncertain_read:
            return extension
    if not short:
        return None
    # An uncertain short command should leave the visible card in place.
    # This tag cannot initiate either playback or an edit.
    if re.search(
        r"\b(?:проч\w*|озвуч\w*|короче|сократ\w*|приветств\w*|поблагодар\w*|покороче|подробнее|пократче)\b",
        raw,
    ) and not re.search(
        r"\b(?:где|когда|кто|что|как|како\w*|проект\w*|покажи|найд\w*|состав\w*|сколько|почему|закрой|номер|файл)\b",
        raw,
    ):
        return "repeat"
    if e and e.excess < 14 and e.distance <= 3 and e.ratio <= 0.32 and e.margin >= 0:
        return "repeat"
    return None
