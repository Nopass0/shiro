"""Intents for the small, local draft overlay. Never decodes an action string."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

ACTIONS = (
    "reject",
    "read",
    "brief",
    "full",
    "hello",
    "plain",
    "thanks",
    "remove",
    "formal",
    "informal",
)
SIZE = 2048
D = 24
FILENAME = "draft_intent.npz"
ALPHABET = " абвгдеёжзийклмнопрстуфхцчшщъыьэюя^$"
TABLE = {c: i + 1 for i, c in enumerate(ALPHABET)}


def normalize(text):
    if not isinstance(text, str) or not 2 <= len(text) <= 112:
        return ""
    s = " ".join(text.lower().replace("ё", "е").strip(" .,?!").split())
    return (
        s if 4 <= len(s) <= 86 and re.fullmatch(r"[а-я]+(?: [а-я]+){0,10}", s) else ""
    )


def indices(s):
    """All two-, three- and four-character windows. No corpus vocabulary."""
    chars = [TABLE[c] for c in "^" + s + "$"]
    ids = []
    for pos in range(len(chars) - 1):
        h = chars[pos]
        for v in chars[pos + 1 : pos + 4]:
            h = h * 41 + v
            # Multiplicative hash, then a high-bit bucket for each window.
            ids.append(((h * 2654435761) & 0xFFFFFFFF) >> 21)
    return ids


class Intent:
    def __init__(self, path):
        with np.load(Path(path), allow_pickle=False) as pack:
            if tuple(pack["tags"].tolist()) != ACTIONS or pack["rev"].item() != 1:
                raise ValueError("Unrecognized draft intent")
            for key, shape in [
                ("table", (SIZE, D)),
                ("bias", (D,)),
                ("head", (D, len(ACTIONS))),
                ("end", (len(ACTIONS),)),
            ]:
                x = pack[key]
                if (
                    x.dtype not in (np.float32, np.float16)
                    or x.shape != shape
                    or not np.isfinite(x).all()
                    or np.abs(x).max() >= 100
                ):
                    raise ValueError("Invalid draft intent weights")
                setattr(self, key, x.astype(np.float32))

    def probabilities(self, phrases):
        if not 1 <= len(phrases) <= 16:
            raise ValueError("Invalid speech alternatives")
        flat = []
        lengths = []
        for raw in phrases:
            s = normalize(raw)
            if not s:
                raise ValueError("No words")
            ids = indices(s)
            lengths.append(len(ids))
            flat.extend(ids)
        start = np.cumsum([0] + lengths[:-1], dtype=np.intp)
        h = np.add.reduceat(self.table[flat], start, axis=0) / np.sqrt(
            np.asarray(lengths, dtype="f")[:, None]
        )
        z = np.maximum(0.0, h + self.bias) @ self.head + self.end
        p = np.exp(z - z.max(axis=1, keepdims=True))
        return p / p.sum(axis=1, keepdims=True)

    def score(self, text):
        s = normalize(text)
        if not s:
            return "reject", 1.0
        p = self.probabilities([s])[0]
        j = int(p.argmax())
        return ACTIONS[j], float(p[j])


# A grammatical negative, report, delayed request or conflicting word is
# evidence *against* executing a heard request, even at high model confidence.
SCOPE = re.compile(
    r"\b(?:нет|не|ни|никогда|стой|стоп|пауза|хватит|отмен\w*|позже|завтра|потом|уже|я|кто|где|когда|что|сказал\w*|спросил\w*|лишний|или|кроме|почему|как|сколько|врем\w*|голос\w*|отправ\w*|перешл\w*|сохран\w*|добавил\w*|покажи|найди|скопируй|проект\w*|встреч\w*|час\w*|дат\w*|минут\w*|звон\w*|парол\w*|раньше|срок\w*|номер\w*)\b"
)
READ_FORM = re.compile(
    r"(?:прочитай(?:те)?|прочти(?:те)?|озвучь(?:те)?|зачитай(?:те)?|прочтите|почитай|читай(?:те)?)"
)
AFFIX = frozenset(
    [
        "сейчас",
        "тогда",
        "ладно",
        "широ",
        "шеро",
        "шира",
        "пожалуйста",
        "мне",
        "весь",
        "полностью",
        "тут",
        "целиком",
        "можешь",
        "мой",
        "этот",
        "наш",
        "текст",
        "черновика",
        "вариант",
        "сначала",
        "вслух",
        "еще",
        "раз",
        "здесь",
        "готовый",
        "давай",
        "теперь",
    ]
)
CORES = tuple(
    re.compile(r"\b(?:" + pattern + r")\b")
    for pattern in (
        r"(?!)",
        r"(?!)",
        r"покороче|короче|по?кратче|пократче|сократи\w*|сократ\w*|сожм\w*|ужм\w*|кратк\w*|лаконичн\w*|коротк\w*|двух словах|одн\w+ (?:предложен\w*|фраз\w*|строч\w*|строк\w*)",
        r"подробн\w*|поподробн\w*|разверн\w*|полн\w*|подлиннее|длиннее|длинн\w*|распиши|детал\w*",
        r"привет\w*|здравствуй\w*|поздоров\w*|попривет\w*",
        r"привет\w*|здравствуй\w*|поздоров\w*",
        r"спасибо|благодарност\w*|поблагодар\w*|благодарю",
        r"спасибо|благодарност\w*|благодарю",
        r"на вы|формальн\w*|вежлив\w*|повежлив\w*|официальн\w*|делов\w*",
        r"на ты|по дружески|дружелюб\w*|дружеск\w*|неформальн\w*|без официоза|без формальностей|менее официальн\w*|менее формальн\w*",
    )
)
MINUS = re.compile(
    r"\b(?:удал\w*|убер\w*|вычеркн\w*|без|лишн\w*|сотр\w*|выкин\w*|опуст\w*|пропуст\w*|исключи\w*)\b"
)
PLUS = re.compile(
    r"\b(?:добав\w*|встав\w*|допиш\w*|постав\w*|остав\w*|приветствием|поблагодар\w*|поздоров\w*|попривет\w*|напиш\w*|впиш\w*|припиш\w*|внес\w*|верн\w*|начн\w*|в конце|в начале|начал\w*|закончи\w*|заверш\w*)\b"
)


def clear_read(s):
    """Require both a command verb and an explicit local draft."""
    words = s.split()
    if not 2 <= len(words) <= 8 or not ({"черновик", "черновика"} & set(words)):
        return False
    verbs = sum(bool(READ_FORM.fullmatch(w)) for w in words)
    return (
        verbs == 1
        and ("черновик" in words or "текст черновика" in s)
        and all(w == "черновик" or w in AFFIX or READ_FORM.fullmatch(w) for w in words)
        and "черновик прочита" not in s
    )


def consensus(net, raw, y):
    from .letter_beam import paths, text

    options = [(raw, 0.0)]
    for seq, score in paths(y, width=7):
        line = normalize(text(seq))
        if line and line != raw and score >= -4.0:
            options.append((line, score))
    p = net.probabilities([s for s, _ in options])
    alpha = np.exp(np.array([v for _, v in options]))
    alpha /= alpha.sum()
    result = alpha @ p
    # Any well-supported contrary instruction can prevent a read. No ASR
    # alternative may add permission that is absent from the actual text.
    veto = any(
        mass >= 0.06 and SCOPE.search(s)
        for mass, (s, _) in zip(alpha, options, strict=True)
    )
    k = int(result.argmax())
    if veto or k != int(p[0].argmax()):
        return "reject", 0.0
    return ACTIONS[k], float(result[k])


def read_margin(raw, y):
    """Test nearby statements, past tense, and a leading denial in the lattice."""
    from .one_value import score_ctc
    from .race_ear import trim_outer_spaces

    forms = {
        "прочитай": (
            "прочитаю",
            "прочитал",
            "прочитала",
            "прочитали",
            "прочитать",
            "прочитаем",
            "не прочитай",
        ),
        "прочитайте": ("прочитали", "прочитать", "не прочитайте"),
        "прочти": ("почти", "прочту", "прочесть", "не прочти"),
        "прочтите": ("прочли", "прочтут", "не прочтите"),
        "озвучь": ("озвучил", "озвучила", "озвучу", "озвучить", "не озвучь"),
        "озвучьте": ("озвучить", "озвучили", "не озвучьте"),
        "зачитай": ("зачитаю", "зачитал", "зачитать", "не зачитай"),
        "зачитайте": ("зачитали", "зачитать", "не зачитайте"),
        "почитай": ("почитаю", "почитать", "не читай"),
        "читай": ("читаю", "читать", "не читай"),
        "читайте": ("читают", "читать", "не читайте"),
    }
    parts = raw.split()
    verb = next((w for w in parts if w in forms), None)
    if verb is None:
        return -np.inf
    pos = parts.index(verb)
    neighbors = [" ".join(parts[:pos] + [w] + parts[pos + 1 :]) for w in forms[verb]]
    if "черновик" in parts:
        neighbors.extend(
            raw.replace("черновик", t, 1)
            for t in (
                "черновики",
                "учебник",
                "дневник",
                "чужой черновик",
                "другой черновик",
            )
        )
    scores = trim_outer_spaces(y)
    if scores is None:
        return -np.inf
    v = score_ctc(scores, [raw, *neighbors])
    return float(v[0] - v[1:].max()) if np.isfinite(v[0]) else -np.inf


def read_evidence(raw, y):
    if not ending_ok(raw, y):
        return False
    margin = read_margin(raw, y)
    if margin >= 4.5:
        return True
    # For a clearly scoped command like «озвучь этот черновик», allow a
    # borderline verb ending only if a competing imperative beats the
    # indicative. Keep the *original* transcript and the independent vote.
    if (
        margin < 3.25
        or "озвучь" not in raw.split()
        or not ({"этот", "мой", "наш"} & set(raw.split()))
    ):
        return False
    from .one_value import score_ctc
    from .race_ear import trim_outer_spaces

    x = trim_outer_spaces(y)
    if x is None:
        return False
    a, b, c, d = score_ctc(
        x,
        [
            raw.replace("озвучь", w, 1)
            for w in ("озвучи", "озвучу", "озвучил", "не озвучь")
        ],
    )
    return bool(a > b + 0.5 and a > c + 1.5 and a > d + 1.5)


def ending_ok(raw, y):
    """Veto a statement even when CTC has deleted the final vowel."""
    from .slot_ear import ALPHABET, lattice

    split = raw.split()
    if not split:
        return False
    if re.search(
        r"\b(?:озвуч(?:и\w*|у\w*|ат)|прочита(?:л\w*|ю\w*|ем|ть|ет|в)|чита(?:л\w*|ю\w*|ем|ть|ет)|зачита(?:л\w*|ю\w*|ем|ть|ет))\b",
        raw,
    ):
        return False
    for m in re.finditer(
        r"\b(?:про|за|по)?читай(?=\b|этот|это|мне|текст|черновик)", raw
    ):
        pair = lattice(raw, y)
        if pair is None:
            return False
        x, points = pair
        end = x[points[m.end() - 1]]
        # If ю is the next letter after й, and their log ratio is small,
        # «прочитаю» cannot be distinguished confidently from «прочитай».
        rival = ALPHABET.index("ю")
        last = ALPHABET.index("й")
        if end[last] - end[rival] < 7 and np.sum(end > end[rival]) == 1:
            return False
    return True


def learned(net, raw, y, *, beam=True):
    s = normalize(raw)
    if not s or SCOPE.search(s) or len(s) > 72 or len(s.split()) > 9:
        return None
    tag, p = net.score(s)
    if tag == "reject" or p < 0.70:
        return None
    if tag == "read":
        if not clear_read(s) or not read_evidence(s, y):
            return None
    else:
        k = ACTIONS.index(tag)
        if not CORES[k].search(s):
            return None
        if k in (4, 5, 6, 7):
            down = bool(MINUS.search(s))
            up = bool(PLUS.search(s))
            if (down and up) or (k in (4, 6) and not up) or (k in (5, 7) and not down):
                return None
        if k == 2 and re.search(
            r"\b(?:говоря|мы|они|она|он|его|верси\w*|день|уже|путь|все|станет|будет|эта|получил\w*)\b",
            s,
        ):
            return None
        if k == 3 and re.search(
            r"\b(?:расскажи|объясни|поясни|поясните|теме|событии)\b", s
        ):
            return None
        if (
            k in (8, 9)
            and ("на вы" in s or "на ты" in s)
            and ("мы" in s or ("на ты" in s and "на вы" in s))
        ):
            return None
    if beam:
        chosen, weight = consensus(net, s, y)
        if chosen != tag or weight < 0.74:
            return None
    return tag
