"""Verify the kind of fact and the local label before copying a value.

All offsets are in the unmodified input string. Answers never come from
labels, prototypes, memories or generated text.
"""

from __future__ import annotations

import re
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .record_scope import NAME, project, without_entity
from .reply_match import matrix, normalize, stem
from .span_reader import Evidence

KEYS = (
    "owner",
    "recipient",
    "date",
    "deadline",
    "place",
    "time",
    "end",
    "budget",
    "spent",
    "price",
    "order",
    "units",
    "people",
    "room",
    "item",
    "task",
    "route",
    "device",
    "other",
)
WIDTH = 312
BINS = 1024
INPUT = WIDTH + BINS + 1
FILE = "reader_fields.npz"
FILL = re.compile(
    r"\b(?:(?:у|в|на|за|для|по|из|для нашего)\s+)?(?:проект[аеиуы]?|групп[аеыу]|заявк[аеиу]|команд[аеыу])\b"
)
BOUNDARY = re.compile(r"(?:[;\n\r]+|(?<!\d),(?!\d)|(?<=\d),(?=\s)|[.?!](?=\s+|$))")
WORDS = re.compile(r"[^\W_]+")
PATTERNS = {
    "money": r"(?<![\w.,])\d{1,10}(?:[ \u00a0\u202f]\d{3})*(?:[,.]\d{1,2})?\s?(?:₽|руб(?:\b\.|лей\b|ля\b|ль\b|\b)|р\.)",
    "date": r"(?<!\w)(?:(?:0?[1-9]|[12]\d|3[01])\s+(?:января|февраля|марта|апреля|мая|июня|июля|августа|сентября|октября|ноября|декабря)(?:\s+\d{4}(?:\s+года)?)?|(?:0?[1-9]|[12]\d|3[01])([./-])(?:0?[1-9]|1[012])\1(?:19|20)\d\d)(?!\w)",
    "time": r"(?<!\w)(?:[01]?\d|2[0-3]):[0-5]\d(?![\d:])",
    "number": r"(?<![\w:])\d{1,12}(?![\w:])",
    "name": r"(?<!\w)[А-ЯЁ][а-яё]{1,29}(?:-[А-ЯЁ][а-яё]+)?(?:\s+[А-ЯЁ][а-яё]{1,29}(?:-[А-ЯЁ][а-яё]+)?){1,2}(?!\w)",
}
VALUE = {
    k: re.compile(v, 0 if k == "name" else re.IGNORECASE) for k, v in PATTERNS.items()
}
TYPES = {
    "money": ("budget", "spent", "price"),
    "date": ("date", "deadline"),
    "time": ("time", "end"),
    "number": ("order", "units", "people", "room"),
    "name": ("owner", "recipient"),
}
CLASS = {k: t for t, c in TYPES.items() for k in c}
# A request for a calculation or change is outside a verbatim quotation.
OTHER = re.compile(
    r"\b(?:разни[цч]\w*|остат\w*|остал\w*|сравни\w*|на сколько|во сколько раз|почему|зачем|посчита\w*|вычисл\w*|сэконом\w*|изменил\w*|вместо|стар(?:ая|ый|ое)|раньше|из них|больше|меньше|сколько ещё|сколько еще)\b"
)
NEGATED = re.compile(
    r"\b(?:не|уже не|аннулир\w*|отмен\w*|ошибоч\w*|прежде|прежн\w*|раньше|черновик|устар\w*|стар(?:ая|ый|ое)|вместо|теперь|первоначальн\w*)\b",
    re.IGNORECASE,
)
REVISED = re.compile(
    r"\b(?:сейчас|исправл\w*|уточня\w+|стал[оаи]?|изменил\w*|вместо|перенес\w*|перенёс\w*|прежн\w*)\b",
    re.IGNORECASE,
)


REGION_HEAD = re.compile(
    r"(?:^|[.!?\n]\s*)\s*(?i:проект|группа|отдел|команда|филиал|контракт|объект)\s+(?:№|[А-ЯЁA-Z0-9а-яё])",
    re.IGNORECASE,
)
CORRECTION = re.compile(
    r"\b(?:исправ\w+|ошибк\w*|перенос\w*|отмен\w*|устар\w*|вместо|раньше|теперь|был[иа]?|неактуал\w*|предыдущ\w*|следующ\w+ месяц\w*|неверн\w*|первоначальн\w*)\b",
    re.IGNORECASE,
)
PART_NUMBER = re.compile(r"(?:[/.:-]|\s?[-–—]\s?)[а-яёА-ЯЁa-zA-Z0-9]")
PERIOD = re.compile(
    r"\b(?:за|на|по|в)\s+(?:январ\w*|феврал\w*|март\w*|апрел\w*|ма[ейя]|ию[нл]\w*|август\w*|сентябр\w*|октябр\w*|ноябр\w*|декабр\w*|[IVХX]{1,4} квартал\w*|20\d\d год\w*)\b",
    re.IGNORECASE,
)


def ambiguous(text):
    correction = re.search(r"\bуточнени\w*\b", text, re.IGNORECASE)
    if correction and re.search(
        r"\d|\b[А-ЯЁ][а-яё]+\s+[А-ЯЁ][а-яё]+", text[: correction.start()]
    ):
        return True
    return bool(
        CORRECTION.search(text)
        or REGION_HEAD.search(text)
        or REVISED.search(text)
        or PERIOD.search(text)
    )


def question(text):
    s = normalize(without_entity(text))
    return (
        re.sub(r"^(?:по|для|у) | (?:по|для|у)$", "", " ".join(FILL.sub(" ", s).split()))
        or s
    )


def sparse(text):
    """Shared indicators for full words, roots and word-internal subwords."""
    x = np.zeros(BINS, np.float32)
    for w in WORDS.findall(text):
        if len(w) < 2:
            continue
        u = "^" + w + "$"
        items = [(":" + w, 1.0), ("#" + stem(w), 1.5)]
        items += [(u[i : i + 3], 0.65) for i in range(len(u) - 2)]
        for word, value in items:
            h = zlib.crc32(word.encode("utf8"))
            x[h % BINS] += value if h & BINS else -value
    return x / max(1.0e-6, float(np.linalg.norm(x)))


def features(texts, is_question, encoder, center=None):
    emb = matrix(texts, encoder)
    if center is None:
        center = np.mean(emb, axis=0)
    u = emb - center
    u /= np.linalg.norm(u, axis=1, keepdims=True).clip(1.0e-5)
    z = np.stack([sparse(t) for t in texts])
    q = (np.asarray(is_question, dtype=np.float32) - 0.5).reshape(-1, 1)
    return np.concatenate([2 * u, z, q], 1), center


@dataclass(frozen=True)
class Piece:
    begin: int
    end: int
    left: int
    right: int
    kind: str
    label: str
    span: bool = False

    def value(self, source):
        return source[self.begin : self.end]


def lines(text):
    start = 0
    for m in BOUNDARY.finditer(text):
        if m.start() > start:
            # Retain a terminal dot of a currency abbreviation.
            end = m.start()
            if text[end] == "." and re.search(
                r"\d\s*(?:руб|р)$", text[start:end], re.IGNORECASE
            ):
                end += 1
            yield start, end
        start = m.end()
    if start < len(text):
        yield start, len(text)


def extended(chunk, a, b):
    """Keep the rest of a short compound value, never the next fact."""
    tail = chunk[b:].rstrip()
    if not tail:
        return b
    # e.g. "офис 52", "зал Луна", "на улице Мира".
    phrase = chunk[a:].rstrip()
    if (
        len(phrase) > 76
        or len(phrase.split()) > 6
        or re.search(
            r"[:;—–]|\b(?:а|но|где|и|либо|или|если|потом|котор\w*|вместо|будет|был\w*|уже|затем|завтра|вчера|сегодня|также|после|перед|состоится|пройдёт|назначен\w*)\b",
            phrase,
            re.IGNORECASE,
        )
    ):
        return b
    if re.fullmatch(r"\s+(?:(?:№\s*)?[\w-]{1,32})(?:\s+[\w-]{1,32}){0,2}", tail):
        return a + len(phrase)
    return b


def collect(text, pred=None):
    spans = []
    for left, right in lines(text):
        chunk = text[left:right]
        if len(chunk) > 200 or not chunk.strip():
            continue
        entries = []
        for kind, regex in VALUE.items():
            for match in regex.finditer(chunk):
                a, b = match.span()
                if any(x < b and y > a for x, y, k in entries):
                    continue
                entries.append((a, b, kind))
        # Two quantities of the same type in one clause often mean an
        # interval, alternatives or a sum. Selecting either would add a fact.
        repeated = {
            kind for _, _, kind in entries if sum(t == kind for _, _, t in entries) > 1
        }
        entries = [p for p in entries if p[2] not in repeated]
        local = None
        if pred and not repeated and left <= pred.begin < pred.end <= right:
            local = (pred.begin - left, pred.end - left)
            if not any((a, b) == local for a, b, k in entries):
                entries.append((*local, "text"))
        for a, b, kind in entries:
            if kind == "number" and (
                PART_NUMBER.match(chunk[b:])
                or re.search(r"\w[-/–—]\s*$", chunk[:a])
                or re.search(r"\d\s*$", chunk[:a])
                or re.match(r"\s*\d", chunk[b:])
                or re.search(
                    r"\d(?:[,.]\d+)?\s*(?:из|или|и|до|либо)\s*\d", chunk, re.IGNORECASE
                )
            ):
                continue
            if kind in ("money", "date", "time") and re.match(
                r"\s*(?:[–—-]|до|или|и)\s*\d", chunk[b:]
            ):
                continue
            s = chunk[:a].strip()
            if not s or len(s) > 120 or NEGATED.search(chunk):
                continue
            label = normalize(s)
            if not label:
                continue
            spans.append(
                Piece(left + a, left + b, left, right, kind, label, local == (a, b))
            )
    return spans


class Fields:
    def __init__(self, models, encoder):
        self.encoder = encoder
        with np.load(Path(models) / FILE, allow_pickle=False) as z:
            if tuple(z["keys"].tolist()) != KEYS:
                raise ValueError("field order")
            self.params = {
                k: z[k].astype(np.float32) for k in ["center", "w", "b", "v", "c"]
            }
        if self.params["w"].ndim == 2:
            for k in ("w", "b", "v", "c"):
                self.params[k] = self.params[k][None]
        if self.params["w"].ndim != 3 or self.params["w"].shape[0] not in (1, 3, 5):
            raise ValueError("invalid field ensemble")
        n = self.params["w"].shape[0]
        for k, dim in zip(
            ("center", "w", "b", "v", "c"),
            [(WIDTH,), (n, INPUT, 64), (n, 64), (n, 64, len(KEYS)), (n, len(KEYS))],
            strict=True,
        ):
            p = self.params[k]
            if p.shape != dim or not np.isfinite(p).all():
                raise ValueError("invalid field weights")

    def score(self, texts, roles):
        p = self.params
        x, _ = features(texts, roles, self.encoder, p["center"])
        h = np.tanh(x @ p["w"] + p["b"][:, None, :])
        return (h @ p["v"] + p["c"][:, None, :]).mean(0)


@dataclass(frozen=True)
class Proposal:
    evidence: Evidence
    key: str
    tag: str
    logits: tuple[float, ...]


def proposals(fields, q, text, pred=None):
    q = question(q)
    if not q or len(q) > 200 or OTHER.search(q) or ambiguous(text) or PERIOD.search(q):
        return []
    pieces = collect(text, pred)
    if not pieces or len(pieces) > 24:
        return []
    scores = fields.score([q] + [p.label for p in pieces], [1] + [0] * len(pieces))
    out = []
    for p, r in zip(pieces, scores[1:], strict=True):
        idx = int(scores[0].argmax())
        key = KEYS[idx]
        if key == "other" or CLASS.get(key, "text") != p.kind:
            continue
        qm = float(scores[0, idx] - np.delete(scores[0], idx).max())
        lm = float(r[idx] - np.delete(r, idx).max())
        both = qm + lm
        net_score = float(pred.score) if p.span else -10.0
        net_gap = float(pred.margin) if p.span else -10.0
        end = p.end
        if key in ("place", "device", "route") and p.kind == "text":
            end = p.left + extended(
                text[p.left : p.right], p.begin - p.left, p.end - p.left
            )
        out.append(
            Proposal(
                Evidence(p.begin, end, both, 0),
                key,
                p.kind,
                (qm, lm, net_score, net_gap, float(scores[0, idx]), float(r[idx])),
            )
        )
    return sorted(out, key=lambda p: p.logits[1], reverse=True)


def select(items, *, qmin=1.0, lmin=1.0, gap=1.0, require_span=False):
    if not items:
        return None
    item = items[0]
    qm, lm, score, *_ = item.logits
    if (
        item.tag in ("date", "time", "money", "number", "name")
        and score >= 9
        and item.logits[3] >= 2
        and qm >= 3
    ):
        lmin = min(lmin, -1.0)
    if qm < qmin or lm < lmin or (require_span and score < 0):
        return None
    margin = lm - items[1].logits[1] if len(items) > 1 else 100.0
    if margin < gap or len(items) > 1 and items[1].logits[1] > 0:
        return None
    ev = item.evidence
    return Evidence(ev.begin, ev.end, ev.score, margin)


def read(fields, reader, query, context, cancel=lambda: False):
    if len(query) > 320 or len(context) > 1536 or cancel():
        return None
    reg = project(query, context)
    if reg is None or (NAME.search(query) and not reg.explicit):
        return None
    text = reg.slice(context)
    short = without_entity(query) if reg.explicit else query
    pred = reader.predict(short, text, cancel) if reader else None
    if cancel():
        return None
    selected = select(proposals(fields, short, text, pred))
    if not selected or cancel():
        return None
    return Evidence(
        reg.start + selected.begin,
        reg.start + selected.end,
        selected.score,
        selected.margin,
    )
