"""Features for verifying the subject and competing clauses of a candidate quote."""

from __future__ import annotations

import re

import numpy as np

from .span_confidence import portion, roots, words

BOUNDARY = re.compile(
    r"(?<=[!?;])\s+|(?<=\.)\s+(?=[А-ЯЁ«0-9])|\n+|,\s+(?=(?:а|или|но|зато|теперь|только|потом|вместо|пока|хотя|затем|в\s+итоге)\b)"
)
COMMON = re.compile(
    r"\b(?:какой|потом|нужно|надо|нужен|прошу|меня|итог\w*|наш\w*|теперь|сейчас|сегодня|был\w*|новый|новое|перв\w*|последн\w*|изначально|должен|должны|могу|сдела\w*|уже|только|там|ещё|еще|произошл\w*)\b",
    re.IGNORECASE,
)
DIGITS = re.compile(r"\d+")
SUBJECT = re.compile(
    r"\b(?:вес\w*|дли[нт]\w*|столб\w*|стран\w*|стоил\w*|заплат\w*|колич\w*|приш\w*|буд[еу]\w*|оплат\w*|находи\w*|назыв\w*|срок\w*|распол\w*|врем\w*|стоит|отдали|обош\w*|числ\w*|можно|искать|делать|забр\w*|получ\w*)\b",
    re.IGNORECASE,
)


def required(text):
    return roots(words(SUBJECT.sub(" ", COMMON.sub(" ", text))))


def split(text, e):
    prior = 0
    index = -1
    pieces = []
    for m in BOUNDARY.finditer(text):
        if m.start() < e.end and m.end() > e.begin:  # cannot split a selected answer
            continue
        if not text[prior : m.start()].strip():
            prior = m.end()
            continue
        if prior <= e.begin < e.end <= m.start():
            index = len(pieces)
        pieces.append((prior, m.start()))
        prior = m.end()
    if prior <= e.begin < e.end <= len(text):
        index = len(pieces)
    if text[prior:].strip():
        pieces.append((prior, len(text)))
    if index < 0 or len(pieces) > 9:
        return 0, [(0, len(text))]
    return index, pieces


def echo(q, c, hit, alternative, encoder, cancel=lambda: False):
    i, pieces = split(c, hit)
    start, end = pieces[i]
    unit = c[start:end]
    without = c[start : hit.begin] + " " + c[hit.end : end]
    outside = c[:start] + " " + c[end:]
    key = required(q)
    here = required(unit)
    rest = required(outside)
    all_tokens = here | rest
    nominal = required(without)
    key_all = roots(words(q))
    matched = portion(key, here)
    within = portion(key, nominal)
    foreign = portion(key, rest)
    multiple = 0
    best = 0.0
    for n, (a, b) in enumerate(pieces):
        if n != i:
            other = required(c[a:b])
            best = max(best, portion(key, other))
            multiple += int(bool(other & key))
    agree = bool(
        alternative and alternative.begin == hit.begin and alternative.end == hit.end
    )
    overlap = bool(
        alternative
        and max(alternative.begin, hit.begin) < min(hit.end, alternative.end)
    )
    signed = alternative.score if alternative else -25
    score = float(np.clip(signed, -24, 24)) / 8
    s = float(np.clip(hit.score, -24, 24)) / 8
    if cancel():
        return None
    # One batch. Never score the entire file, store embeddings, or retain text.
    texts = [q, unit, without, c] + [
        c[a:b] for n, (a, b) in enumerate(pieces) if n != i
    ]
    vec = encoder.encode(texts)
    vec /= np.linalg.norm(vec, axis=1, keepdims=True).clip(1.0e-8)
    similarity = vec[1:] @ vec[0]
    first, empty, overall = similarity[:3]
    second = max(similarity[3:], default=0.0)
    similarity_diff = first - second
    weak = not (here & key)
    old = bool(key and not (key & all_tokens))
    return np.asarray(
        [
            len(key) / 4,
            len(key_all) / 4,
            len(pieces) / 7,
            bool(key),
            not key,
            weak,
            old,
            weak and bool(key),
            len(key - all_tokens) / 4,
            matched,
            within,
            foreign,
            best,
            matched - best,
            multiple / 4,
            foreign > matched,
            matched >= 0.5,
            within >= 0.5,
            bool(key) and key <= all_tokens,
            bool(key) and key <= here,
            bool(key) and not key & nominal,
            bool(key_all) and key_all <= roots(words(c)),
            bool(key) and key <= rest and weak,
            bool(DIGITS.search(hit.quote(c))) and old,
            bool(DIGITS.search(hit.quote(c))) and weak,
            first,
            empty,
            overall,
            second,
            similarity_diff,
            first - overall,
            first - empty,
            first > 0.5,
            second > first,
            s * first,
            s * empty,
            s * similarity_diff,
            matched * first,
            matched * similarity_diff,
            score,
            score * s,
            agree,
            overlap,
            signed > 0,
            score * agree,
            s * agree,
            score * overlap,
            agree and signed >= 0,
            overlap and signed >= 0,
            agree and signed >= 0 and not weak,
            min(12, alternative.margin) / 5 if alternative else 0,
            min(10, alternative.boundary) / 4 if alternative else 0,
            float(np.clip(s + score, -4, 4)) / 2,
            min(s, score),
            weak and not agree,
            old and not agree,
            overlap and not weak,
            first * agree,
            first * score,
        ],
        np.float32,
    )
