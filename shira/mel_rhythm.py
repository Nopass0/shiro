"""Local pronunciation and short-sentence timing for the cl15 dialogue profile.

Only the acoustic features and predicted durations change. Input text, primary
stress, token positions and the seed of the speech generator stay intact.
"""

from __future__ import annotations

import re

import numpy as np

from .mel import letters

# Do not colour manually stressed шир+о or an unrelated substring ("широко").
NAME = re.compile(r"\bш\+иро\b")
# Genitive ordinal endings are normally pronounced with [v] in Russian. Limit
# this to known numerals, never generalize to words like "много" or "итого".
ORDINAL = re.compile(
    r"\b(?:перв|втор|четвёрт|пят|шест|седьм|восьм|девят|десят|"
    r"(?:один|две|три|четыр|пят|шест|сем|восем|девят)надцат|"
    r"двадцат|тридцат|сороков|пятидесят|шестидесят|семидесят|"
    r"восьмидесят|девяност|сот)ого\b"
)
LINK = re.compile(r"[.!](?= )")


def alternative(text, style, enc):
    ids, hints = letters(text)
    return enc.run(None, {"ids": ids[None], "hints": hints[None], "style": style})


def round_name(text, style, enc, x, d):
    """Reduce the final vowel less without shifting primary stress off И."""
    names = list(NAME.finditer(text))
    if not names:
        return x, d
    # This auxiliary pass exposes a full vowel. Only the last two embeddings
    # contribute. Its clock and complete first syllable are discarded.
    extra = NAME.sub("ш+ир+о", text)
    y, _ = alternative(extra, style, enc)
    isolated = len(text) < 11
    weights = np.array([0.46, 0.91] if isolated else [0.23, 0.63], "f")
    x = x.copy()
    for match in names:
        end = len(text[: match.end()].replace("+", ""))
        part = slice(end - 2, end)
        x[:, part] += weights[None, :, None] * (y[:, part] - x[:, part])
    return x, d


def genitive(text, style, enc, x, d):
    plain = text.replace("+", "")
    matches = list(ORDINAL.finditer(plain))
    if not matches:
        return x, d
    # Use the same number of letters, accents and boundary positions.
    spelled = list(text)
    offsets = [i for i, ch in enumerate(text) if ch != "+"]
    for match in matches:
        spelled[offsets[match.end() - 2]] = "в"
    y, z = alternative("".join(spelled), style, enc)
    x, d = x.copy(), d.copy()
    for match in matches:
        part = slice(match.end() - 4, match.end())
        x[:, part] += 0.90 * (y[:, part] - x[:, part])
        d[:, part] += 0.18 * (z[:, part] - d[:, part])
    return x, d


def connect(text, style, enc, x, d):
    """Phrase transitions over a short raised window, in encoder space."""
    x, d = round_name(text, style, enc, x, d)
    x, d = genitive(text, style, enc, x, d)
    # Use nonterminal intonation only near internal punctuation, and keep
    # the separate end-of-phrase cues for questions and short exclamations.
    plain = text.replace("+", "")
    links = [m.start() for m in LINK.finditer(plain) if m.start() >= 6]
    if not links:
        return x, d
    alternate = LINK.sub(
        lambda m: "," if len(text[: m.start()].replace("+", "")) >= 6 else m[0],
        text,
    )
    y, z = alternative(alternate, style, enc)
    positions = np.arange(len(plain))
    w = np.zeros(len(plain), "f")
    for pos in links:
        band = np.clip(1 - (np.abs(positions - pos) - 3) / 10, 0, 1)
        np.maximum(w, band, out=w)
    for match in NAME.finditer(text):
        end = len(text[: match.end()].replace("+", ""))
        w[end - 4 : end] = 0
    for match in ORDINAL.finditer(plain):
        w[match.end() - 4 : match.end()] = 0
    return x + (y - x) * (0.43 * w[None, :, None]), d + 0.15 * (z - d) * (
        0.43 * w[None]
    )


def name_duration(text, spans):
    """Single name or short self-introduction. Never lengthen other text."""
    if len(text) >= 11 or NAME.search(text) is None:
        return spans
    result = spans.copy()
    i = text.replace("+", "").index("широ")
    result[i + 1 : i + 4] = np.maximum(result[i + 1 : i + 4], (9, 6, 4))
    if i + 5 == len(result):
        result[-1] = max(7, result[-1])
    return result


def initial_fricative(text, spans, rate):
    """Keep the leading /fʲ/ audible in an isolated «финиш» on cl15.

    Limit the intervention to this word at the start of the segment. An
    extended /f/ before another vowel or in «финишная» can sound like /x/.
    The acoustic model still predicts the complete consonant and its pitch.
    """
    if not re.match(r"^ф\+?иниш(?=[ .,!?:]|$)", text):
        return spans
    floor = round(12 * rate / 1.09)
    if spans[0] >= floor:
        return spans
    out = spans.copy()
    out[0] = floor
    return out


def shorten(plain, spans, adjusted, rate):
    """Respect learned left/right proportions in each non-question break."""
    previous = 0
    result = adjusted.copy()
    for m in re.finditer(r"[.!?] ", plain):
        i = m.start()
        phrase = plain[previous:i]
        previous = i + 2
        if plain[i] == "?" or (i < 5 and plain[i] == "!") or not phrase.strip():
            continue
        a, b = spans[i : i + 2]
        if a + b < 4:
            continue
        short = np.clip((28 - len(phrase)) / 18, 0, 1)
        target = round((16 - 7 * short) * rate / 1.09)
        count = int(np.clip(target + 0.29 * (a + b - target), 8, target + 5))
        first = round(a * count / (a + b))
        result[i : i + 2] = first, count - first
    return result


# A weak vowel can be lost before the next sentence in the *same* acoustic
# segment. At the true end, the same intervention can add a spurious syllable.
# Only a hard boundary followed by whitespace is internal to this segment.
DIMINUTIVE = re.compile(r"\b[а-я]+ёнок(?=[.!?] )")
ONE = re.compile(r"\bод\+ин (?=\+?[аеёиоуыэюя])")


def internal(text, style, enc, x, d):
    """Secondary articulation cues, confined to two short vulnerable clusters."""
    if DIMINUTIVE.search(text):
        alt = DIMINUTIVE.sub(lambda m: m[0][:-2] + "+ок", text)
        y, _ = alternative(alt, style, enc)
        x = x.copy()
        for m in DIMINUTIVE.finditer(text):
            end = len(text[: m.end()].replace("+", ""))
            part = slice(end - 3, end)
            w = np.array([0.32, 0.70, 0.88], "f")[None, :, None]
            x[:, part] += w * (y[:, part] - x[:, part])
    # A predicted nasal can swallow the next syllable in e.g. "один адрес".
    # A weak boundary in the auxiliary encoding keeps both words audible.
    if ONE.search(text):
        # Insert a boundary at all affected positions in one encoder pass.
        y, z = alternative(ONE.sub("од+ин, ", text), style, enc)
        x, d = x.copy(), d.copy()
        for extra, m in enumerate(ONE.finditer(text)):
            start = len(text[: m.start()].replace("+", ""))
            pos = start + 4
            tail = text[m.end() :].replace("+", "")
            count = len(re.match(r"[а-яё]+", tail)[0])
            indices = np.arange(max(0, pos - 6), pos + min(6, 1 + count))
            shifted = indices + extra + (indices >= pos)
            w = 0.23 * np.maximum(0, 1 - 0.15 * np.abs(indices - pos))
            x[:, indices] += w[None, :, None] * (y[:, shifted] - x[:, indices])
            d[:, indices] += 0.48 * w[None] * (z[:, shifted] - d[:, indices])
    return x, d


def syllables(text, spans, rate):
    """Protect articulated syllable lengths at selected Russian boundaries."""
    result = spans.copy()
    rate = rate / 1.09
    for m in re.finditer(r"\bснач\+ала\b", text):
        # An overlong affricate or vowel can sound like an extra syllable.
        i = len(text[: m.start()].replace("+", ""))
        result[i + 1] = min(result[i + 1], round(8 * rate))
        result[i + 3] = min(result[i + 3], round(8 * rate))
        result[i + 4] = min(result[i + 4], round(16 * rate))
    for m in ONE.finditer(text):
        i = len(text[: m.end()].replace("+", "")) - 1
        if result[i - 1] > round(14 * rate):
            result[i - 1] = round(10 * rate)
            result[i] = round(3 * rate)
            result[i + 1] = min(result[i + 1], round(11 * rate))
            result[i - 3] = max(result[i - 3], round(6 * rate))
            if i > 6 and text.replace("+", "")[i - 6] in "аеёиоуыэюя":
                result[i - 5] = max(result[i - 5], round(3 * rate))
    for m in DIMINUTIVE.finditer(text):
        i = len(text[: m.end()].replace("+", ""))
        result[i - 4 : i] = np.maximum(
            result[i - 4 : i], np.rint(np.array([7, 11, 9, 5]) * rate)
        )
    return result


def balance(plain, spans, q):
    """Bound the gain of adjacent syllables, using the model's energy estimate.

    The centre point is the predicted pause between the two voiced groups.
    The 3.1 dB reference allows a normal attack at the start of a sentence.
    Return ordinary dB per mel frame including an optional final pad frame.
    """
    positions = np.cumsum(spans)
    centres = np.arange(len(q)) * 2 + 1
    frames = np.arange(2 * len(q))
    result = np.zeros(len(frames), "f")
    voiced = (q[:, 1] > 0.2) & (q[:, 2] > -0.5)
    for match in LINK.finditer(plain):
        i = match.start()
        if i < 6 or spans[i] + spans[i + 1] < 4:
            continue
        centre = (positions[i] - spans[i] + positions[i + 1]) * 0.5
        a = np.flatnonzero(voiced & (centres < centre) & (centres >= centre - 62))[-8:]
        b = np.flatnonzero(voiced & (centres >= centre) & (centres < centre + 62))[:8]
        if min(len(a), len(b)) < 3:
            continue
        energy = np.median(q[b, 2]) - np.median(q[a, 2])
        amount = np.clip(0.59 * (13.57 * energy - 3.1), -3.0, 4.5)
        left = np.clip(1 - (np.abs(frames - centres[a].mean()) - 5) / 19, 0, 1)
        right = np.clip(1 - (np.abs(frames - centres[b].mean()) - 5) / 19, 0, 1)
        gain = amount * (0.55 * left - 0.45 * right)
        # Never add corrections across consecutive short sentences.
        np.copyto(result, gain.astype("f"), where=np.abs(gain) > np.abs(result))
    return result
