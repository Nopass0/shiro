"""Two-scale read-only caption search for repeated camera frames.

Quick CTC is deliberately limited to plain short words and digits. An exact
confirmation uses a second OCR head on the original local image. A partial
reading or a duplicate cannot authorize any desktop action.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from .panel import rectify
from .quick_ocr import QuickIndex, QuickReader, check
from .read_target import Word, bits, lcs
from .watch import literal, same

PLAIN = re.compile(r"[A-Za-zА-Яа-яЁё0-9]+(?: [A-Za-zА-Яа-яЁё0-9]+)*")


def supported(target):
    return bool(
        isinstance(target, str) and 3 <= len(target) <= 32 and PLAIN.fullmatch(target)
    )


@dataclass(frozen=True, slots=True)
class Reading:
    item: tuple | None
    ambiguous: bool


def choose(target, views):
    """Vote by site, considering confusable spellings when checking uniqueness."""
    if not supported(target):
        return Reading(None, False)
    query = Word.parse(target)
    mask = bits(query.alt)
    votes = []
    rivals = []
    for parts in views:
        found = []
        for p in parts:
            word = Word.parse(p[4])
            if word.plain == query.plain and p[5] >= 0.86:
                found.append(p)
            if word.alt == query.alt or (
                bool(query.digit)
                and word.digit == query.digit
                and len(query.alt) >= 5
                and abs(len(word.alt) - len(query.alt)) <= 1
                and lcs(mask, word.alt) >= max(len(query.alt), len(word.alt)) - 1
            ):
                rivals.append(p)
        if found:
            votes.append(max(found, key=lambda p: p[5]))
    if not votes:
        # Never repair a duplicate by passing only one reading to the fallback.
        if rivals and any(not same(rivals[0], p) for p in rivals[1:]):
            return Reading(None, True)
        return Reading(None, False)
    selected = max(votes, key=lambda p: p[5])
    if any(not same(other, selected) for other in rivals):
        return Reading(None, True)
    return Reading(selected, False)


def full_match(target, parts):
    """Strict, unambiguous fallback on ordinary PP-OCR output."""
    if not getattr(parts, "complete", True) or len(parts) >= 220:
        return Reading(None, False)
    query = Word.parse(target)
    full = choose(target, [parts])
    if full.ambiguous:
        return full
    matches = [p for p in parts if literal(p[4]) == literal(target)]
    if not matches:
        return Reading(None, False)
    if any(not same(p, matches[0]) for p in matches):
        return Reading(None, True)
    strongest = max(matches, key=lambda p: p[5])
    if strongest[5] < 0.82:
        return Reading(None, False)
    if any(Word.parse(p[4]).alt == query.alt and not same(p, strongest) for p in parts):
        return Reading(None, True)
    return Reading(strongest, False)


class WindowCaption:
    """Per-call search with no saved crops, readings or coordinates."""

    def __init__(self, root=Path("models")):
        self.index = QuickIndex(
            QuickReader(Path(root) / "window_read.onnx", margin=12),
            limit=180,
            split=True,
        )

    def observe(self, photo, q, cancel, aspect=1.64):
        views = []
        try:
            for width in (576, 688):
                check(cancel)
                screen, inv = rectify(photo, q, width, aspect)
                parts = self.index(screen, cancel)
                if not self.index.complete:
                    return None
                views.append(parts)
            check(cancel)
            return views, screen, inv
        finally:
            self.index.clear()

    def search(self, observed, targets, confirm, cancel):
        if observed is None:
            return [Reading(None, False)] * len(targets)
        views, screen, _ = observed
        chosen = []
        unique = {}
        for target in targets:
            check(cancel)
            read = choose(target, views)
            chosen.append(read)
            if read.item is not None:
                unique[read.item[:4]] = read.item
        if not unique:
            return chosen
        parts = confirm(screen, list(unique.values()), cancel)
        results = []
        for target, read in zip(targets, chosen, strict=True):
            if read.item is None:
                results.append(read)
                continue
            verified = [
                p
                for p in parts
                if p[:4] == read.item[:4]
                and literal(p[4]) == literal(target)
                and p[5] >= 0.82
            ]
            results.append(Reading(verified[0] if verified else None, False))
        check(cancel)
        return results
