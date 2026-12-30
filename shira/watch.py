"""Read the current pixels of one explicitly selected, live window.

There is no access to window captions, page markup or application-specific
coordinates. Only the requested label may leave the worker. This code never
emits an input event. The desktop client checks focus and a fresh image again.
"""

from __future__ import annotations

import hashlib
import re
import time

import numpy as np

from .ground import LOGIN
from .memory import sensitive
from .printnet import PrintReader, lines
from .read_target import ReadTarget, Word, bits, lcs, normalized
from .skills import dangerous, printable

# A visible filename may itself contain "input" or "поле". Retain the
# established OCR path for these captions, including quoted names.
FILE_END = re.compile(r"""\.[^\W\d_][\w]{0,9}["'»”’]?$""", re.UNICODE)


FORM_ROLES = {
    "сумма": "amount",
    "строка": "row",
    "сверка": "compare",
    "надпись": "text",
    "поле": "edit",
    "список": "select",
    "флажок": "check",
    "переключатель": "radio",
    "кнопка": "button",
}
# Rust supplies this prefix only in the dedicated read-only form mode.
# A malformed form query must not fall through to fuzzy matching.
FORM_HINT = re.compile(r'На форме ([а-я]+) «([^«»"]{1,96})»', re.IGNORECASE)


def literal(text):
    """Do not fold punctuation or digits between two otherwise similar names."""
    return " ".join(text.casefold().split())


def same(a, b):
    """Two OCR boxes represent one caption only when their areas largely overlap."""
    x0, y0, x1, y1 = a[:4]
    u0, v0, u1, v1 = b[:4]
    w = max(0.0, min(x1, u1) - max(x0, u0))
    h = max(0.0, min(y1, v1) - max(y0, v0))
    smaller, larger = sorted([(x1 - x0) * (y1 - y0), (u1 - u0) * (v1 - v0)])
    return w * h > 0.55 * larger or (
        w * h >= 0.90 * smaller and larger <= 2.25 * smaller
    )


def captions(parts):
    """Exclude a detector fragment if it is contained in a longer caption.

    The CTC may see both "Report" and "Report 17" at different scales on
    exactly the same row. A short form does not vote for an independent button.
    """
    result = []
    for item in parts:
        x, y, r, b, text, _ = item
        name = Word.parse(text).look
        covered = False
        for u, v, q, k, other, score in parts:
            if score < 0.67 or q - u < 1.09 * (r - x) or b <= v or y >= k:
                continue
            overlap = (min(r, q) - max(x, u)) * (min(k, b) - max(y, v))
            if overlap < 0.84 * (r - x) * (b - y):
                continue
            full = Word.parse(other).look
            if name != full and name in full:
                covered = True
                break
        if not covered:
            result.append(item)
    return result


def distinct(parts):
    kept = []
    for item in sorted(parts, key=lambda p: -p[5]):
        if not any(same(item, other) for other in kept):
            kept.append(item)
    return kept


def private(parts):
    return any(
        LOGIN.search(normalized(s))
        or sensitive(s)
        and bool(re.search("[a-zа-я]", s.lower()))
        for *_, s, _ in parts
    )


def proposals(parts, query):
    """Collect visually confusable strings too, e.g. 171 vs 117 or с vs c."""
    wanted = Word.parse(query)
    mask = bits(wanted.alt)
    found = []
    for item in parts:
        word = Word.parse(item[4])
        overlap = lcs(mask, word.alt)
        if wanted.look in word.look or overlap >= 0.65 * max(
            len(word.alt), len(wanted.alt)
        ):
            found.append(item)
    return found


def check(cancel):
    if cancel():
        from .camera import Cancelled

        raise Cancelled()


class CompactSpan(tuple):
    """A small caption already padded up to its neighbouring icon."""

    tight_crop = True


def accelerator_patch(gray):
    """Remove one short key underline from the *first* reader's crop.

    Look for a disconnected horizontal stroke directly under the ink of a
    single glyph. An underscore in the gap between words is not a shortcut.
    The independent verification always reads the original pixels.
    """
    h, w = gray.shape
    if not (10 <= h <= 28 and 14 <= w <= 220):
        return None
    bg = int(gray[0, w // 2])
    ink = np.abs(gray.astype(np.int16) - bg) >= 90
    isolated = ink[1:-1] & ~ink[:-2] & ~ink[2:]
    for row in np.where(isolated.sum(axis=1) >= 5)[0] + 1:
        if row < h * 0.60:
            continue
        edges = np.flatnonzero(np.diff(np.r_[False, isolated[row - 1], False]))
        for x, end in edges.reshape(-1, 2):
            length = end - x
            if not 5 <= length <= min(h, w // 2) or np.any(ink[row + 1 :, x:end]):
                continue
            above = ink[: row - 1, x:end]
            if (
                np.count_nonzero(above.any(axis=0)) < 0.65 * length
                or np.count_nonzero(above.any(axis=1)) < 4
                or not np.any(above[-3:])
            ):
                continue
            cleaned = gray.copy()
            cleaned[row, x:end] = bg
            return cleaned
    return None


def compact_lines(screen, gray, regular, limit):
    """Recover small list rows that the edge detector joins via stacked icons.

    Keep the complete text run, including digits separated by word spaces.
    Only supplement missing regions. A subword cut from a larger line must
    never become independent evidence for an exact caption.
    """
    import cv2

    if limit <= 0:
        return []
    h, w = gray.shape
    blue, green, red = cv2.split(screen)
    chroma = cv2.subtract(
        cv2.max(cv2.max(red, green), blue), cv2.min(cv2.min(red, green), blue)
    )
    neutral = cv2.inRange(chroma, 0, 47)
    result = []
    for low, high in ((0, 110), (155, 255)):
        ink = cv2.bitwise_and(cv2.inRange(gray, low, high), neutral)
        if cv2.countNonZero(ink) > h * w * 0.70:
            continue
        _, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
        _, _, widths, heights, areas = stats.T
        glyphs = (
            (heights >= 3)
            & (heights <= 17)
            & (areas >= 3)
            & (widths <= 30)
            & (widths <= heights * 2.75)
        )
        glyphs[0] = False
        # Join adjacent rows of ink across a word space even when the last
        # letter and the next digit only touch diagonally after dilation.
        # A radius of four split the 8 px ALPHA / 117 gap in OpenCV 4.12.
        radius = 5
        joined = cv2.dilate(
            glyphs.astype(np.uint8)[labels], np.ones((3, 2 * radius + 1), np.uint8)
        )
        contours, _ = cv2.findContours(
            joined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        for contour in contours:
            x, y, width, height = cv2.boundingRect(contour)
            l, r = x + radius, x + width - radius
            if not (8 <= height <= 19 and 13 <= r - l < height * 13):
                continue
            if x == 0 or y == 0 or x + width >= w or y + height >= h:
                continue
            # Reject a truncated suffix, including punctuation omitted by
            # the size filter. A coloured leading icon may touch the row.
            if np.any(ink[y : y + height, r : r + height]):
                continue
            lead = np.s_[y : y + height, max(0, l - height) : l]
            icon = np.count_nonzero(chroma[lead] > 47) >= height
            if np.any(ink[lead]) and not icon:
                continue
            if any(
                v < y + height - 2
                and b > y + 2
                and min(r, end) - max(l, start) > (r - l) * 0.65
                and not (icon and start < l - 5 and end <= r + 5)
                for start, v, end, b in regular
            ):
                continue
            result.append((l - 1, y - 1, r + 1, y + height + 1))
            if len(result) >= limit:
                return result
    return result


class Index:
    """One rolling frame of strings keyed by exact input to the CTC reader.

    A scrolled or repositioned item reuses its reading, never its coordinates.
    Old crops and images are not kept. The upper bound is one set of proposals.
    """

    def __init__(self, reader, limit=220):
        self.reader = reader
        self.limit = limit
        self.clear()

    def clear(self):
        self.cache = {}
        self.recent = 0.0
        self.read_count = 0
        self.complete = False

    def __call__(self, screen, cancel=lambda: False, *, repeated=False):
        import cv2

        check(cancel)
        gray = cv2.cvtColor(screen, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        # A table can repeat each status dozens of times. For read-only row
        # hints count distinct reader inputs separately from their positions.
        # Keep every position for duplicate and sensitive-caption checks.
        positions = self.limit * (3 if repeated else 1)
        boxes = lines(gray, positions + 1)
        regular = len(boxes)
        boxes.extend(compact_lines(screen, gray, boxes, positions + 1 - regular))
        check(cancel)
        self.complete = len(boxes) <= positions
        if repeated and not self.complete:
            self.clear()
            return []
        if time.monotonic() - self.recent > 8.0:
            self.cache.clear()
        fresh = {}
        items = []
        seen = set()
        for box in boxes[:positions]:
            x, y, r, b = box
            region = np.ascontiguousarray(gray[y:b, x:r])
            key = (region.shape, hashlib.blake2b(region, digest_size=16).digest())
            if repeated:
                seen.add(key)
                if len(seen) > self.limit:
                    self.clear()
                    return []
            items.append((box, key))
            if key not in self.cache:
                fresh[key] = box
        keys = []
        new = {}
        for key, (x, y, r, b) in fresh.items():
            if len(keys) % 16 == 0:
                check(cancel)
            cleaned = accelerator_patch(gray[y:b, x:r])
            if cleaned is None:
                keys.append(key)
            else:
                check(cancel)
                new[key] = self.reader.read(cleaned, [(0, 0, r - x, b - y)])[0]
        for start in range(0, len(keys), 12):
            check(cancel)
            block = keys[start : start + 12]
            batch = self.reader.read(gray, [fresh[k] for k in block])
            new.update(zip(block, batch, strict=True))
        check(cancel)
        out, current = [], {}
        for n, ((x, y, r, b), key) in enumerate(items):
            s, score = new[key] if key in new else self.cache[key]
            current[key] = s, score
            if s and score >= 0.53:
                part = (x / w, y / h, r / w, b / h, s, score)
                out.append(CompactSpan(part) if n >= regular else part)
        self.cache = current
        self.read_count = len(new)
        self.recent = time.monotonic()
        return out


def verdict(text, *, target=None, item=None, unique=False, safe=False, protected=False):
    return {
        "op": "watch",
        "text": text,
        "found": item is not None,
        "protected": protected,
        "unique": unique,
        "safe": safe,
        "label": item[4] if safe else target if item is not None else "",
        "bbox": list(item[:4]) if item is not None else [0.0, 0.0, 0.0, 0.0],
        "confidence": round(float(item[5]), 5) if item is not None else 0.0,
    }


class Watch:
    def __init__(self, models, accurate):
        self.models = models
        self.pointer = None
        self.spoken = None
        self.controls = None
        self.choices = None
        self.localized = None
        self.paper = None
        self.rows = None
        self.folders = None
        self.table = None
        self.table_check = None
        self.id_reader = None
        self.numbers = None
        self.accurate = accurate
        self.ranker = ReadTarget(models / "read_target.npz")
        small = models / "display.onnx"
        self.index = Index(
            PrintReader(small if small.is_file() else models / "print.onnx")
        )
        self.reset()

    def reset(self):
        if self.choices is not None:
            self.choices.clear()
        elif self.controls is not None:
            self.controls.clear()  # Also clears its shared WindowPoint reader.
        elif self.pointer is not None:
            self.pointer.clear()
        if self.rows is not None:
            self.rows.clear()
        if self.table is not None:
            self.table.clear()
        if self.folders is not None:
            self.folders.clear()
        self.index.clear()
        self.stream = None
        self.last = None
        self._confirmed = None

    def _verify(self, frame, checks, cancel):
        """Reuse at most one exact OCR batch, never a click decision.

        Recompute proposals, private-caption checks and ranking on every
        changed frame. PP-OCR pads each crop and normalizes each batch to a
        common width. Keep crop order, boundaries, inputs and context exact.
        """
        from .camera import confirmation_boxes

        boxes = confirmation_boxes(frame, checks)
        previous, self._confirmed = self._confirmed, None
        # Avoid hashing arbitrarily large overlapping crops on noisy screens.
        if sum((r - l) * (b - t) for l, t, r, b in boxes) > 512 * 1024:
            return self.accurate(frame, checks, cancel), None
        key = []
        for part, box in zip(checks, boxes, strict=True):
            check(cancel)
            l, t, r, b = box
            crop = np.ascontiguousarray(frame[t:b, l:r])
            key.append((part, box, hashlib.blake2b(crop, digest_size=16).digest()))
        if previous and previous[0] == key and time.monotonic() - previous[1] < 2.0:
            return previous[2], previous
        full = self.accurate(frame, checks, cancel)
        return full, (key, time.monotonic(), full)

    def _compare_readers(self):
        if self.table is None:
            from .window_row import VisibleRow

            self.table = VisibleRow(self.models, table=True)
        if self.numbers is None:
            from .window_numbers import Numbers

            self.numbers = Numbers(self.models / "window_numbers.onnx")
        return self.table, self.numbers

    def form_hint(self, frame, target, cancel, parts):
        result = verdict("На форме нет однозначного совпадения.")
        result["hint"] = True
        match = FORM_HINT.fullmatch(target)
        if not match or not self.index.complete:
            return result
        kind = FORM_ROLES.get(match[1].lower())
        label = match[2]
        if not kind or label != label.strip() or FILE_END.search(label):
            return result
        if dangerous(label) or LOGIN.search(normalized(label)):
            self.reset()
            return verdict("Эту операцию оставлю тебе.", protected=True)
        if kind == "compare":
            from .window_compare import locate

            reason, match = locate(
                *self._compare_readers(), frame, parts, label, cancel
            )
            if match is None:
                result["discrepancy"] = reason
            else:
                item, boxes = match
                result = verdict(
                    "Строка, дата и сумма совпадают.", target=label, item=item
                )
                result.update(hint=True, source="paper-compare", fields=boxes)
            return result
        if kind == "row":
            if self.rows is None:
                from .window_row import VisibleRow

                self.rows = VisibleRow(self.models)
            if "|" in label:
                if self.folders is None:
                    from .window_names import VisibleFolder

                    model = self.models / "window_names.onnx"
                    if not model.is_file():
                        return result
                    table, numbers = self._compare_readers()
                    self.folders = VisibleFolder(
                        model, self.rows.reader, table.reader, numbers
                    )
                item = self.folders.locate(frame, label, cancel)
            else:
                item = self.rows.locate(frame, parts, label, cancel)
            if item is not None:
                result = verdict(
                    "Строка видна. Нажатие отключено.", target=label, item=item
                )
                result.update(hint=True, source="list-row")
            return result
        if self.paper is None:
            from .window_paper import WindowPaper

            self.paper = WindowPaper(self.models)
        found = self.paper.locate(frame, [(kind, label)], cancel=cancel)[0]
        check(cancel)
        if found is None:
            return result
        source = "paper-" + kind
        if kind in ("check", "radio"):
            if found.checked is None:
                return result
            source += "-on" if found.checked else "-off"
        box = found.box
        if kind == "select":
            h, w = frame.shape[:2]
            l, t, r, b = box
            box = (
                max(0.0, l - 2 / w),
                max(0.0, t - 2 / h),
                min(1.0, r + 2 / w),
                min(1.0, b + 2 / h),
            )
        result = verdict(
            "Подсказка на форме. Нажатие отключено.",
            target=label,
            item=(*box, label, found.confidence),
        )
        result.update(hint=True, source=source)
        return result

    def _table_label(self, gray, box, key, cancel):
        """Three-field mode only. Read the entire spelling before PP-OCR.

        The ordinary reader can mix scripts in a word. A different compact
        reader gets the original patch (never the query). Never arbitrate a
        digit conflict, boost a weak exact reading or discard a rival row.
        """
        # Specialize this isolated reread only. The screen index (including
        # privacy checks), primary table reader and PP-OCR keep their own
        # weights. Never try a second model to overrule a digit conflict.
        if self.id_reader is None:
            path = self.models / "window_id.onnx"
            self.id_reader = PrintReader(path) if path.is_file() else self.index.reader
        check(cancel)
        [(text, score)] = self.id_reader.read(gray, [box])
        expected = literal(key)
        if literal(text) == expected:
            return (text, score) if score >= 0.90 else None
        name, number = expected.split(" ")
        if (
            score < 0.90
            or not text.endswith(" " + number)
            or len(text.split()) != 2
            or private([(*box, text, score)])
        ):
            return None
        a, b = Word.parse(name).alt, Word.parse(text.split()[0]).alt
        if len(a) < 4 or 2 * lcs(bits(a), b) < max(len(a), len(b)):
            return None
        if self.table_check is None:
            from .window_units import CaptionReader

            self.table_check = CaptionReader(self.models / "window_lens.onnx")
        exact = []
        for height in (19, 22, 25, 17):
            [(word, p)] = self.table_check._read(gray, [box], cancel, height=height)
            if p < 0.90:
                continue
            if literal(word) == expected:
                exact.append((word, p))
            elif word and word.split()[-1].isdigit():
                return None
        return min(exact, key=lambda item: item[1]) if len(exact) >= 2 else None

    def _choice(self, frame, target, parts, cancel):
        # A request to select a row must pass both the ordinary exact-label
        # path (including PP-OCR) and the independent three-field comparison.
        from .window_compare import request

        match = FORM_HINT.fullmatch(target)
        parsed = request(match[2]) if match and match[1].lower() == "сверка" else None
        absent = verdict("Сверка не подтверждена. Выбери строку вручную.")
        if not parsed or not self.index.complete:
            return absent
        key = parsed[0]
        preview = self.form_hint(frame, target, cancel, parts)
        if preview["protected"]:
            return preview
        if not preview["found"] or preview.get("source") != "paper-compare":
            return absent
        # A regular index crop can clip the first digit of a narrow key.
        # Re-read exactly the complete highlighted span with the independent
        # compact model. Never fabricate a candidate or remove any rival.
        if not any(
            literal(p[4]) == literal(key) and p[5] >= 0.90 and same(p, preview["bbox"])
            for p in parts
        ):
            import cv2

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            h, w = gray.shape
            box = tuple(
                round(q * d) for q, d in zip(preview["bbox"], (w, h, w, h), strict=True)
            )
            extra = self._table_label(gray, box, key, cancel)
            if extra is None:
                return absent
            parts = [*parts, (*preview["bbox"], *extra)]
        # Wide tables can show more than sixteen nearly identical keys.
        # Inspect every competing row in at most four batches of six.
        result = self._exact(frame, key, literal(key), parts, cancel, table=True)
        if result["protected"]:
            return result
        if not (
            result["found"]
            and result["safe"]
            and result["unique"]
            and literal(result["label"]) == literal(key)
            and same(preview["bbox"], result["bbox"])
            and result["confidence"] >= 0.90
        ):
            return absent
        # Use the user's key and the independently localized bounds. Never
        # propagate any characters from a transcript to the next window.
        result.update(
            label=key,
            reference=match[2],
            source="verified-row",
            fields=preview["fields"],
            bbox=preview["bbox"],
            confidence=min(preview["confidence"], result["confidence"]),
        )
        return result

    def locate(
        self,
        frame,
        stream,
        target,
        cancel=lambda: False,
        *,
        hint=False,
        choose_row=False,
    ):
        if (
            type(choose_row) is not bool
            or type(hint) is not bool
            or type(stream) is not int
            or not 0 < stream < 2**64
            or not isinstance(target, str)
            or not printable(target)
            or not 1 <= len(target) <= 128
            or not normalized(target)
        ):
            raise ValueError("watch target")
        if dangerous(target) or LOGIN.search(normalized(target)):
            self.reset()
            return verdict("Эту операцию оставлю тебе.", protected=True)
        if choose_row and (not hint or not target.startswith("На форме сверка «")):
            raise ValueError("row selection requires a fresh comparison")
        state = (stream, frame.shape, target, hint, choose_row)
        if self.stream != state:
            self.reset()
            self.stream = state
        query = literal(target)
        check(cancel)
        digest = hashlib.blake2b(np.ascontiguousarray(frame), digest_size=16).digest()
        if (
            self.last
            and self.last[0] == digest
            and time.monotonic() - self.last[1] < 2.0
        ):
            return dict(self.last[2])
        self.last = None
        compare = hint and query.startswith("на форме сверка ")
        if (
            (compare and not choose_row)
            or hint
            and query.startswith("на форме строка ")
        ):
            parts = self.index(frame, cancel, repeated=True)
            if not self.index.complete:
                for engine in (self.rows, self.table, self.folders):
                    if engine is not None:
                        engine.clear()
        else:
            parts = self.index(frame, cancel)
        check(cancel)
        protected = private(parts)
        if compare and self.index.complete:
            from .window_compare import joined, request, separate_columns

            # Keep the ordinary exact-label vetoes for all clicks. Numeric
            # runs without words also require review in the comparison mode.
            if protected or any(joined(p[4]) for p in parts):
                match = FORM_HINT.fullmatch(target)
                protected = (protected and choose_row) or not (
                    match
                    and request(match[2])
                    and separate_columns(frame, parts, *self._compare_readers(), cancel)
                )
        if protected:
            self.reset()
            return verdict(
                "Похоже на закрытые данные. Проверь окно вручную.", protected=True
            )
        if choose_row:
            return self._choice(frame, target, parts, cancel)
        if hint and query.startswith("на форме "):
            result = self.form_hint(frame, target, cancel, parts)
            if not result["protected"]:
                self.last = (digest, time.monotonic(), result)
            return dict(result)
        if hint:
            if self.pointer is None:
                from .window_point import WindowPoint

                point = WindowPoint(self.models, ttl=2.0)
                if (self.models / "window_control.npz").is_file():
                    from .window_control import WindowControl

                    self.controls = WindowControl(self.models, base=point)
                    if (self.models / "window_select.npz").is_file():
                        from .window_locale import WindowLocale
                        from .window_select import WindowSelect

                        self.choices = WindowSelect(self.models, control=self.controls)
                        self.localized = WindowLocale(self.models, choices=self.choices)
                self.pointer = point
            # Only the frame and a user-supplied instruction enter the local ranker.
            # A semantic guess cannot authorize clicks even on an exact label.
            advisor = (
                self.pointer
                if FILE_END.search(target.rstrip())
                else self.localized or self.choices or self.controls or self.pointer
            )
            from .symbol import requested

            label = requested(target)
            if label is not None and getattr(self.pointer, "symbols", None) is not None:
                # Explicit symbol queries are never certified as labels. Do
                # not let a second OCR proposal override a refusal on twins.
                candidate = self.pointer.symbols.suggest(frame, label, cancel)
            else:
                candidate = advisor.suggest(frame, target, cancel=cancel)
            check(cancel)
            result = verdict("Подходящего элемента пока не вижу.")
            if candidate is not None and candidate.source in (
                "ocr",
                "field",
                "glyph",
                "control-field",
                "control-arrow",
                "control-select",
                "control-check",
                "control-radio",
            ):
                box = candidate.box
                if candidate.source == "control-select":
                    # A classic Win32 triangle is just 7x4. Give its read-only
                    # highlight a two-pixel margin without moving its center.
                    h, w = frame.shape[:2]
                    l, t, r, b = box
                    box = (
                        max(0.0, l - 2 / w),
                        max(0.0, t - 2 / h),
                        min(1.0, r + 2 / w),
                        min(1.0, b + 2 / h),
                    )
                result = verdict(
                    "Подсказка. Нажатие отключено.",
                    target=target,
                    item=(*box, target, candidate.confidence),
                )
                result["source"] = candidate.source
            result["hint"] = True
            self.last = (digest, time.monotonic(), result)
            return dict(result)
        result = self._exact(frame, target, query, parts, cancel)
        if self._confirmed is not None and not result["protected"]:
            self.last = digest, time.monotonic(), dict(result)
        return result

    def _exact(self, frame, target, query, parts, cancel, *, table=False):
        folded = Word.parse(query).look
        close = [p for p in parts if Word.parse(p[4]).look == folded and p[5] >= 0.72]
        # The small model omits punctuation, has no ё, and can split compound
        # labels. Require independent full-line recognition before arming F10.
        checks = proposals(parts, target)
        if not checks or len(checks) > (24 if table else 16):
            self._confirmed = None
            return verdict("Не могу выделить одну подпись.")
        full, cache = self._verify(frame, checks, cancel)
        check(cancel)
        if private(full):
            self.reset()
            return verdict(
                "Похоже на закрытые данные. Проверь окно вручную.", protected=True
            )
        self._confirmed = cache
        full = captions(full)
        # Consider only independent boxes. Preserve the short box if the
        # second reader discards a leading non-text icon as decoration.
        first = distinct(
            [
                p
                for p in close
                if any(same(p, q) and literal(q[4]) == query for q in full)
            ]
        )
        ranked = self.ranker.rank(target, full)
        literal_items = [p for p in full if literal(p[4]) == query]
        exact = distinct(literal_items)
        if len(exact) > 1:
            result = verdict(
                "Вижу несколько одинаковых подписей.", target=target, item=exact[0]
            )
        elif not exact:
            result = verdict("Нет подтверждённого совпадения.")
        else:
            # Prefer the tight recognition box over a second crop with an icon.
            item = max(
                literal_items,
                key=lambda p: (bool(first and first[0][:4] == p[:4]), p[5]),
            )
            # The detector may have joined several words from the same row.
            # Always withhold a click for conflicting or partial readings.
            agreed = len(first) == 1 and same(first[0], item)
            if not first:
                folded = normalized(target)
                partial = distinct(
                    [p for p in parts if normalized(p[4]) == folded and p[5] >= 0.8]
                )
                agreed = len(partial) == 1 and same(partial[0], item)
            reliable = any(
                score >= self.ranker.threshold and p == item for score, p in ranked
            )
            permitted = (
                agreed
                and len(first) <= 1
                and reliable
                and item[5] >= 0.80
                and self.index.complete
                and len(full) < 220
                and len(normalized(target)) >= 2
                and not dangerous(item[4])
            )
            result = verdict(
                "Вижу цель. Проверь выделение перед F10."
                if permitted
                else "Надпись видна. Не уверена в точке нажатия.",
                item=item,
                target=target,
                unique=True,
                safe=permitted,
            )
        check(cancel)
        return result
