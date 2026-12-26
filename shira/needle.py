"""Read-only, pixel-based search in a single explicitly selected exercise.

The host owns input, confirmation, window focus, and stopping. No source text,
page stream, event log, random seed, UIA labels or answer data enter the solver.
"""

from __future__ import annotations

import hashlib
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .drag import _decode, _identity, _Stop
from .ocr import OCR, session

_BODY = (26, 138, 800, 748)
_TARGET = (26, 54, 800, 122)
_FRAME = (104, 134, 184)
_ACTIVE = (246, 187, 89)
_GOOD = (76, 213, 179)
_BAD = (244, 115, 137)
_MUTED = (165, 184, 210)
_DIGITS = (63, 6, 91, 79, 102, 109, 125, 7, 127, 111)
_WORD = (240, 242, 235)
_SKY = (24, 32, 53)
_MODES = ("auto", "word", "phrase", "visual")


def _check(cancel):
    if cancel():
        raise _Stop("cancelled", "Поиск остановлен.", True)


def _mask(rgb, colour, tolerance=8):
    return cv2.inRange(
        rgb, tuple(v - tolerance for v in colour), tuple(v + tolerance for v in colour)
    )


def _ring(rgb, rect, colour):
    l, t, r, b = rect
    if not (0 <= l < r - 6 <= rgb.shape[1] - 6 and 0 <= t < b - 6 <= rgb.shape[0] - 6):
        return False
    strips = (
        rgb[t : t + 3, l:r],
        rgb[b - 3 : b, l:r],
        rgb[t:b, l : l + 3],
        rgb[t:b, r - 3 : r],
    )
    return all(
        cv2.countNonZero(_mask(strip, colour)) == strip.size // 3 for strip in strips
    )


def _counter(mask, right):
    result = 0
    for i in range(4):
        x = right - i * 16
        code = 0
        for bit, (u, v) in enumerate(
            ((5, 0), (10, 5), (10, 13), (5, 18), (0, 13), (0, 5), (5, 9))
        ):
            piece = mask[19 + v : 21 + v, x + u : x + u + 2]
            if piece.any():
                if not piece.all():
                    raise _Stop("counter", "Не вижу номер страницы целиком.")
                code |= 1 << bit
        if not code:
            if mask[19:39, right - 48 : x + 12].any():
                raise _Stop("counter", "Не вижу номер страницы целиком.")
            break
        if code not in _DIGITS:
            raise _Stop("counter", "Не удаётся прочесть номер страницы.")
        result += _DIGITS.index(code) * 10**i
    return result


def _digest(array):
    return hashlib.sha256(np.ascontiguousarray(array)).digest()


@dataclass(frozen=True)
class _Page:
    frame: np.ndarray
    offset: tuple
    shape: tuple
    state: str
    number: int
    total: int
    kind: str
    sample: np.ndarray

    def box(self, rect):
        h, w = self.shape
        x, y = self.offset
        l, t, r, b = rect
        return [(l + x) / w, (t + y) / h, (r + x) / w, (b + y) / h]

    def action(self, hit):
        bounds = self.box(hit or _BODY)
        l, t, r, b = bounds
        return {
            "op": 35 if hit else 34,
            "proof": "needle",
            "arg": "",
            "point": [(l + r) / 2, (t + b) / 2],
            "source_box": bounds,
            "target_box": self.box(_TARGET),
            "label": "Выбрать совпадение" if hit else "Следующая страница",
        }

    def signature(self):
        return (
            self.shape,
            self.offset,
            self.kind,
            self.total,
            _digest(self.frame[57:119, 29:797]),
        )


def _observe(rgb):
    # Native client pixels are DPI-aware. Locate the viewport frame before
    # inspecting its client area, allowing arbitrary window chrome and offsets.
    mask = _mask(rgb, _FRAME)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rects = [cv2.boundingRect(c) for c in contours if cv2.contourArea(c) > 350000]
    if len(rects) != 1 or rects[0][2:] != (774, 610):
        raise _Stop(
            "layout", "Нужен видимый целиком экран упражнения в исходном масштабе."
        )
    x, y = rects[0][:2]
    x -= 26
    y -= 138
    frame = rgb[y : y + 832, x : x + 866]
    if (
        x < 0
        or y < 0
        or frame.shape[:2] != (832, 866)
        or not _ring(frame, _BODY, _FRAME)
    ):
        raise _Stop("layout", "Покажи область поиска целиком.")
    state = next(
        (
            name
            for name, colour in (("active", _ACTIVE), ("won", _GOOD), ("miss", _BAD))
            if _ring(frame, _TARGET, colour)
        ),
        None,
    )
    if state is None:
        raise _Stop("reference", "Проверь, виден ли образец в верхней рамке.")
    digits = _mask(frame[:42], _MUTED)
    page, total = (_counter(digits, x) for x in (688, 782))
    if not 1 <= page <= total <= 1000:
        raise _Stop("counter", "Не удаётся проверить количество страниц.")
    thumb = _mask(frame[141:745, 817:834], _GOOD)
    length = max(18, 604 // total)
    start = (604 - length) * (page - 1) // max(1, total - 1)
    if (
        cv2.countNonZero(thumb) != 17 * length
        or not thumb[start : start + length].all()
    ):
        raise _Stop("scrollbar", "Положение прокрутки не совпадает с номером страницы.")
    visual = bool(_mask(frame[62:72, 38:48], _SKY).all())
    colour = _SKY if visual else _WORD
    field = frame[141:745, 29:797]
    if (
        not _mask(frame[62:72, 38:48], colour).all()
        or cv2.countNonZero(_mask(field, colour)) < field.size // 5
    ):
        raise _Stop("obscured", "Поле поиска закрыто или изменилось.")
    if visual:
        sample = frame[63:114, 385:441]
        kind = "visual"
        if len(_figures(sample)) != 1:
            raise _Stop("reference", "Не вижу отдельную фигуру в рамке образца.")
    else:
        strip = frame[77:99, 49:777]
        ink = strip[:, :, 1].reshape(22, 56, 13).min((0, 2)) < 175
        occupied = np.flatnonzero(ink)
        if len(occupied) < 2 or occupied[0] != 0 or occupied[-1] >= 54:
            raise _Stop("reference", "Не вижу образец слова или выражения целиком.")
        n = int(occupied[-1]) + 1
        if (np.diff(occupied) > 2).any():
            raise _Stop("reference", "В верхней строке есть неразборчивый участок.")
        sample = strip[:, : n * 13]
        kind = "word" if occupied.size == n else "phrase"
    return _Page(frame, (x, y), rgb.shape[:2], state, page, total, kind, sample)


def _figures(field):
    # Foreground components provide hypotheses at their observed positions.
    # The renderer can move or shuffle all objects without changing the rule.
    ink = cv2.bitwise_not(cv2.inRange(field, (0, 0, 0), (150, 150, 150)))
    contours, _ = cv2.findContours(ink, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [cv2.boundingRect(c) for c in contours if cv2.contourArea(c) > 230]


def _visual(page):
    refx, refy, refw, refh = _figures(page.sample)[0]
    if not 26 <= refw <= 54 or not 28 <= refh <= 49:
        raise _Stop("reference", "Фигура в рамке показана не полностью.")
    items = _figures(page.frame[141:745, 29:797])
    if not items or len(items) > 160:
        raise _Stop("objects", "Не удалось разделить фигуры на поле.")
    for x, y, w, h in sorted(items, key=lambda r: (r[1], r[0])):
        if w != refw or h != refh:
            continue
        l, t = 29 + x - refx, 141 + y - refy
        if 29 <= l <= 797 - 56 and 141 <= t <= 745 - 51:
            yield (l + 1, t + 1, l + 56, t + 50), page.frame[t : t + 51, l : l + 56], ()


def _words(page):
    # Cell pitch is a property of the displayed monospaced exercise font.
    # Reject dissimilar sequences by ink area, then compare full RGB strokes.
    ref = page.sample
    n = ref.shape[1] // 13
    field = page.frame[146:740, 49:777]
    binary = cv2.inRange(field, (0, 0, 0), (185, 185, 185))
    areas = cv2.integral(binary)
    ys = np.arange(0, 594, 27)[:, None]
    xs = np.arange(0, 728, 13)[None, :]
    ink = (
        areas[ys + 22, xs + 13]
        - areas[ys, xs + 13]
        - areas[ys + 22, xs]
        + areas[ys, xs]
    ) // 255
    target = (cv2.inRange(ref, (0, 0, 0), (185, 185, 185)).reshape(22, n, 13) > 0).sum(
        (0, 2)
    )
    windows = np.lib.stride_tricks.sliding_window_view(ink, n, axis=1)
    candidates = np.argwhere((np.abs(windows - target) <= 10).all(axis=2))
    for row, col in candidates.tolist():
        t, l = 146 + row * 27, 49 + col * 13
        r = l + 13 * n
        nearby = []
        for i in (col - 1, col + n):
            if 0 <= i < 56 and ink[row, i]:
                a = 49 + i * 13
                nearby.append(page.frame[t : t + 22, a : a + 13])
        # A horizontal stroke in this font is a hyphen or underscore.
        # Both belong to a token, even when a font makes them very thin.
        if any(_connector(glyph) for glyph in nearby):
            continue
        yield (l, t, r, t + 22), page.frame[t : t + 22, l:r], nearby


def _connector(glyph):
    ink = glyph[:, :, 1] < 185
    occupied = np.flatnonzero(ink.any(axis=1))
    if not len(occupied) or occupied[-1] - occupied[0] > 1:
        return False
    return bool(
        np.lib.stride_tricks.sliding_window_view(ink, 4, axis=1).all(axis=2).any()
    )


def _detail(a, b):
    # Preserve the smallest change in a long phrase: inspect the worst local
    # patch at original resolution rather than shrinking the entire phrase.
    delta = cv2.absdiff(a, b)
    y, x = divmod(int(delta.argmax()) // 3, delta.shape[1])
    peak = int(delta[y, x].max())
    if peak > 120:
        return None
    if peak == 0:
        y, x = a.shape[0] // 2, a.shape[1] // 2
    t = max(0, min(a.shape[0] - 22, y - 11))
    l = max(0, min(a.shape[1] - 13, x - 6))
    return np.concatenate(
        (a[t : t + 22, l : l + 13], b[t : t + 22, l : l + 13]), axis=2
    ), peak


def _proof(frame, hit):
    # Exclude precisely the three-pixel success border. The interior and
    # everything else in the viewport must be unchanged after the click.
    l, t, r, b = hit
    field = frame[138:748, 26:800].copy()
    x, y = l - 26, t - 138
    w, h = r - l, b - t
    region = field[y - 2 : y + h + 2, x - 2 : x + w + 2]
    region[:3] = region[-3:] = 0
    region[:, :3] = region[:, -3:] = 0
    return _digest(field)


@dataclass(frozen=True)
class _Pending:
    identity: tuple
    before: bytes
    signature: tuple
    query_hash: bytes
    number: int
    hit: tuple | None
    proof: bytes | None
    confidence: float


def _screen_identity(screen):
    ident = _identity(screen)
    if str(ident[2]).casefold() != "shironeedle.exe" or ident[3] != "ShiroNeedleLab":
        raise _Stop("application", "Выбери окно упражнения «Иголка в стоге».", True)
    return ident


def _raw_identity(rgb):
    if (
        not isinstance(rgb, np.ndarray)
        or rgb.dtype != np.uint8
        or rgb.ndim != 3
        or rgb.shape[2] != 3
        or min(rgb.shape[:2]) < 160
        or max(rgb.shape[:2]) > 4096
    ):
        raise _Stop("pixels", "Нужен снимок окна в формате RGB.")
    return rgb.shape


def _frame_digest(screen, raw):
    if raw:
        return _digest(screen)
    pixels = screen.get("pixels")
    if not isinstance(pixels, str) or len(pixels) > 10666668 or not pixels.isascii():
        raise _Stop("pixels", "Нужен снимок окна в формате RGB PNG.")
    return hashlib.sha256(pixels.encode("ascii")).digest()


class Needle:
    """Single-use proposal chain. Only hashes and the proposed rectangle persist."""

    def __init__(self, models: Path, base: Path | None = None):
        self.models = Path(models)
        self.base = Path(base) if base is not None else None
        self.net = None
        self.ocr = None
        self._pending = None

    def cancel(self):
        self._pending = None

    def solve(
        self, screen: dict, mode="auto", cancel=lambda: False, *, before=None, query=""
    ):
        return self._solve(screen, mode, cancel, before, query, False)

    def solve_rgb(
        self,
        rgb: np.ndarray,
        mode="auto",
        cancel=lambda: False,
        *,
        before=None,
        query="",
    ):
        return self._solve(rgb, mode, cancel, before, query, True)

    def _verify_query(self, page, query):
        if not query:
            return
        if page.kind == "visual":
            raise _Stop("query", "Для рисунка выбери поиск по видимому образцу.")
        if self.base is None:
            raise _Stop(
                "ocr", "Для сверки заданного текста нет локального распознавания."
            )
        if self.ocr is None:
            try:
                self.ocr = OCR(self.base, 1)
            except Exception as error:
                raise _Stop(
                    "ocr", "Не удалось загрузить распознавание строки образца."
                ) from error
        bgr = cv2.cvtColor(page.sample, cv2.COLOR_RGB2BGR)
        w = bgr.shape[1]
        try:
            readings = self.ocr.read(bgr, [(0, 0, w, 22), (0, 2, w, 20)])
        except Exception as error:
            raise _Stop("ocr", "Не удалось прочитать строку образца.") from error
        if not any(
            conf >= 0.84 and unicodedata.normalize("NFC", value) == query
            for value, conf in readings
        ):
            raise _Stop(
                "query", "Не смогла подтвердить, что образец совпадает с запросом."
            )

    def _find(self, page, cancel):
        if self.net is None:
            try:
                self.net = session(self.models / "needle.onnx", 1)
            except Exception as error:
                raise _Stop(
                    "model", "Не удалось загрузить модель поиска.", True
                ) from error
        entries = []
        patches = []
        for box, candidate, sides in (
            _visual(page) if page.kind == "visual" else _words(page)
        ):
            _check(cancel)
            evidence = _detail(page.sample, candidate)
            if evidence is None:
                continue
            detail, peak = evidence
            i = len(patches)
            patches.append(detail)
            for side in sides:
                patches.append(np.concatenate((side, side), axis=2))
            entries.append((box, peak, i, len(sides)))
        if not entries:
            return None, 1.0
        data = np.stack(patches).transpose(0, 3, 1, 2).astype(np.float32) / 255
        try:
            raw = self.net.run(None, {"rgb": data})
            if len(raw) != 2 or any(
                arr.shape != (len(patches), 1) or not np.isfinite(arr).all()
                for arr in raw
            ):
                raise ValueError("prediction")
            same, boundary = (
                1 / (1 + np.exp(-arr.ravel().clip(-60, 60))) for arr in raw
            )
        except Exception as error:
            raise _Stop("model", "Не удалось проверить совпадение.", True) from error
        hits = []
        uncertain = False
        for rect, peak, i, k in entries:
            score = float(same[i])
            if score < 0.35 or peak > 36:
                continue
            edges = boundary[i + 1 : i + 1 + k]
            edge = float(edges.min()) if k else 1.0
            if edge < 0.50:
                continue
            if score < 0.95 or edge < 0.98:
                uncertain = True
                continue
            hits.append((rect, min(edge, score)))
        if page.kind == "visual" and len(hits) > 1:
            raise _Stop(
                "ambiguous", "Вижу несколько одинаковых фигур. Выбери нужную вручную."
            )
        if not hits and uncertain:
            raise _Stop(
                "uncertain",
                "Есть похожий фрагмент, но точное совпадение не подтверждено.",
            )
        return hits[0] if hits else (None, 1.0)

    def _solve(self, screen, mode, cancel, before, query, raw):
        previous = self._pending if before is not None else None
        self._pending = None
        result = {
            "status": "ask",
            "kind": "unknown",
            "step": "",
            "confidence": 0.0,
            "move_match": False if before is not None else None,
            "visited": previous.number if previous else 0,
            "text": "",
            "reason": "",
            "found": False,
        }
        try:
            _check(cancel)
            if mode not in _MODES:
                raise _Stop("mode", "Выбери поиск слова, выражения или рисунка.")
            if not isinstance(query, str) or len(query) > 128:
                raise _Stop("query", "Проверь строку для поиска.")
            query = unicodedata.normalize("NFC", " ".join(query.split()))
            query_hash = hashlib.sha256(
                query.encode("utf-8", errors="replace")
            ).digest()
            identity = _raw_identity if raw else _screen_identity
            current = identity(screen)
            if before is not None:
                if previous is None:
                    raise _Stop("pending", "Нет ожидаемого шага. Начни поиск заново.")
                if current != previous.identity or identity(before) != current:
                    raise _Stop(
                        "window", "Окно поиска изменилось. Выбери его заново.", True
                    )
                if _frame_digest(before, raw) != previous.before:
                    raise _Stop(
                        "stale", "Предыдущий снимок не совпадает с проверенным.", True
                    )
                if query and query_hash != previous.query_hash:
                    raise _Stop("query", "Строка поиска изменилась.")
                query_hash = previous.query_hash
            frame = screen if raw else _decode(screen)
            _check(cancel)
            page = _observe(frame)
            result.update(kind=page.kind, page=page.number, pages=page.total)
            if mode not in ("auto", page.kind):
                raise _Stop("mode", "Выбранный режим отличается от видимого образца.")
            if page.state == "miss":
                raise _Stop(
                    "miss",
                    "Программа отметила промах. Повторять нажатие не буду.",
                    True,
                )
            if previous is None:
                if page.state != "active" or page.number != 1:
                    raise _Stop(
                        "start",
                        "Нажми F5 в упражнении, чтобы начать с первой страницы.",
                    )
                self._verify_query(page, query)
            elif page.signature() != previous.signature:
                raise _Stop(
                    "changed",
                    "Образец, положение поля или число страниц изменились.",
                    True,
                )
            elif previous.hit:
                l, t, r, b = previous.hit
                if (
                    page.state != "won"
                    or page.number != previous.number
                    or not _ring(
                        rgb=page.frame, rect=(l - 2, t - 2, r + 2, b + 2), colour=_GOOD
                    )
                    or previous.proof != _proof(page.frame, previous.hit)
                ):
                    raise _Stop(
                        "unverified",
                        "Упражнение не подтвердило выбор. Поиск остановлен.",
                        True,
                    )
                _check(cancel)
                result.update(
                    status="done",
                    move_match=True,
                    confidence=previous.confidence,
                    text=f"Совпадение подтверждено на странице {page.number}.",
                    found=True,
                    reason="found",
                )
                return result
            elif page.state != "active" or page.number != previous.number + 1:
                raise _Stop(
                    "progress",
                    "Не удалось подтвердить переход на следующую страницу.",
                    True,
                )
            else:
                result["move_match"] = True
            _check(cancel)
            hit, confidence = self._find(page, cancel)
            _check(cancel)
            result.update(visited=page.number, confidence=round(confidence, 6))
            if hit is None and page.number == page.total:
                result.update(
                    status="done",
                    reason="not_found",
                    text=f"Проверено страниц — {page.total}. Точного совпадения нет.",
                )
                return result
            self._pending = _Pending(
                current,
                _frame_digest(screen, raw),
                page.signature(),
                query_hash,
                page.number,
                hit,
                _proof(page.frame, hit) if hit else None,
                result["confidence"],
            )
            result.update(
                status="ready",
                step="click" if hit else "scroll",
                action=page.action(hit),
                text=(
                    f"Вижу совпадение на странице {page.number}. Выбрать?"
                    if hit
                    else f"Страница {page.number} из {page.total} проверена. Листать дальше?"
                ),
            )
        except _Stop as error:
            result.update(status=error.status, reason=error.reason, text=error.text)
        return result
