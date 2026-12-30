"""A small selector for an explicitly named pictogram. No OS access or actions."""

from __future__ import annotations

import hashlib
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .glyph_vocab import INDEX, NAMES, SYNONYMS, UI_NAMES
from .glyphs import _RELATED
from .language import clean
from .quick_ocr import check

# Only unambiguous, complete labels in a request for a symbol. Never drop
# position, negation, a number, an application name or a second noun phrase.
_LABELS = {
    **SYNONYMS,
    **UI_NAMES,
    "жирное начертание": "bold",
    "полужирное начертание": "bold",
    "начертание курсивом": "italic",
    "перечеркнутый": "strikethrough",
    "зачеркнутый": "strikethrough",
    "зачеркивание": "strikethrough",
    "по левому краю": "align left",
    "выровнять влево": "align left",
    "по правому краю": "align right",
    "выровнять вправо": "align right",
    "выровнять по центру": "align center",
    "по центру": "align center",
    "по ширине": "justify",
    "маркированный список": "bullets",
    "уменьшить отступ": "decrease indent",
    "увеличить отступ": "increase indent",
    "нижний индекс": "subscript",
    "верхний индекс": "superscript",
    "сбросить форматирование": "clear formatting",
    "цвет выделения": "highlight",
    "удаления": "delete",
    "сохранения": "save",
    "настроек": "settings",
    "поиска": "search",
    "справки": "help",
    "без звука": "mute",
    "вставки": "paste",
    "вставить": "paste",
    "копирования": "copy",
    "повтора": "redo",
    "отмены": "undo",
    "уведомлений": "notification",
    "проводника": "folder",
    "обновления": "reload",
    "обновить страницу": "reload",
    "свернуть окно": "minimize",
    "новой вкладки": "new",
    "новая вкладка": "new",
    "новую вкладку": "new",
    "закрыть вкладку": "close",
    "закрытия вкладки": "close",
    "плюса": "new",
    "минуса": "minimize",
    "лупы": "search",
    "пуск": "start",
    "представление задач": "task view",
    "фильтра": "filter",
    "диаграмма": "chart",
    "печати": "print",
    "масштаб плюс": "zoom in",
    "масштаб минус": "zoom out",
    "еще": "more",
    "другие параметры": "more",
    "параметры": "settings",
    "шестеренки": "settings",
    "закладка": "favorites",
    "звездочка": "favorites",
    "звездочки": "favorites",
    "камеры": "camera",
    "микрофона": "microphone",
    "вырезать": "cut",
    "кисти": "brush",
    "прикрепить": "attach",
    "скрепки": "attach",
    "скачать": "download",
    "общий доступ": "share",
    "отправить": "send",
    "копировать": "copy",
    "список": "list",
    "сетка": "grid",
    "правка": "edit",
    "карандаш": "edit",
    "открыть": "open",
    "переводчик": "language",
    "истории": "history",
    "экспорт": "export",
    "импорт": "import",
    "папки": "folder",
    "папка": "folder",
    "три точки": "more",
    "многоточие": "more",
    "ссылка": "link",
    "ссылки": "link",
    "люди": "people",
    "контакты": "people",
    "воспроизведение": "play",
    "воспроизведения": "play",
    "запись": "record",
    "нумерация": "numbering",
    "облако": "cloud",
    "наушники": "headphones",
    "будильник": "alarm",
    "таблица": "table",
    "таблицы": "table",
    "обрезать": "crop",
    "глаз": "eye",
    "щит": "shield",
    "загрузить": "upload",
    "питание": "power",
    "блютуз": "bluetooth",
    "батарея": "battery",
    "метка": "tag",
    "код": "code",
    "книга": "book",
    "карта": "map",
    "карты": "map",
    "воспроизвести": "play",
    "корзины": "delete",
    "почты": "mail",
    "профиля": "profile",
    "сохранить": "save",
    "облака": "cloud",
    "веб камеры": "camera",
    "календаря": "calendar",
    "клавиатуры": "keyboard",
    "увеличения": "zoom in",
    "уменьшения": "zoom out",
    "закрыть": "close",
    "телефон": "call",
    "часы": "history",
    "домика": "home",
}
_REQUEST = re.compile(
    r"(?:(?:широ|пожалуйста|где|здесь|находится|мне|найди|выдели|покажи|подсвети|укажи|найти|отметь|показывай|find|show|me|the|locate|where|is)\s+){0,6}"
    r"(?:(?:значок|значка|пиктограмму|пиктограмма|иконку|иконка|иконки|icon)(?: (?:для|of|for))? (.+)|(.+) (?:icon|значок))"
)


def concept(label):
    if not isinstance(label, str) or len(label) > 100 or "\0" in label:
        return None
    name = _LABELS.get(clean(label))
    return name if name in INDEX and name != "other" else None


def requested(query):
    if not isinstance(query, str) or not 1 <= len(query) <= 180 or "\0" in query:
        return None
    m = _REQUEST.fullmatch(clean(query))
    if not m:
        return None
    label = m[1] or m[2]
    # Punctuation can encode direction or a second alternative.
    if re.search(r"[+−=/\\;&|]", query):
        return None
    return concept(label)


@dataclass
class Geometry:
    items: list
    pts: np.ndarray
    scores: np.ndarray
    general: np.ndarray
    context: np.ndarray
    near: np.ndarray


def geometry(items, size):
    w, h = size
    n = len(items)
    if not 0 < n <= 180:
        raise ValueError("Expected 1 to 180 observed shapes")
    pts = np.asarray([g.point for g in items], np.float32)
    scores = np.zeros((n, len(NAMES)), np.float32)
    for j, g in enumerate(items):
        for k, p in g.labels:
            scores[j, INDEX[k]] = p
    edges = np.asarray([g.box for g in items], np.float32) * np.array(
        [w, h, w, h], np.float32
    )
    width, height = np.maximum(1, edges[:, 2:] - edges[:, :2]).T
    radius = np.sqrt(width * height)
    x, y = pts.T
    dx = x[None, :] - x[:, None]
    dy = y[None, :] - y[:, None]
    ax, ay = np.abs(dx), np.abs(dy)
    delta = np.maximum(ax, ay)
    similar = np.exp(-np.abs(np.log(radius[:, None] / radius[None, :])))
    near = delta < np.maximum(10, radius[:, None] * 0.43)
    aligned = (ay <= np.clip(height[:, None] * 0.32, 5, 16)) & (ax >= 10) & ~near
    stack = (ax <= np.clip(width[:, None] * 0.32, 5, 16)) & (ay >= 10) & ~near
    dist = similar / (1 + (delta / 64) ** 2)
    vis = np.asarray([g.conf for g in items], np.float32)
    row = aligned * dist
    col = stack * dist

    def band(raw):
        s = raw @ vis
        return np.minimum(s * 0.5, 1.0)

    top = scores.max(1)
    alt = np.partition(scores, -2, axis=1)[:, -2]
    nx, ny = x / w, y / h
    general = np.column_stack(
        (
            top,
            alt,
            top - alt,
            vis,
            scores.sum(1),
            np.minimum(width / 48, 1),
            np.minimum(height / 48, 1),
            np.minimum(width / height, height / width),
            1 / (1 + ((radius - 20) / 15) ** 2),
            nx,
            ny,
            nx < 0.15,
            nx > 0.8,
            ny < 0.19,
            ny > 0.86,
            (h - y) < 64,
            y < 52,
            x < 76,
            (w - x) < 152,
            band(row),
            band(col),
            band(row * (dx < 0)),
            band(row * (dx > 0)),
            np.minimum(row.sum(1) * 0.25, 1),
            np.minimum(col.sum(1) * 0.25, 1),
            band(dist * ~near),
        )
    ).astype(np.float32)
    neighborhood = (row + 0.52 * col) @ scores
    neighborhood /= np.maximum(1, neighborhood.sum(1, keepdims=True))
    return Geometry(items, pts, scores, general, neighborhood, near)


def channels(s, label):
    direct = s.scores[:, INDEX[label]]
    extra = _RELATED.get(label, ())
    approx = s.scores[:, [INDEX[k] for k in extra if k in INDEX]].sum(1)
    other = (direct[None, :] * (~s.near)).max(axis=1)
    win = direct - other
    gap = direct - s.general[:, 0]
    return np.column_stack(
        (
            direct,
            direct > 0.02,
            direct > 0.75,
            direct > 0.95,
            np.log1p(999 * direct) / 7,
            np.sqrt(direct),
            direct / (0.02 + s.general[:, 0]),
            approx,
            other,
            win,
            np.maximum(win, 0),
            gap,
            direct == s.general[:, 0],
        )
    ).astype(np.float32)


def features(s, label, table=None):
    basic = channels(s, label)
    if table is None:
        return np.column_stack((basic, s.general))
    affinity = table[INDEX[label]]
    rel = s.context @ affinity
    co = s.scores @ affinity
    return np.column_stack(
        (basic, s.general, rel, co, rel * basic[:, 0], co * basic[:, 0])
    )


def crop_near(pts, i, span=10):
    return np.abs(pts - pts[i]).max(1) < span


K = 24


def select(matrix):
    # Fixed before learning or consulting a target. Keep several alternatives
    # per request, including likely look-alikes and high-confidence glyphs.
    priority = 3.0 * matrix[:, 0] + 0.4 * matrix[:, 7] + 0.017 * matrix[:, 13]
    return np.argsort(-priority, kind="stable")[:K]


def embeddings(s, label, table=None):
    x = features(s, label, table)
    ix = select(x)
    return x[ix], ix


def predict(net, x):
    h = x @ net["w"] + net["b"]
    return (h / (1 + np.exp(-np.clip(h, -40, 40)))) @ net["v"] + net["bias"]


def mass(a, z, mask, idx):
    best = float(z[idx])
    next_best = float(z[~mask].max(initial=-15))
    other = float(a[~mask, 0].max(initial=0))
    m = max(0.0, best)
    p = np.exp(z - m)
    post = float(p[mask].sum() / (p.sum() + np.exp(-m)))
    return np.asarray(
        [
            1,
            post,
            np.clip(best / 8, -1, 1),
            np.clip((best - next_best) / 7, 0, 1),
            a[idx, 0],
            other,
            a[idx, 7],
            a[idx, 0] - other,
            a[idx, 19],
            a[idx, 20],
            a[idx, 32],
            a[idx, 33],
            a[idx, 16],
        ],
        np.float32,
    )


def values(net, matrix, positions):
    z = predict(net, matrix)
    j = int(z.argmax())
    mask = crop_near(positions, j)
    features = mass(matrix, z, mask, j)
    backup = float(matrix[~mask, 0].max(initial=0))
    return j, z, features, backup


def normalized_bank(q):
    if q.shape != (len(NAMES), 4, 384) or q.dtype != np.int8:
        raise ValueError("Incorrect icon prototypes")
    data = q.astype(np.float32)
    data /= np.maximum(1, np.linalg.norm(data, axis=-1, keepdims=True))
    return data


def compare(items, label, bank):
    # 384 = 128 learned and 256 bitmap features. Preserve the two spaces
    # separately: thresholded line art can match across very different palettes.
    proto = bank[INDEX[label]]
    d = np.stack([v.descriptor for v in items])
    a = np.clip((d[:, :128] @ proto[:, :128].T) / 0.64, 0, 1)
    b = np.clip((d[:, 128:] @ proto[:, 128:].T) / 0.36, 0, 1)
    score = 0.6 * a + 0.4 * b
    return np.column_stack(
        (
            a.max(1),
            b.max(1),
            np.maximum(0, score.max(1)),
            np.sqrt((a * b).max(1)),
            np.minimum(a, b).max(1),
            np.partition(score, -2, axis=1)[:, -2],
        )
    ).astype(np.float32)


def picture(s, label, bank, table=None):
    local = features(s, label)
    ref = compare(s.items, label, bank)
    strength = ref[:, 2]
    second = (strength[None, :] * ~s.near).max(1)
    joint = np.column_stack(
        (
            local,
            ref,
            strength - second,
            ref[:, 2] * local[:, 0],
            ref[:, 1] * local[:, 0],
            ref[:, 0] - local[:, 0],
            ref[:, 2] * local[:, 13],
        )
    )
    priority = (
        2.5 * local[:, 0] + 0.19 * local[:, 7] + strength**2 + 0.025 * local[:, 13]
    )
    ix = np.argsort(-priority, kind="stable")[:K]
    if table is not None:
        joint = np.column_stack((joint, features(s, label, table)[:, -4:]))
    return joint[ix], ix


# Fixed on development only. The general pointer continues to use its own
# threshold. A refusal here must never fall back to nearest text.
CUT = 0.86
DIRECT = 0.5
OTHER = 0.55
SHAPES = {"w": (39, 24), "b": (24,), "v": (24,), "bias": (), "calib": (13,)}


def load_model(path):
    if not 0 < Path(path).stat().st_size <= 8192:
        raise ValueError("Invalid symbol ranker size")
    with np.load(path, allow_pickle=False) as f:
        if set(f.files) != set(SHAPES) or len(f.files) != len(SHAPES):
            raise ValueError("Unexpected symbol parameters")
        if any(r.file_size > 5120 for r in f.zip.infolist()):
            raise ValueError("Unexpected symbol payload")
        params = {k: f[k] for k in SHAPES}
    for k, x in params.items():
        if (
            x.shape != SHAPES[k]
            or x.dtype != np.float32
            or not np.isfinite(x).all()
            or np.abs(x).max() > 64
        ):
            raise ValueError("Invalid symbol parameters")
        x.setflags(write=False)
    return params


ORIGINAL = (CUT, DIRECT, OTHER)
STROKES = (0.77, 0.70, 0.65)


def decision(params, s, label, limits=ORIGINAL):
    """Return a provisional point, calibrated score, and reason to skip it."""
    if s is None or label not in INDEX or label == "other":
        return None, 0.0, "missing"
    x, ix = embeddings(s, label)
    i, _, sig, backup = values(params, x, s.pts[ix])
    conf = float(1 / (1 + np.exp(-np.clip(params["calib"] @ sig, -30, 30))))
    reason = None
    threshold, direct, second = limits
    if backup > second:
        reason = "competing"
    elif x[i, 0] <= direct or conf < threshold:
        reason = "weak"
    return s.items[ix[i]], conf, reason


class StrokeEncoder:
    """Dedicated encoder. The general OCR pointer keeps its original weights."""

    def __init__(self, path):
        import json

        from .ocr import session

        self.net = session(path, threads=1)
        meta = self.net.get_modelmeta().custom_metadata_map
        if tuple(json.loads(meta.get("labels", "[]"))) != NAMES:
            raise ValueError("Incompatible icon vocabulary")


class SymbolPoint:
    """Explicit icon name only. No user image is retained. Reuse one set of
    features for unchanged pixels from the same stream, expiring after ttl.
    """

    def __init__(self, path, encoder, ttl=2.0, *, strokes=None):
        self.limits = STROKES if strokes is not None else ORIGINAL
        self.strokes = strokes
        self.params = load_model(path)
        self.encoder = encoder
        self.ttl = ttl
        self.clear()

    def clear(self):
        self.cached = None

    def suggest(self, bgr, label, cancel=lambda: False):
        from .glyph_dense import dense_candidates
        from .window_point import Hint

        if label not in INDEX or label == "other":
            self.clear()
            return None
        try:
            check(cancel)
            if (
                not isinstance(bgr, np.ndarray)
                or bgr.dtype != np.uint8
                or bgr.ndim != 3
                or bgr.shape[2] != 3
                or min(bgr.shape[:2]) < 1
            ):
                raise ValueError("Expected uint8 BGR pixels")
            bgr = np.ascontiguousarray(bgr)
            size = bgr.shape[1], bgr.shape[0]
            sig = hashlib.blake2b(bgr, digest_size=16).digest()
            now = time.monotonic()
            if (
                not self.cached
                or not 0 <= now - self.cached[0] < self.ttl
                or (size, sig) != self.cached[1]
            ):
                self.clear()
                if self.strokes is not None:
                    self.encoder = StrokeEncoder(self.strokes)
                    self.strokes = None
                items = dense_candidates(self.encoder, bgr, 180)
                check(cancel)
                info = geometry(items, size) if items else None
                if self.ttl > 0:
                    self.cached = (time.monotonic(), (size, sig), info)
            else:
                info = self.cached[2]
            result, confidence, decline = decision(
                self.params, info, label, self.limits
            )
            check(cancel)
            return (
                None if decline else Hint(result.point, result.box, confidence, "glyph")
            )
        except Exception:
            self.clear()
            raise
