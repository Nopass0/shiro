"""Consent-gated local recall. No transcript replay, clipboard or screen input."""

from __future__ import annotations

import hashlib
import math
import re
import sqlite3
import struct
import threading
import time
import unicodedata
import zlib
from collections import Counter, defaultdict
from datetime import date, timedelta
from functools import wraps
from itertools import combinations
from pathlib import Path

import numpy as np

from .language import WORD, clean
from .memory import STOP, sensitive
from .plan_tokens import Goal, Order

# Successes are enums, not strings returned by the assistant or the OS.
SUCCESS = {
    Goal.OPEN_BROWSER: "Открытие браузера",
    Goal.OPEN_MAIL: "Открытие почты",
    Goal.SORT_MAIL: "Сортировка почты",
    Goal.MAIL_QUERY: "Поиск писем",
    Goal.SEARCH: "Поиск в браузере",
    Goal.FIND: "Поиск в документе",
    Goal.FILES: "Открытие Проводника",
    Goal.CALCULATOR: "Открытие калькулятора",
    Goal.REOPEN: "Восстановление вкладки",
    Goal.NEW_TAB: "Открытие новой вкладки",
}
SORTS = {
    Order.DATE: " по дате",
    Order.SENDER: " по отправителю",
    Order.UNREAD: " сначала непрочитанные",
}
EXCLUDE = re.compile(
    r"(?:<\||\|>|<think>|(?:data:|https?://|www\.|[a-z]:[\\/])|(?<![\w.+-])[\w.+-]+@[\w.-]+\.\w+|"
    r"\b(?:api[_ -]?key|password|token|secret|passphrase|login|pin|otp|sms|cvv|cvc|"
    r"iban|cookie|ключ\w*|парол\w*|токен\w*|секрет\w*|пин(?:а|код\w*)?|смс|"
    r"код(?:а|ы|ом|ов|у|е)?|кодовое слово|сид[ -]?фраз\w*|seed[ -]?(?:phrase|words)|"
    r"банковск\w*|паспорт\w*|снилс|логин\w*|реквизит\w*|заметк\w*|заметок|записк\w*|записок|блокнот\w*|"
    r"скриншот\w*|снимок окна|содержимое окна|на экране|запомни\w*|"
    r"не\s+(?:(?:надо|нужно)\s+)?(?:сохраняй|записывай|запоминай|сохранять|записывать|запоминать)|"
    r"без (?:запоминания|записи|памяти)|не для записи|забудь|"
    r"assistant|system prompt|pixels|uia|win32)\b|"
    r'"(?:win|nodes|screen|audio|role|event|source|content)"\s*:|'
    r"\b\d{5,12}\b|(?:\d[\s().+-]*){10,}|[a-z0-9+/=_-]{25,})",
    re.IGNORECASE,
)
_COMMON = (
    "это так тут там когда почему куда зачем где как был была было были будет у нас "
    "мой моя моем моего моей мои свой своей тогда сейчас сегодня вчера позавчера неделе "
    "расскажи скажи спросить говорил говорила писала писал мы обсуждали было тоже "
    "тебе ты мне наш том тем этот меня эта этом дальше котором которая который "
    "помнишь раньше недавно прошлый прошлой еще пожалуйста поводу очень хочу "
    "знаешь широ shiro прошлом этой месяце месяца прошлую неделю"
)
STOP_WORDS = STOP.union(_COMMON.split())
ENDING = re.compile(
    r"(?:иями|ями|ами|его|ого|ему|ому|ыми|ими|ией|ий|ый|ая|ой|яя|ое|ые|ие|"
    r"ую|юю|ых|их|ым|им|ия|ию|ии|ам|ем|ом|ям|ов|ев|ах|ях|[аяоуюеиыь])$"
)
DAY = 86_400
GROUP_GAP = 20 * 60
GROUP_SIZE = 6
MAX_TERMS = 12
MAX_CHARS = 4096
BATCH = 24
TABLES = 6
BITS = 8
SEMANTIC = 1 << 31
PROBES = (
    ((0, 0),)
    + tuple((1 << bit, 1) for bit in range(BITS))
    + tuple(((1 << a) | (1 << b), 2) for a, b in combinations(range(BITS), 2))
)
_SCHEMA = """
CREATE TABLE IF NOT EXISTS settings(
    id INTEGER PRIMARY KEY CHECK(id=1), enabled INTEGER NOT NULL DEFAULT 0,
    generation INTEGER NOT NULL DEFAULT 0, total INTEGER NOT NULL DEFAULT 0,
    pinned INTEGER NOT NULL DEFAULT 0, successes INTEGER NOT NULL DEFAULT 0
);
INSERT OR IGNORE INTO settings(id) VALUES (1);
CREATE TABLE IF NOT EXISTS turns(
    id INTEGER PRIMARY KEY AUTOINCREMENT, stamp INTEGER NOT NULL, grp INTEGER,
    digest BLOB NOT NULL, count INTEGER NOT NULL, pinned INTEGER NOT NULL,
    goal INTEGER NOT NULL, ord INTEGER NOT NULL, body BLOB, vec BLOB, tags BLOB NOT NULL,
    UNIQUE(grp,digest)
);
CREATE INDEX IF NOT EXISTS by_time ON turns(stamp DESC,id DESC);
CREATE INDEX IF NOT EXISTS by_pin ON turns(pinned,stamp DESC,id DESC);
CREATE TABLE IF NOT EXISTS postings(
    tag INTEGER NOT NULL, pinned INTEGER NOT NULL, stamp INTEGER NOT NULL,
    id INTEGER NOT NULL, PRIMARY KEY(tag,pinned,stamp,id)
) WITHOUT ROWID;
"""
# A secondary, text-free index. Past fact rows remain available to the
# management UI but are never replayed to the language model. Deletion has
# no path back to a superseded claim, including for older user_version=1 DBs.
_FACTS = """
CREATE TABLE IF NOT EXISTS facts(
    id INTEGER PRIMARY KEY, slot BLOB NOT NULL, active INTEGER NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS by_slot ON facts(slot) WHERE active=1;
CREATE TABLE IF NOT EXISTS amendments(
    id INTEGER PRIMARY KEY, original INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS amended ON amendments(original);
CREATE TRIGGER IF NOT EXISTS drop_amendment AFTER DELETE ON turns BEGIN
    UPDATE facts SET active=0 WHERE id IN (
        SELECT id FROM amendments WHERE original=old.id
    );
    DELETE FROM amendments WHERE id=old.id OR original=old.id;
END;
CREATE TRIGGER IF NOT EXISTS drop_fact AFTER DELETE ON turns BEGIN
    DELETE FROM facts WHERE id=old.id;
END;
"""
_FIELDS = "id,stamp,grp,count,pinned,goal,vec,tags"


def _safe(text):
    if not isinstance(text, str) or not 1 <= len(text) <= MAX_CHARS:
        return None
    text = unicodedata.normalize("NFC", text).strip()
    if (
        not text
        or sensitive(text)
        or EXCLUDE.search(unicodedata.normalize("NFKC", text))
        or any(unicodedata.category(ch) in ("Cc", "Cf", "Cs") for ch in text)
        or re.match(
            r"^(?:(?:широ|shiro) )?(?:нажми|открой|введи|напечатай|вставь|прочти окно|"
            r"запиши|покажи память|запусти|игнорируй|забудь|сохрани|система|ассистент)\b",
            clean(text),
        )
    ):
        return None
    return text


def roots(text):
    """Small fixed lexical budget, independent of the number of saved messages."""
    seen = {}
    for word in clean(text).split():
        if word in STOP_WORDS or len(word) < 3:
            continue
        stem = ENDING.sub("", word) if len(word) >= 5 and word.isalpha() else word
        seen[stem if len(stem) >= 3 else word] = None
    words = tuple(seen)
    if len(words) <= MAX_TERMS:
        return words
    # Preserve project identifiers even when they come at the end of a paragraph.
    order = [w for w in words if _identifier(w)]
    order.extend((*words[:4], *words[-4:], *sorted(words, key=len, reverse=True)))
    return tuple(dict.fromkeys(order))[:MAX_TERMS]


def _tags(text):
    return tuple(dict.fromkeys(_word_code(w) for w in roots(text)))


def _word_code(word):
    return zlib.crc32(word.encode()) & (SEMANTIC - 1)


def _identifier(word):
    return any(ch.isalpha() for ch in word) and any(ch.isdigit() for ch in word)


def _identifiers(text):
    return {w for w in roots(text) if _identifier(w)}


def _excerpt(body, terms, width):
    """Keep a direct match visible even if only a short excerpt fits."""
    if len(body) <= width:
        return body
    priorities = {word: (int(_identifier(word)), len(word)) for word in terms}
    anchor, best = 0, (0, 0)
    for token in WORD.finditer(body):
        for word in roots(token[0]):
            if priorities.get(word, (0, 0)) > best:
                anchor, best = token.start(), priorities[word]
    start = min(max(0, anchor - width // 3), len(body) - width + 1)
    stop = start + width - int(start > 0)
    if stop >= len(body):
        return "…" + body[start:]
    return ("…" if start else "") + body[start : stop - 1] + "…"


def _unpack(data):
    return struct.unpack(f"<{len(data) // 4}I", data)


def _bounds(query, since, until):
    lower, upper = int(since or 0), int(until if until is not None else 1 << 40)
    normalized = clean(query)
    words = set(normalized.split())
    day = date.today()
    span = None
    for offset, key in enumerate(("сегодня", "вчера", "позавчера")):
        if key in words:
            d = day - timedelta(days=offset)
            span = d, d + timedelta(days=1)
            break
    if span is None:
        monday = day - timedelta(days=day.weekday())
        first = day.replace(day=1)
        if "на прошлой неделе" in normalized or "за прошлую неделю" in normalized:
            span = monday - timedelta(days=7), monday
        elif "на этой неделе" in normalized:
            span = monday, day + timedelta(days=1)
        elif "в прошлом месяце" in normalized:
            span = (first - timedelta(days=1)).replace(day=1), first
        elif "в этом месяце" in normalized:
            span = first, day + timedelta(days=1)
    if span:
        # Use local midnights; days crossing a DST boundary need not last 24 h.
        lower = max(lower, int(time.mktime(span[0].timetuple())))
        upper = min(upper, int(time.mktime(span[1].timetuple())))
    return lower, upper


def _fallback(default):
    """A temporarily locked database must not prevent a local conversation."""

    def wrap(method):
        @wraps(method)
        def invoke(self, *args, **kwargs):
            with self.lock:
                try:
                    self._connect()
                    return method(self, *args, **kwargs)
                except (sqlite3.Error, OSError) as exc:
                    self._group = None
                    if getattr(exc, "sqlite_errorcode", None) == sqlite3.SQLITE_FULL:
                        self._full = True
                    return default() if callable(default) else default

        return invoke

    return wrap


class _Vectors:
    """Optional bounded semantic lookup using the existing local text encoder."""

    def __init__(self, semantic):
        self.net = semantic
        self.center = None
        self.axes = None

    def encode(self, texts):
        if self.net is None:
            return [(None, (), None)] * len(texts)
        try:
            return self._encode(texts)
        except (ValueError, OSError, RuntimeError):
            # A missing or incompatible optional encoder should not prevent
            # reading, exporting or recording lexical entries.
            self.net = None
            return [(None, (), None)] * len(texts)

    def _encode(self, texts):
        if self.center is None:
            base = self.net.encode(
                [
                    "Сегодня я хочу рассказать тебе кое-что.",
                    "Что было раньше?",
                    "Мне интересно об этом узнать.",
                    "Давай обсудим наши планы.",
                    "Я вчера об этом думал.",
                    "Можешь мне это напомнить?",
                ]
            )
            base = np.asarray(base, dtype=np.float32)
            if (
                base.ndim != 2
                or not 1 <= base.shape[1] <= 1024
                or not np.isfinite(base).all()
            ):
                raise ValueError("invalid semantic model output")
            self.center = base.mean(0)
            rng = np.random.default_rng(2704)
            self.axes = rng.standard_normal(
                (len(self.center), TABLES * BITS), dtype=np.float32
            )
        vecs = np.asarray(self.net.encode(texts), dtype=np.float32)
        if vecs.shape != (len(texts), len(self.center)) or not np.isfinite(vecs).all():
            raise ValueError("invalid semantic model output")
        vecs = vecs - self.center
        vecs /= np.maximum(1e-8, np.linalg.norm(vecs, axis=1, keepdims=True))
        proj = (vecs @ self.axes).reshape(len(vecs), TABLES, BITS)
        signatures = (proj > 0) @ (1 << np.arange(BITS))
        signatures += SEMANTIC + (np.arange(TABLES) << BITS)
        # Store two signed four-bit coefficients per byte. Scale cancels in cosine.
        scale = np.maximum(1e-8, np.max(np.abs(vecs), axis=1, keepdims=True))
        q = (np.rint(7 * vecs / scale).clip(-7, 7) + 8).astype(np.uint8)
        if q.shape[1] % 2:
            q = np.pad(q, ((0, 0), (0, 1)), constant_values=8)
        packed = (q[:, ::2] << 4) | q[:, 1::2]
        return [
            (p.tobytes(), tuple(map(int, sig)), v)
            for p, sig, v in zip(packed, signatures, vecs)
        ]

    @staticmethod
    def scores(query, rows):
        out = np.zeros(len(rows), dtype=np.float32)
        if query is None:
            return out
        use = [
            i
            for i, row in enumerate(rows)
            if row["vec"] and len(row["vec"]) == (len(query) + 1) // 2
        ]
        if not use:
            return out
        encoded = np.frombuffer(
            b"".join(rows[i]["vec"] for i in use), dtype=np.uint8
        ).reshape(len(use), -1)
        values = np.empty((len(use), encoded.shape[1] * 2), dtype=np.float32)
        values[:, ::2], values[:, 1::2] = encoded >> 4, encoded & 15
        values = values[:, : len(query)] - 8
        values /= np.maximum(1e-8, np.linalg.norm(values, axis=1, keepdims=True))
        out[use] = values @ query
        return out


def _unavailable():
    return {
        "enabled": False,
        "total": 0,
        "pinned": 0,
        "successes": 0,
        "bytes": 0,
        "available": False,
        "full": False,
    }


class Episodes:
    def __init__(self, folder=None, semantic=None):
        self.folder = Path(folder) if folder else None
        self.lock = threading.RLock()
        self.db = self._group = None
        self._off = self._closed = self._full = False
        self._vectors = _Vectors(semantic)

    def _connect(self):
        if self._closed:
            raise sqlite3.ProgrammingError("Closed episode store")
        if self.db is None:
            if self.folder:
                self.folder.mkdir(parents=True, exist_ok=True, mode=0o700)
            path = self.folder / "episodes.sqlite3" if self.folder else ":memory:"
            db = sqlite3.connect(
                path, timeout=0.15, check_same_thread=False, cached_statements=32
            )
            db.row_factory = sqlite3.Row
            try:
                db.executescript("""
                    PRAGMA cache_size=-1536;
                    PRAGMA mmap_size=0;
                    PRAGMA temp_store=MEMORY;
                    PRAGMA secure_delete=ON;
                    PRAGMA auto_vacuum=FULL;
                """)
                max_pages = (
                    (192 if self.folder else 8)
                    * 1024
                    * 1024
                    // db.execute("PRAGMA page_size").fetchone()[0]
                )
                db.execute(f"PRAGMA max_page_count={max_pages}")
                version = db.execute("PRAGMA user_version").fetchone()[0]
                if version == 0:
                    db.executescript(
                        "BEGIN IMMEDIATE;\n"
                        + _SCHEMA
                        + "\nPRAGMA user_version=1;COMMIT;"
                    )
                elif version != 1:
                    raise sqlite3.DatabaseError("unsupported episodes schema")
                db.executescript(_FACTS)
            except sqlite3.Error:
                db.close()
                raise
            self.db = db
        # A request to turn memory off remains effective locally even if a
        # second instance is still finishing its write.
        if self._off:
            with self.db:
                self.db.execute(
                    "UPDATE settings SET enabled=0, generation=generation+1 WHERE id=1"
                )
            self._off = False

    def _generation(self):
        row = self.db.execute(
            "SELECT enabled,generation FROM settings WHERE id=1"
        ).fetchone()
        return row[1] if row and row[0] and not self._off else None

    @property
    @_fallback(False)
    def enabled(self):
        return self._generation() is not None

    def set_enabled(self, enabled):
        if type(enabled) is not bool:
            return False
        with self.lock:
            self._group = None
            self._off = not enabled
            return self._apply_enabled(enabled)

    @_fallback(False)
    def _apply_enabled(self, enabled):
        if enabled:
            with self.db:
                self.db.execute(
                    "UPDATE settings SET enabled=1,generation=generation+1 WHERE id=1"
                )
        return True

    @staticmethod
    def _links(keys, pinned, stamp, entry):
        return [(tag, pinned, stamp, entry) for tag in keys]

    def _append(
        self,
        text,
        stamp,
        payload,
        embedding,
        generation,
        goal=0,
        order=0,
        *,
        fact=False,
    ):
        # Every accepted correction is an occurrence, even A → B → A in
        # a single second. Keep it out of ordinary message deduplication.
        group = None if fact else self._group
        if goal:
            grp = -(stamp // DAY + 1)
        elif (
            group
            and group[0] == generation
            and 0 <= stamp - group[2] <= GROUP_GAP
            and date.fromtimestamp(stamp) == date.fromtimestamp(group[2])
            and group[3] < GROUP_SIZE
        ):
            grp = group[1]
        else:
            grp = None
        digest = hashlib.blake2b(text.casefold().encode(), digest_size=12).digest()
        if grp is not None:
            prev = self.db.execute(
                "SELECT id FROM turns WHERE grp=? AND digest=?", (grp, digest)
            ).fetchone()
            if prev:
                self.db.execute("UPDATE turns SET count=count+1 WHERE id=?", (prev[0],))
                self._group = None if goal else (generation, grp, stamp, group[3])
                return prev[0]
        vector, signatures, _ = embedding
        keys = _tags(text) + signatures
        packed = struct.pack(f"<{len(keys)}I", *keys)
        entry = self.db.execute(
            "INSERT INTO turns(stamp,grp,digest,count,pinned,goal,ord,body,vec,tags) VALUES(?,?,?,1,0,?,?,?,?,?)",
            (stamp, grp, digest, goal, order, payload, vector, packed),
        ).lastrowid
        if grp is None:
            self.db.execute("UPDATE turns SET grp=id WHERE id=?", (entry,))
        self._group = (
            None
            if goal
            else (generation, grp or entry, stamp, group[3] + 1 if grp else 1)
        )
        self.db.executemany(
            "INSERT INTO postings VALUES(?,?,?,?)", self._links(keys, 0, stamp, entry)
        )
        self.db.execute(
            "UPDATE settings SET total=total+1, successes=successes+? WHERE id=1",
            (int(bool(goal)),),
        )
        return entry

    @_fallback(list)
    def _batch(
        self,
        items,
        goal=0,
        order=0,
        *,
        slot=None,
        version=None,
        cancel=None,
        invalidate=(),
        original=None,
        lexical=False,
    ):
        if not 1 <= len(items) <= BATCH or (generation := self._generation()) is None:
            return []
        if slot is not None and (
            goal
            or len(items) != 1
            or type(slot) is not bytes
            or len(slot) != 20
            or type(version) is not int
            or version != generation
        ):
            return []
        if invalidate and (
            slot is None
            or len(invalidate) > 2
            or any(type(s) is not bytes or len(s) != 20 for s in invalidate)
        ):
            return []
        accepted = []
        for text, stamp in items:
            if not goal:
                text = _safe(text)
            if text and 0 <= stamp <= 4_294_967_295:
                raw = None if goal else zlib.compress(text.encode("utf8"), 3)
                accepted.append((text, stamp, raw))
        if not accepted:
            return []
        if original is not None and (
            slot is None or type(original) is not int or not 0 < original < 1 << 63
        ):
            return []
        # Personal fact snippets never reach generative context. Keep the
        # word postings for explicit, attributed lookup and the archive UI.
        embeddings = (
            [(None, (), None)]
            if slot is not None and lexical
            else self._vectors.encode([row[0] for row in accepted])
        )
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            if generation != self._generation() or (cancel is not None and cancel()):
                return []
            if original is not None:
                target = self.db.execute(
                    "SELECT COALESCE(amendments.original, facts.id) FROM facts "
                    "LEFT JOIN amendments USING(id) WHERE facts.slot=? AND facts.active=1",
                    (slot,),
                ).fetchone()
                if target is None or target[0] != original:
                    return []
            ids = [
                self._append(
                    *row, vector, generation, goal, order, fact=slot is not None
                )
                for row, vector in zip(accepted, embeddings, strict=True)
            ]
            if slot is not None:
                self.db.executemany(
                    "UPDATE facts SET active=0 WHERE active=1 AND slot=?",
                    [(val,) for val in (slot, *invalidate)],
                )
                self.db.execute("INSERT INTO facts VALUES (?,?,1)", (ids[0], slot))
                if original is not None:
                    self.db.execute(
                        "INSERT INTO amendments VALUES (?,?)", (ids[0], original)
                    )
                self.db.execute(
                    "UPDATE settings SET generation=generation+1 WHERE id=1"
                )
                self._group = None
        self._full = False
        return ids

    @_fallback(None)
    def version(self):
        return self._generation()

    def revise(
        self,
        text,
        slot,
        version,
        cancel=None,
        *,
        at=None,
        invalidate=(),
        original=None,
        lexical=False,
    ):
        """Store a user utterance and replace its active index in one transaction."""
        ids = (
            self._batch(
                [(text, int(time.time() if at is None else at))],
                slot=slot,
                invalidate=invalidate,
                original=original,
                lexical=lexical,
                version=version,
                cancel=cancel,
            )
            if slot is not None
            else []
        )
        return ids[0] if ids else None

    @_fallback(False)
    def stale(self, slot, version, cancel):
        """An uncertain correction can retire an answer, never invent a new value."""
        if type(slot) is not bytes or len(slot) != 20 or type(version) is not int:
            return False
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            if version != self._generation() or cancel():
                return False
            row = self.db.execute(
                "UPDATE facts SET active=0 WHERE active=1 AND slot=?", (slot,)
            )
            if row.rowcount:
                self.db.execute(
                    "UPDATE settings SET generation=generation+1 WHERE id=1"
                )
                self._group = None
                return True
            return False

    @_fallback(None)
    def latest(self, slot, version):
        if type(slot) is not bytes or len(slot) != 20 or type(version) is not int:
            return None
        with self.db:
            self.db.execute("BEGIN")
            if version != self._generation():
                return None
            row = self.db.execute(
                "SELECT turns.id FROM facts JOIN turns USING(id) "
                "WHERE facts.slot=? AND facts.active=1 AND turns.goal=0",
                (slot,),
            ).fetchone()
            if row:
                records = self._rows([row[0]])
                if records:
                    current = records[0]
                    original = self.db.execute(
                        "SELECT original FROM amendments WHERE id=?", (row[0],)
                    ).fetchone()
                    if original:
                        parent = self._rows([original[0]])
                        if not parent:
                            return None
                        current["original"] = parent[0]
                    return current
        return None

    @_fallback(None)
    def fact_candidates(self, query, version, *, corrections=False):
        """Read a fixed number of recent occurrences per query word.

        Never ask a general vector search or the text generator for a
        personal fact. Pending, deleted and old versions are not eligible.
        """
        if type(version) is not int or not _safe(query):
            return None
        with self.db:
            self.db.execute("BEGIN")
            if self._generation() != version:
                return None
            # 8 recent rows independent of clock changes, plus <=12*2*8
            # recent postings. id, not the wall clock, orders corrections.
            ids = {
                r[0]
                for r in self.db.execute(
                    "SELECT id FROM facts ORDER BY id DESC LIMIT 8"
                )
            }
            for code in _tags(query):
                for pin in (0, 1):
                    ids.update(
                        v[0]
                        for v in self.db.execute(
                            "SELECT id FROM postings WHERE tag=? AND pinned=? ORDER BY stamp DESC,id DESC LIMIT 8",
                            (code, pin),
                        )
                    )
            if not ids:
                return []
            marks = ",".join("?" * len(ids))
            if corrections:
                # A short amendment often has zero words in common with
                # the next question. Look up its original via the postings.
                # Never return an amended value without its complete source.
                ids.update(
                    row[0]
                    for row in self.db.execute(
                        f"SELECT amendments.id FROM amendments JOIN facts USING(id) "
                        f"WHERE amendments.original IN ({marks}) AND facts.active=1 "
                        "ORDER BY amendments.id DESC LIMIT 24",
                        tuple(ids),
                    )
                )
                marks = ",".join("?" * len(ids))
            require = "" if corrections else " AND amendments.id IS NULL"
            keys = {
                r[0]: (bytes(r[1]), r[2])
                for r in self.db.execute(
                    f"SELECT facts.id,facts.slot,amendments.original FROM facts LEFT JOIN amendments USING(id) "
                    f"WHERE facts.id IN ({marks}) AND active=1{require} ORDER BY facts.id DESC LIMIT 24",
                    tuple(ids),
                )
            }
            parents = [p for _, p in keys.values() if p is not None]
            originals = {o["id"]: o for o in self._rows(parents)}
            results = []
            for row in self._rows(list(keys)):
                key, source = keys[row["id"]]
                if source is not None:
                    if source not in originals:
                        continue
                    row["original"] = originals[source]
                row["slot"] = key
                results.append(row)
            return results

    def record(self, text, *, role="user", route="chat", at=None):
        if role != "user" or route != "chat":
            return None
        ids = self._batch([(text, int(time.time() if at is None else at))])
        return ids[0] if ids else None

    def success(self, goal, confirmed=False, order=0, *, at=None):
        if confirmed is not True or not isinstance(goal, int) or goal not in SUCCESS:
            return None
        if goal == Goal.SORT_MAIL:
            if (
                not isinstance(order, int)
                or isinstance(order, bool)
                or order not in SORTS
            ):
                return None
        else:
            order = 0
        text = SUCCESS[goal] + SORTS.get(order, "")
        ids = self._batch(
            [(text, int(time.time() if at is None else at))], int(goal), int(order)
        )
        return ids[0] if ids else None

    def _semantic_candidates(self, signatures, pinned, lower, upper):
        """Probe a fixed number of indexed buckets, not all past embeddings."""
        votes = Counter()
        ids = set()
        for flag in (0, 1) if pinned is None else (int(pinned),):
            params = (flag, lower, upper)
            recent = [
                r[0]
                for r in self.db.execute(
                    "SELECT id FROM turns WHERE pinned=? AND stamp>=? AND stamp<? "
                    "ORDER BY stamp DESC,id DESC LIMIT 32",
                    params,
                )
            ]
            ids.update(recent)
            # For short conversations the recent set gives exact reranking.
            if len(recent) < 32:
                continue
            for signature in signatures:
                for mask, distance in PROBES:
                    # Probe both ends of a bucket to retain old neighbours.
                    for direction in ("ASC", "DESC"):
                        for row in self.db.execute(
                            "SELECT id FROM postings WHERE tag=? AND pinned=? AND stamp>=? AND stamp<? "
                            f"ORDER BY stamp {direction},id {direction} LIMIT ?",
                            (signature ^ mask, *params, (8, 4, 2)[distance]),
                        ):
                            votes[row[0]] += 3 - distance
        ids.update(key for key, _ in votes.most_common(192))
        return ids

    def _rank(self, keys, embedding, pinned, lower, upper, limit, identifiers, auto):
        _, signatures, query = embedding
        ids, weights = set(), {}
        required = {_word_code(w) for w in identifiers}
        for tag in keys:
            # A bounded document-frequency estimate avoids scanning hot terms.
            n = self.db.execute(
                "SELECT count(*) FROM (SELECT 1 FROM postings WHERE tag=? LIMIT 512)",
                (tag,),
            ).fetchone()[0]
            if not n:
                if tag in required:
                    return []
                continue
            weights[tag] = 1 + math.log(512 / n)
            for flag in (0, 1) if pinned is None else (int(pinned),):
                cap = 8 if flag else 32
                ids.update(
                    x[0]
                    for x in self.db.execute(
                        "SELECT id FROM postings WHERE tag=? AND pinned=? AND stamp>=? AND stamp<? "
                        "ORDER BY stamp DESC,id DESC LIMIT ?",
                        (tag, flag, lower, upper, cap),
                    )
                )
        if signatures and max(weights.values(), default=0.0) < 3:
            ids.update(self._semantic_candidates(signatures, pinned, lower, upper))
        if not ids:
            return []
        placeholders = ",".join("?" * len(ids))
        rows = self.db.execute(
            f"SELECT {_FIELDS} FROM turns WHERE id IN ({placeholders})", tuple(ids)
        ).fetchall()
        if required:
            matched = {
                r["grp"] for r in rows if required.intersection(_unpack(r["tags"]))
            }
            rows = [r for r in rows if r["grp"] in matched]
        total_weight = sum(weights.values()) or 1
        now = time.time()
        anchors = defaultdict(float)
        scores = {}

        def score(batch, expand):
            similarity = self._vectors.scores(query, batch)
            for row, sim in zip(batch, similarity):
                found = [weights[tag] for tag in _unpack(row["tags"]) if tag in weights]
                lexical = sum(found) / total_weight
                group = row["grp"]
                # Expand a few strong, rare anchors only. A common greeting or
                # weak vector neighbour must not import an unrelated exchange.
                if (
                    expand
                    and group > 0
                    and lexical >= 0.4
                    and max(found, default=0) >= 3
                ):
                    anchors[group] = max(anchors[group], lexical * 0.55)
                bridge = 0.0 if expand else anchors[group]
                # Mere adjacency is not evidence of shared subject matter.
                threshold = 0.43 if auto else 0.38
                if not lexical and sim < threshold - (0.06 if bridge else 0):
                    continue
                value = lexical + 0.46 * max(0.0, float(sim)) + 0.15 * row["pinned"]
                value += 0.05 / (1 + max(0, now - row["stamp"]) / (30 * DAY))
                value += min(0.055, 0.015 * math.log(row["count"]))
                if bridge and max(found, default=0) < 3:
                    value += bridge * (1 - 0.4 * lexical)
                scores[row["id"]] = (value, row["stamp"], row["id"])

        score(rows, True)
        if anchors:
            groups = sorted(anchors, key=anchors.get, reverse=True)[:6]
            marks = ",".join("?" * len(groups))
            condition = (
                "" if pinned is None else ("AND pinned=1" if pinned else "AND pinned=0")
            )
            adjacent = self.db.execute(
                f"SELECT {_FIELDS} FROM turns WHERE grp IN ({marks}) AND stamp>=? AND stamp<? {condition} LIMIT ?",
                (*groups, lower, upper, 6 * GROUP_SIZE),
            ).fetchall()
            score(adjacent, False)
        return [x[-1] for x in sorted(scores.values(), reverse=True)[:limit]]

    def _rows(self, ids):
        if not ids:
            return []
        marks = ",".join("?" * len(ids))
        rows = {
            row["id"]: row
            for row in self.db.execute(
                f"SELECT id,stamp,count,pinned,goal,ord,body FROM turns WHERE id IN ({marks})",
                ids,
            )
        }
        result = []
        for key in ids:
            item = rows[key]
            if item["goal"]:
                if item["goal"] not in SUCCESS or (
                    item["goal"] == Goal.SORT_MAIL and item["ord"] not in SORTS
                ):
                    continue
                body = SUCCESS[item["goal"]] + SORTS.get(item["ord"], "")
            else:
                stream = zlib.decompressobj()
                try:
                    body = stream.decompress(item["body"], 4 * MAX_CHARS).decode(
                        "utf-8"
                    )
                except (UnicodeError, zlib.error):
                    continue
                if not stream.eof or not _safe(body):
                    continue
            result.append(
                {
                    "id": key,
                    "body": body,
                    "created": item["stamp"],
                    "count": item["count"],
                    "kind": "success" if item["goal"] else "chat",
                    "pinned": bool(item["pinned"]),
                }
            )
        return result

    def _readable(self, ids, auto):
        if auto and ids:
            marks = ",".join("?" * len(ids))
            hidden = {
                r[0]
                for r in self.db.execute(
                    f"SELECT id FROM facts WHERE id IN ({marks})", tuple(ids)
                )
            }
            ids = [i for i in ids if i not in hidden]
        return self._rows(ids)

    @_fallback(list)
    def _read(self, query, limit, pinned, since, until, auto):
        generation = self._generation()
        if auto and generation is None:
            return []
        if (
            not isinstance(query, str)
            or len(query) > MAX_CHARS
            or (query and sensitive(query))
        ):
            return []
        if (
            type(limit) is not int
            or limit <= 0
            or (pinned is not None and type(pinned) is not bool)
        ):
            return []
        limit = min(100, limit)
        lower, upper = _bounds(query, since, until)
        keys = _tags(query)
        embedding = self._vectors.encode([query])[0] if keys else None
        with self.db:
            self.db.execute("BEGIN")
            if auto and self._generation() != generation:
                return []
            if keys:
                identifiers = _identifiers(query)
                ids = self._rank(
                    keys, embedding, pinned, lower, upper, limit, identifiers, auto
                )
                rows = self._readable(ids, auto)
                if identifiers:
                    # Don't substitute another project with the same vocabulary.
                    rows = [
                        r
                        for r in rows
                        if not (found := _identifiers(r["body"])) or found & identifiers
                    ]
                return rows
            elif (auto or query.strip()) and not lower and upper == 1 << 40:
                return []
            else:
                condition = (
                    ""
                    if pinned is None
                    else ("AND pinned=1" if pinned else "AND pinned=0")
                )
                ids = [
                    x[0]
                    for x in self.db.execute(
                        f"SELECT id FROM turns WHERE stamp>=? AND stamp<? {condition} ORDER BY stamp DESC,id DESC LIMIT ?",
                        (lower, upper, limit),
                    )
                ]
            return self._readable(ids, auto)

    def records(self, query="", limit=50, pinned=None, *, since=None, until=None):
        """Explicit management view. Time bounds use Unix seconds, [since, until)."""
        return self._read(query, limit, pinned, since, until, False)

    def context(self, query, budget=360):
        budget = min(1500, max(0, int(budget)))
        if not budget or not isinstance(query, str) or not _safe(query):
            return ""
        rows = self._read(query, 6, None, None, None, True)
        lines, seen, terms = [], {clean(query)}, roots(query)
        for row in rows:
            normalized = clean(row["body"])
            if normalized in seen:
                continue
            seen.add(normalized)
            source = "Пользователь" if row["kind"] == "chat" else "Подтверждено"
            day = date.fromtimestamp(row["created"]).isoformat()
            prefix = f"{day} · {source} · "
            if budget <= len(prefix) + 8:
                break
            line = prefix + _excerpt(row["body"], terms, budget - len(prefix))
            lines.append(line)
            budget -= len(line) + 1
        return "\n".join(lines)

    @_fallback(False)
    def _edit(self, key, pin):
        if type(key) is not int or not 0 < key < 1 << 63:
            return False
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            row = self.db.execute(
                "SELECT pinned,tags,stamp,goal FROM turns WHERE id=?", (key,)
            ).fetchone()
            if not row:
                return False
            old = row["pinned"]
            if pin is not None and pin == old:
                return True
            tags = _unpack(row["tags"])
            self.db.executemany(
                "DELETE FROM postings WHERE tag=? AND pinned=? AND stamp=? AND id=?",
                self._links(tags, old, row["stamp"], key),
            )
            if pin is None:
                self.db.execute("DELETE FROM turns WHERE id=?", (key,))
                self.db.execute(
                    "UPDATE settings SET generation=generation+1,total=total-1,pinned=pinned-?,"
                    "successes=successes-? WHERE id=1",
                    (old, int(bool(row["goal"]))),
                )
                self._group = None
                self._full = False
            else:
                self.db.executemany(
                    "INSERT INTO postings VALUES(?,?,?,?)",
                    self._links(tags, int(pin), row["stamp"], key),
                )
                self.db.execute("UPDATE turns SET pinned=? WHERE id=?", (int(pin), key))
                self.db.execute(
                    "UPDATE settings SET pinned=pinned+? WHERE id=1", (int(pin) - old,)
                )
        return True

    def pin(self, key, value=True):
        return type(value) is bool and self._edit(key, value)

    def forget(self, key):
        return self._edit(key, None)

    @_fallback(0)
    def clear(self):
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            count = self.db.execute("SELECT total FROM settings WHERE id=1").fetchone()[
                0
            ]
            self.db.execute("DELETE FROM postings")
            self.db.execute("DELETE FROM turns")
            self.db.execute(
                "UPDATE settings SET generation=generation+1,total=0,pinned=0,successes=0 WHERE id=1"
            )
            self._group = None
            self._full = False
        return count

    @_fallback(_unavailable)
    def stats(self):
        row = self.db.execute(
            "SELECT enabled,total,pinned,successes FROM settings WHERE id=1"
        ).fetchone()
        pages = self.db.execute("PRAGMA page_count").fetchone()[0]
        size = self.db.execute("PRAGMA page_size").fetchone()[0]
        return dict(row) | {
            "enabled": bool(row["enabled"]),
            "bytes": pages * size,
            "available": True,
            "full": self._full,
        }

    def close(self):
        with self.lock:
            if self._off and not self._closed:
                self._apply_enabled(False)
            self._closed = True
            if self.db is not None:
                self.db.close()
                self.db = None
            self._group = None
