"""Bounded RAM notes, token skills and reversible contrastive feedback.

The DB belongs to one Windows user. Camera pixels, audio, window titles and
inferred instructions are never persisted. The caller must request commits
explicitly. Deleting feedback removes its exact contribution.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
import time
from pathlib import Path

import numpy as np

from .language import clean
from .plan_tokens import Goal

SENSITIVE = re.compile(
    r"парол|секретн.{0,6}(?:ключ|слов)|номер карты|код(?:\s+из)?\s+(?:входа|доступа|подтверждения|смс)|одноразов.{0,5}код|токен доступа|api[ _-]?(?:ключ|key)|начальная фраза|private key|auth(?:orization)?[ :=]|bearer\s|password|passcode|\botp\b|\b(?:sk-|gh[pousr]_|rpa_|AKIA|AIza|xox[bp]-)[\w-]+|(?:\d[ -]?){13,19}|[A-Za-z0-9_=-]{32,}",
    re.IGNORECASE,
)
STOP = {
    "для",
    "как",
    "что",
    "где",
    "про",
    "мой",
    "моя",
    "мое",
    "мои",
    "это",
    "меня",
    "у",
    "ты",
    "на",
    "при",
    "по",
    "в",
    "из",
    "мы",
    "а",
    "и",
    "или",
    "о",
    "с",
    "я",
    "к",
    "наш",
    "мне",
    "напомни",
    "вспомни",
    "найди",
    "пожалуйста",
    "есть",
    "ли",
}


def sensitive(s):
    return bool(SENSITIVE.search(s) or re.fullmatch(r"\s*\d{4,9}\s*", s))


def terms(s):
    return list(
        dict.fromkeys(w[:44] for w in clean(s).split() if w not in STOP and len(w) > 1)
    )[:12]


def phrase_key(text):
    return hashlib.blake2b(clean(text).encode("utf8"), digest_size=16).digest()


def safe(s, n=600):
    if not isinstance(s, str) or not s.strip() or len(s) > n or "\0" in s:
        raise ValueError("Некорректная длина записи.")
    if sensitive(s):
        raise ValueError("Пароли, коды и ключи я не сохраняю.")
    return s.strip()


def vector(x):
    v = np.asarray(x, dtype="<f4").reshape(-1)
    if not 1 <= v.size <= 1024 or not np.isfinite(v).all():
        raise ValueError("invalid update vector")
    return v


def margin_update(preferred, rejected, base_gap, previous=None, margin=1.0, cap=1.5):
    """Passive-aggressive update in the pairwise difference feature space."""
    d = vector(preferred) - vector(rejected)
    current = 0.0 if previous is None else float(vector(previous) @ d)
    den = float(d @ d)
    if not np.isfinite([base_gap, margin, cap]).all() or margin <= 0 or cap <= 0:
        raise ValueError("update configuration")
    if den < 1.0e-10:
        return np.zeros_like(d)
    alpha = np.clip((margin - float(base_gap) - current) / den, 0.0, cap)
    return np.asarray(alpha * d, dtype="<f4")


class Memory:
    def __init__(self, folder=None):
        self.lock = threading.RLock()
        if folder:
            folder = Path(folder)
            folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.db = sqlite3.connect(
            str(folder / "memory.sqlite3") if folder else ":memory:",
            timeout=3,
            check_same_thread=False,
        )
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
        PRAGMA foreign_keys=ON;
        PRAGMA secure_delete=ON;
        PRAGMA temp_store=MEMORY;
        PRAGMA cache_size=-3072;
        PRAGMA mmap_size=0;
        PRAGMA journal_mode=DELETE;
        CREATE TABLE IF NOT EXISTS notes(id INTEGER PRIMARY KEY,body TEXT UNIQUE NOT NULL,created INTEGER NOT NULL);
        CREATE VIRTUAL TABLE IF NOT EXISTS search USING fts5(body,content='notes',content_rowid='id',tokenize='unicode61');
        CREATE TRIGGER IF NOT EXISTS added AFTER INSERT ON notes BEGIN INSERT INTO search(rowid,body) VALUES (new.id,new.body); END;
        CREATE TRIGGER IF NOT EXISTS removed AFTER DELETE ON notes BEGIN INSERT INTO search(search,rowid,body) VALUES ('delete',old.id,old.body); END;
        CREATE TABLE IF NOT EXISTS skills(id INTEGER PRIMARY KEY,name TEXT NOT NULL,key BLOB UNIQUE NOT NULL,parts TEXT NOT NULL,created INTEGER NOT NULL);
        CREATE TABLE IF NOT EXISTS updates(id INTEGER PRIMARY KEY AUTOINCREMENT,scope BLOB NOT NULL,feature BLOB NOT NULL,created INTEGER NOT NULL);
        CREATE INDEX IF NOT EXISTS byscope ON updates(scope,id);
        """)
        if sqlite3.sqlite_version_info >= (3, 42, 0):
            with self.db:
                self.db.execute(
                    "INSERT INTO search(search,rank) VALUES('secure-delete',1)"
                )

    def remember(self, text):
        return self.append_many([text])[0]

    def append_many(self, items):
        ids = []
        with self.lock, self.db:
            for s in items:
                s = safe(s)
                self.db.execute(
                    "INSERT OR IGNORE INTO notes(body,created)VALUES(?,?)",
                    (s, time.time_ns()),
                )
                ids.append(
                    self.db.execute(
                        "SELECT id FROM notes WHERE body=?", (s,)
                    ).fetchone()[0]
                )
        return ids

    def notes(self, query="", limit=24):
        count = min(100, max(1, int(limit)))
        args = terms(query)
        result = []
        with self.lock:
            if query and not args:
                return []
            if not query:
                result = self.db.execute(
                    "SELECT id,body FROM notes ORDER BY id DESC LIMIT ?", (count,)
                ).fetchall()
            else:
                for op in [" AND ", " OR "]:
                    clauses = []
                    for w in args:
                        if w.isalpha() and len(w) >= 5:
                            clauses.append('"' + w[: max(4, len(w) - 2)] + '"*')
                        else:
                            clauses.append('"' + w + '"')
                    result = self.db.execute(
                        "SELECT n.id,n.body FROM search JOIN notes n ON n.id=search.rowid WHERE search MATCH ? ORDER BY rank, n.id DESC LIMIT ?",
                        (op.join(clauses), count),
                    ).fetchall()
                    if result:
                        break
        return [dict(r) for r in result]

    def forget(self, id):
        with self.lock, self.db:
            return (
                self.db.execute("DELETE FROM notes WHERE id=?", (int(id),)).rowcount
                == 1
            )

    def note(self, id):
        with self.lock:
            row = self.db.execute(
                "SELECT id,body FROM notes WHERE id=?", (int(id),)
            ).fetchone()
        return dict(row) if row else None

    def context(self, query, budget=360):
        out = []
        size = 0
        for r in self.notes(query, 4):
            s = r["body"][: max(0, budget - size)]
            if s:
                out.append(s)
                size += len(s) + 1
            if size >= budget:
                break
        return "\n".join(out)

    def put_skill(self, title, parts):
        title = safe(title, 90)
        if not 1 <= len(parts) <= 8 or len(clean(title)) < 3:
            raise ValueError("Для навыка нужны название и от одного до восьми шагов.")
        from .lesson_program import compile_steps

        compile_steps(parts)
        data = []
        for goal, slots in parts:
            if goal not in TEACHABLE:
                raise ValueError("Этот шаг нельзя включить в навык.")
            for value in [slots.target, slots.content, slots.shortcut]:
                if value:
                    safe(value, 300)
            data.append(
                [
                    int(goal),
                    slots.target,
                    slots.content,
                    slots.shortcut,
                    int(slots.order),
                ]
            )
        with self.lock, self.db:
            if self.db.execute("SELECT count(*) FROM skills").fetchone()[0] >= 512:
                raise ValueError("Достигнут предел в 512 навыков.")
            try:
                return self.db.execute(
                    "INSERT INTO skills(name,key,parts,created)VALUES(?,?,?,?)",
                    (
                        title,
                        phrase_key(title),
                        json.dumps(data, ensure_ascii=False),
                        time.time_ns(),
                    ),
                ).lastrowid
            except sqlite3.IntegrityError as e:
                raise ValueError("Уже есть навык с таким названием.") from e

    def recall_skill(self, title, argument=""):
        from .lesson_program import restore

        with self.lock:
            row = self.db.execute(
                "SELECT parts FROM skills WHERE key=?", (phrase_key(title),)
            ).fetchone()
        if not row:
            return None
        values = (
            argument
            if isinstance(argument, (tuple, list))
            else [argument]
            if argument
            else []
        )
        return restore(row[0]).bind(values)

    def skill_by_id(self, ident, version, values):
        from .lesson_program import restore, signature

        if type(ident) is not int or not 0 < ident < 2**63:
            raise ValueError("Выбери сохранённый навык.")
        with self.lock:
            row = self.db.execute(
                "SELECT name,parts FROM skills WHERE id=?", (ident,)
            ).fetchone()
        if not row or version != signature(row["name"], row["parts"]):
            raise ValueError("Навык изменился. Открой его заново.")
        return restore(row["parts"]).bind(values)

    def skills(self):
        from .lesson_program import restore, signature

        with self.lock:
            rows = self.db.execute(
                "SELECT id,name,parts FROM skills ORDER BY id DESC LIMIT 512"
            ).fetchall()
        result = []
        for row in rows:
            try:
                p = restore(row["parts"])
                entry = {
                    "fields": list(p.labels),
                    "count": len(p.steps),
                    "version": signature(row["name"], row["parts"]),
                }
            except ValueError:
                entry = {"invalid": True}
            result.append({"id": row["id"], "name": row["name"], **entry})
        return result

    def drop_skill(self, id):
        with self.lock, self.db:
            return (
                self.db.execute("DELETE FROM skills WHERE id=?", (int(id),)).rowcount
                == 1
            )

    def update(self, app, goal, preferred, rejected, base_gap):
        # Scope by application and purpose. Never learn text or raw coordinates.
        key = phrase_key(app + " " + str(int(goal)))
        with self.lock, self.db:
            prev = self.bias(app, goal, len(preferred))
            delta = margin_update(preferred, rejected, base_gap, prev)
            if not np.any(delta):
                return None
            i = self.db.execute(
                "INSERT INTO updates(scope,feature,created)VALUES(?,?,?)",
                (key, delta.tobytes(), time.time_ns()),
            ).lastrowid
            self.db.execute(
                "DELETE FROM updates WHERE id IN (SELECT id FROM updates WHERE scope=? ORDER BY id DESC LIMIT -1 OFFSET 64)",
                (key,),
            )
            self.db.execute(
                "DELETE FROM updates WHERE id IN (SELECT id FROM updates ORDER BY id DESC LIMIT -1 OFFSET 2048)"
            )
            return i

    def bias(self, app, goal, dim):
        k = phrase_key(app + " " + str(int(goal)))
        out = np.zeros(dim, np.float32)
        with self.lock:
            for (b,) in self.db.execute(
                "SELECT feature FROM updates WHERE scope=? ORDER BY id DESC LIMIT 64",
                (k,),
            ):
                if len(b) == 4 * dim:
                    out += np.frombuffer(b, dtype="<f4")
        return out

    def undo(self):
        with self.lock, self.db:
            return (
                self.db.execute(
                    "DELETE FROM updates WHERE id=(SELECT max(id) FROM updates)"
                ).rowcount
                == 1
            )

    def undo_learning(self):
        """Revert one user lesson or one rank correction, including after restart."""
        with self.lock, self.db:
            row = self.db.execute("""
                SELECT 'skill' AS kind,id,created FROM skills UNION ALL
                SELECT 'update',id,created FROM updates
                ORDER BY created DESC, id DESC LIMIT 1
            """).fetchone()
            if row is None:
                return None
            self.db.execute(
                "DELETE FROM skills WHERE id=?"
                if row["kind"] == "skill"
                else "DELETE FROM updates WHERE id=?",
                (row["id"],),
            )
            return row["kind"]

    def stats(self):
        with self.lock:
            return {
                k: self.db.execute("SELECT count(*) FROM " + k).fetchone()[0]
                for k in ["notes", "updates", "skills"]
            }

    def shrink(self):
        with self.lock:
            self.db.execute("PRAGMA shrink_memory")

    def close(self):
        with self.lock:
            self.db.close()


TEACHABLE = {
    Goal.CLICK,
    Goal.DOUBLE,
    Goal.TYPE,
    Goal.SCROLL_DOWN,
    Goal.SCROLL_UP,
    Goal.KEY,
    Goal.OPEN_BROWSER,
    Goal.OPEN_MAIL,
    Goal.SORT_MAIL,
    Goal.SEARCH,
    Goal.ASK,
    Goal.FIND,
    Goal.NEW_TAB,
    Goal.WRITE_NOTE,
    Goal.FILES,
    Goal.CALCULATOR,
    Goal.COPY_ALL,
    Goal.REOPEN,
    Goal.MAIL_QUERY,
    Goal.DRAFT,
    Goal.BROWSE_BACK,
    Goal.SELECT,
    Goal.NOTEBOOK,
}
