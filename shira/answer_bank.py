"""Grounded, text-only replies with a bounded personal correction store.

Only the UI's explicit save operation can create an entry. The original
question and correction do not enter the language-model history or archive.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .answer_select import Families, Select
from .episodes import _safe
from .reply_match import WIDTH, Verifier, feature, normalize, view

CAP = 192
SLOTS = {"gates", "target", "strategy", "touch", "elapsed"}
STOP = re.compile(
    r"\b(?:стоп|стой|хватит|отмени|остановись|замолчи|никогда|прекрати|забудь|повтори|"
    r"покажи|прочитай|отправь|нажми|запомни|открой|введи|сотри|создай|сохрани|"
    r"обнови|запусти|скачай|удали|вставь|замени|впиши|напечатай|выполни)\b"
)


@dataclass(frozen=True)
class Match:
    text: str
    source: str
    key: str
    verified: float = 0.0
    lesson_id: int = 0
    question: str = ""


def table_digest(path):
    # Git can convert checkout line endings on Windows. Keep all other bytes
    # significant, including spaces, punctuation, accents, and example order.
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def cards(path):
    found = set()
    for row in Path(path).read_text("utf8").splitlines():
        if not row or row.startswith("#"):
            continue
        key, answer, samples = row.split("\t")
        names = tuple(normalize(s) for s in samples.split("|"))
        if (
            not re.fullmatch(r"[a-z]+\.[a-z]+", key)
            or key in found
            or len(answer) > 400
            or not answer
            or not all(names)
            or len(names) < 3
        ):
            raise ValueError("invalid bundled answer")
        fields = re.findall(r"\{([^{}]+)\}", answer)
        if (
            any(k not in SLOTS for k in fields)
            or (fields and not key.startswith("race."))
            or any(c in re.sub(r"\{[a-z]+\}", "", answer) for c in "{}")
        ):
            raise ValueError("invalid slalom words")
        found.add(key)
        yield key, answer, names


def sentence(body, race):
    if race is None:
        return body
    from .race_comment import counters

    counters(race)
    passed, _jumps, contacts, colour, switch, ticks = race
    fields = {
        "target": (
            "Сейчас цель — янтарные ворота."
            if colour
            else "Сейчас цель — бирюзовые ворота."
        )
        if passed < 6
        else "Забег окончен.",
        "strategy": (
            "После каждых ворот я меняю цвет."
            if switch
            else "Сейчас я придерживаюсь одного цвета."
        ),
        "gates": f"Пройдено ворот {passed} из шести.",
        "touch": f"Касаний планки пока {contacts}."
        if contacts
        else "Пока без касаний.",
        "elapsed": f"С начала забега прошло {ticks // 20} с.",
    }
    for k, v in fields.items():
        body = body.replace("{" + k + "}", v)
    return body


def policy(path, keys):
    allowed = {}
    for row in path.read_text("utf8").splitlines():
        if not row or row.startswith("#"):
            continue
        key, terms = row.split("\t")
        if not re.fullmatch(r"[а-яёa-z| ]{2,300}", terms) or key in allowed:
            raise ValueError("invalid evidence")
        groups = tuple(tuple(g.split("|")) for g in terms.split())
        if not groups or any("" in g for g in groups):
            raise ValueError("invalid evidence group")
        allowed[key] = groups
    if set(allowed) != set(keys):
        raise ValueError("unpaired evidence")
    return allowed


def allowed(text, *, personal=True):
    if not isinstance(text, str) or len(text) > 160 or (personal and not _safe(text)):
        return ""
    s = normalize(text)
    if not 2 <= len(s.split()) <= 22 or len(s) < 6 or STOP.search(s):
        return ""
    if any(c in text for c in '«»"{}[]=<>|/_\\\n') or "?" in text.rstrip("? "):
        return ""
    return s


def domain(q, a, b, *, personal=False):
    """Content checks before any approximate match. Never check literal hits here."""
    if a[6] != b[6] or a[7] != b[7] or (a[8] and b[8] and a[8] != b[8]):
        return False
    overlap = a[3] & b[3]
    if not overlap:
        return False
    if personal and (a[8] != b[8] or len(overlap) < min(2, len(a[3]), len(b[3]))):
        return False
    return bool(q)


def equivalent(a, b, similarity, logit):
    # Personal corrections are much more sensitive to a changed detail than
    # the public FAQ. Don't conflate other people, times, objects or units.
    if not 0.87 <= similarity <= 1.0001 or not np.isfinite(logit):
        return False
    query, taught = (s[0].split() for s in (a, b))
    if Counter(query) == Counter(taught):
        # Keep the order of all names/objects. A floating question word or a
        # shifted single predicate is safe for the high-confidence case.
        wh = {
            "где",
            "почему",
            "как",
            "когда",
            "зачем",
            "кто",
            "сколько",
            "откуда",
            "куда",
        }

        def content(words):
            return [
                w
                for w in words
                if w not in wh and not w.endswith(("аемся", "имся", "ёмся", "емся"))
            ]

        return bool(
            content(query) == content(taught) and similarity >= 0.965 and logit >= -0.4
        )
    soft = {"же", "ли", "именно", "вообще", "это"}

    def nouns(words):
        return [w for w in words if w not in soft]

    return nouns(query) == nouns(taught) and similarity >= 0.93 and logit >= 1.0


class Personal:
    def __init__(self, memory, encoder):
        self.memory = memory
        self.encoder = encoder
        with memory.lock, memory.db:
            memory.db.execute("""
                CREATE TABLE IF NOT EXISTS replies(
                id INTEGER PRIMARY KEY AUTOINCREMENT, question TEXT UNIQUE NOT NULL,
                reply TEXT NOT NULL, vector BLOB NOT NULL)""")

    def list(self):
        with self.memory.lock:
            rows = self.memory.db.execute(
                "SELECT id,question,reply FROM replies ORDER BY id DESC LIMIT ?", (CAP,)
            ).fetchall()
        return [dict(r) for r in rows]

    def drop(self, key):
        if type(key) != int or not 0 < key < 2**63:
            return False
        with self.memory.lock, self.memory.db:
            return (
                self.memory.db.execute(
                    "DELETE FROM replies WHERE id=?", (key,)
                ).rowcount
                == 1
            )

    def teach(self, question, reply, *, cancel=lambda: False, replace=0):
        q = allowed(question)
        r = _safe(reply)
        if (
            not q
            or not r
            or len(r) > 320
            or type(replace) != int
            or not 0 <= replace < 2**63
        ):
            raise ValueError(
                "Нужны короткий вопрос и ответ без команд, паролей и личных реквизитов."
            )
        vector = b""
        if self.encoder:
            v = np.asarray(self.encoder.encode([q])[0], dtype="<f4")
            if v.shape != (WIDTH,) or not np.isfinite(v).all():
                raise ValueError("Не удалось выучить вопрос.")
            vector = v.tobytes()
        with self.memory.lock, self.memory.db:
            if cancel():
                return None
            db = self.memory.db
            old = db.execute(
                "SELECT id,reply FROM replies WHERE question=?", (q,)
            ).fetchone()
            if old and old["reply"] == r and replace in (0, old["id"]):
                return old["id"]
            if old and old["id"] != replace:
                raise ValueError(
                    "Для этого вопроса уже есть ответ. Открой его в памяти и выбери «Изменить»."
                )
            if replace:
                if not old or old["id"] != replace:
                    raise ValueError("Ответ уже изменён. Открой его в памяти заново.")
                db.execute("DELETE FROM replies WHERE id=?", (replace,))
            if db.execute("SELECT count(*) FROM replies").fetchone()[0] >= CAP:
                raise ValueError("В памяти уже 192 ответа. Удали один из старых.")
            return db.execute(
                "INSERT INTO replies(question,reply,vector) VALUES(?,?,?)",
                (q, r, vector),
            ).lastrowid

    def relevant(self, q):
        with self.memory.lock:
            rows = self.memory.db.execute(
                "SELECT id,question,reply,vector FROM replies ORDER BY id DESC LIMIT ?",
                (CAP,),
            ).fetchall()
        for row in rows:
            if (
                len(row["question"]) <= 160
                and allowed(row["question"]) == row["question"]
                and len(row["reply"]) <= 320
                and _safe(row["reply"])
                and len(row["vector"]) in (0, 4 * WIDTH)
            ):
                yield row


class AnswerBank:
    """The read path never adds to the SQLite store or renews a memory entry."""

    def __init__(self, models, encoder, memory, table=Path("data/answers.tsv")):
        self.encoder = encoder
        self.personal = Personal(memory, encoder)
        self.keys = []
        self.body = {}
        self.prompts = []
        self.verifier = None
        self.embeddings = None
        self.families = None
        self.selector = None
        self.guide = None
        self.dialogue_help = None
        path = Path(models) / "answer_match.npz"
        if not path.is_file() or not table.is_file():
            return
        verifier = Verifier(path)
        for key, text, examples in cards(table):
            self.body[key] = text
            self.keys.extend([key] * len(examples))
            self.prompts.extend(examples)
        with np.load(path, allow_pickle=False) as d:
            matrix = d["prompts"]
            if (
                matrix.shape != (len(self.keys), WIDTH)
                or matrix.dtype != np.float32
                or not np.isfinite(matrix).all()
                or d["digest"].item() != table_digest(table)
            ):
                raise ValueError("answer index does not match questions")
        self.verifier, self.embeddings = verifier, matrix
        self.families = Families(self.keys, self.prompts)
        self.required = policy(table.with_name("answer_evidence.tsv"), self.keys)
        head = Path(models) / "answer_select.npz"
        if head.is_file():
            self.selector = Select(head)
        guide = table.with_name("windows_help.tsv")
        if guide.is_file() and (Path(models) / "windows_help.npz").is_file():
            from .windows_help import Help

            self.guide = Help(models, guide)
            from .help_context import FILE, Context

            head = Path(models) / FILE
            stories = table.with_name("windows_help_stories.tsv")
            if head.is_file() and stories.is_file():
                self.dialogue_help = Context(head, self.guide, stories, guide)

    def contextual_guide(self, raw):
        if self.dialogue_help is None or self.encoder is None:
            return None
        result = self.dialogue_help.choose(raw, self.encoder)
        if result is None:
            return None
        card, score = result
        return Match(card.reply, "guide", "help." + card.key, round(score, 3))

    def guide_question(self, text):
        if self.guide is None:
            return False
        q = allowed(text, personal=False)
        return bool(q and self.guide.possible(q, text))

    def voice_guide(self, text, vote):
        if (self.guide is None or not isinstance(vote,str) or not 2<=len(vote)<=24
            or not allowed(text,personal=False)):
            return None
        from .help_acoustic import supports

        for c in self.guide.cards:
            if c.key==vote and supports(c,text):
                return Match(c.reply,"guide","help."+c.key)
        return None

    def taught_exact(self, text):
        q = allowed(text)
        if not q:
            return None
        m = self.personal.memory
        with m.lock:
            row = m.db.execute(
                "SELECT id,reply FROM replies WHERE question=?", (q,)
            ).fetchone()
        if (
            row
            and isinstance(row["reply"], str)
            and len(row["reply"]) <= 320
            and _safe(row["reply"])
        ):
            return Match(
                row["reply"], "taught", "lesson", lesson_id=row["id"], question=q
            )
        return None

    def supports(self, v, key, active):
        if key.startswith("race.") and not active:
            return False
        if not all(
            any(w.startswith(group) for w in v[1]) for group in self.required[key]
        ):
            return False
        # Do not turn a request to fix something into an answer explaining how
        # to turn it on. Do not substitute an unrelated place or environment.
        if key.startswith("pc.") and v[1] & {
            "не",
            "нельзя",
            "ошибка",
            "перестал",
            "перестала",
            "сломался",
            "отказано",
            "вчера",
        }:
            return False
        if key == "race.choose" and any(
            w.startswith(("черед", "меня", "смен", "переключ")) for w in v[1]
        ):
            return False
        return not (
            key.startswith("race.")
            and v[1] & {"светофора", "логотипа", "машине", "авто", "завтра", "вчера"}
        )

    def find(self, text, *, race=None, private=False, limit=None):
        q = allowed(text, personal=False)
        if not q:
            return None
        active = race is not None
        if active:
            from .race_comment import counters

            counters(race)
        a = view(q)
        # No personal lesson is exposed to a game, a shared screen or a document.
        own = []
        if private and not active and allowed(text):
            for row in self.personal.relevant(q):
                if row["question"] == q:
                    return Match(
                        row["reply"],
                        "taught",
                        "lesson",
                        lesson_id=row["id"],
                        question=q,
                    )
                if row["vector"] and domain(q, a, view(row["question"]), personal=True):
                    own.append(row)
        public = [
            i for i, k in enumerate(self.keys) if active or not k.startswith("race.")
        ]
        for i in public:
            if q == self.prompts[i]:
                key = self.keys[i]
                return Match(sentence(self.body[key], race), "card", key)
        if self.encoder is None or self.verifier is None or not public and not own:
            return None
        vector = self.encoder.encode([q])[0]
        if vector.shape != (WIDTH,) or not np.isfinite(vector).all():
            return None
        known = None
        if public and self.selector is not None:
            rows = self.families.features(
                a, vector, self.embeddings, self.verifier, active
            )
            candidate = self.selector.choose(
                rows,
                cut=limit if limit is not None else 1.5,
                eligible=lambda i: self.supports(a, self.families.keys[i], active),
            )
            if candidate is not None:
                i, score = candidate
                key = self.families.keys[i]
                known = Match(
                    sentence(self.body[key], race), "card", key, round(score, 3)
                )
        if not active and self.guide is not None:
            match = self.guide.choose(a, vector, text)
            if match is not None:
                card, value = match
                known = Match(card.reply, "guide", "help." + card.key, round(value, 3))
        if not own:
            return known
        ranked = {}
        for row in own:
            v = np.frombuffer(row["vector"], dtype="<f4")
            sim = float(v @ vector)
            if not np.isfinite(sim) or not 0.87 <= sim <= 1.0001:
                continue
            b = view(row["question"])
            if (
                not (a[3] and b[3])
                or min(len(a[3] & b[3]) / len(a[3]), len(a[3] & b[3]) / len(b[3]))
                < 0.64
            ):
                continue
            score = float(
                self.verifier.score(np.asarray(feature(a, b, sim), np.float32))
            )
            if equivalent(a, b, sim, score):
                old = ranked.get(row["reply"])
                if old is None or score > old[0]:
                    ranked[row["reply"]] = (score, row["id"], row["question"])
        ordered = sorted(ranked.items(), key=lambda t: -t[1][0])
        if not ordered:
            return known
        if known or len(ordered) > 1 and ordered[0][1][0] - ordered[1][1][0] < 2.5:
            return Match(
                "Уточни вопрос. Подходят разные ответы.", "taught", "ambiguous"
            )
        answer, (score, key, question) = ordered[0]
        return Match(answer, "taught", "lesson", round(score, 3), key, question)
