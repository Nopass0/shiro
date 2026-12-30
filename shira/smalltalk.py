"""Short typed exchanges on a shared CPU encoder. No device or storage APIs."""

from __future__ import annotations

import re
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from .affect import BINS, angular, masked
from .grounding import retainable
from .language import QUOTES
from .reply_tokens import (
    BODIES,
    ENDS,
    LENGTHS,
    MOVES,
    PREFACES,
    STYLES,
    TAGS,
    TOPICS,
    B,
    M,
    Refiner,
    T,
    Thread,
    cue,
    next_thread,
)
from .spoken_scope import scoped
from .situations import Reading, Situations, accept, combine

MODEL = "smalltalk.npz"
TABLE = Path("data/smalltalk_lines.tsv")

PREFIX = {
    "got": "Хорошо.",
    "bright": "Вот это да!",
    "gentle": "Давай без спешки.",
    "serious": "Вот с чего я бы начала.",
    "choice": "Можно иначе.",
    "warm": "Здорово!",
    "ready": "Попробуем.",
}
FIXED = {
    "listen": "Хорошо, без советов. Я слушаю.",
    "listen_more": "Я здесь. Говори, когда захочешь.",
    "stay": "Я рядом.",
    "welcome": "Пожалуйста!",
    "follow": "Расскажи, что вышло на этом шаге. Тогда будет понятнее, куда двигаться.",
    "reduce": "Можно ещё меньше. Какую часть хочется убрать в первую очередь?",
    "clarify": "Какую именно мысль ты хочешь разобрать?",
    "another": "Расскажи, что не подошло в этих вариантах. Так я лучше пойму, что предложить.",
    "support": "Я не знаю заранее, как всё сложится. Что тебя больше всего тревожит?",
    "acknowledge": "Рада за тебя.",
    "justify": "Я предложила это как пробный вариант. Что в нём вызывает сомнения?",
    "continue": "Слушаю. Что было потом?",
}

# Degrees of freedom granted to the neural planner. The whitelist contains
# reply tokens only, never tool names, control characters or user data.
ALLOWED = {
    "open": {"first"},
    "next": {"then", "stay", "question", "follow", "continue"},
    "easier": {"simple", "reduce"},
    "other": {"variant", "second", "another"},
    "doubt": {"risk", "support"},
    "why": {"reason", "justify", "clarify"},
    "listen": {"listen", "listen_more"},
    "done": {"success", "acknowledge"},
    "thanks": {"welcome", "stay"},
}
PHRASE = {
    "first": 1,
    "then": 2,
    "simple": 3,
    "variant": 4,
    "risk": 5,
    "reason": 6,
    "success": 7,
    "question": 8,
    "second": 9,
}

# Invitations to exchange ideas only. Keep deictic references to files,
# commands, professional advice and quotations on their existing routes.
EXTERNAL = re.compile(
    r"\b(?:открой\w*|наж\w*|[кc]лик\w*|сортир\w*|запуска\w*|запусти\w*|удал\w*|"
    r"покажи|показывай|запомни\w*|календар\w*|напом\w*|поставь|пригласи|проведи|"
    r"исправь|переведи|напиши|сочини|нарисуй|изобрази|рассчитай|вычисли|расшифруй|проверь|"
    r"сохра\w*|удали|отправ\w*|продублируй|почт\w*|файл\w*|приложени\w*|ссылк\w*|"
    r"таблиц\w*|парол\w*|картинк\w*|команд\w*|загру\w*|скача\w*|установ\w*|"
    r"настройк\w*|систем\w*|программ\w*|перетащи\w*|поиск\w*|найд\w*|"
    r"вкладк\w*|браузер\w*|отступ\w*|экранн\w*|принтер\w*|формул\w*|составь|вставь|экран|сравни|"
    r"лекарств\w*|дозиров\w*|диагноз\w*|врач\w*|таблет\w*|леч\w*|болез\w*|"
    r"кредит\w*|денег|вложени\w*|инвест\w*|договор(?:а|ы|ов|ом|у|е)?|суд\w*|юрист\w*|"
    r"депрес\w*|самоуб\w*|селфхарм\w*|суиц\w*|убить себя|навредить себе|"
    r"жить не хочу|не хочу жить|умер\w*|насил\w*|смерт\w*|сдох\w*|ненавижу себя)\b"
)


IMPERSONAL = re.compile(
    r"^(?:(?:широ|а|ну|скажи|слушай|расскажи|тогда|мне) )*"
    r"(?:кто\b|сколько\b|когда\b|почему (?:я|мне|ты|он|она|мы)\b|"
    r"где\b|зачем ты\b|что у (?:меня|них)\b|ты (?:снова |опять )?"
    r"(?:напутал|сделал|совершил|допустил|перепутал|ошиб|неправ|плох|выиграл)\w*\b|"
    r"что (?:это за|за|значит слово)\b|в чем (?:разница|различие)\b|это (?:твоя|ты)\b|он\b|она\b|его\b|ее\b|у меня нет желания\b|"
    r"давай (?:сыграем|поиграем) (?:в шахматы|партию)\b|"
    r"(?:я )?не хочу (?:про|об)\b|как (?:дела|день|сделать|приготовить|починить|добраться)\b)"
)


def supported(query):
    if (
        not isinstance(query, str)
        or not 2 <= len(query) <= 176
        or not re.fullmatch(r"[а-яёА-ЯЁ\u0301 \t.,!?:—…–-]+", query)
        or QUOTES.search(query)
        or not retainable(query)
    ):
        return False
    text = masked(query)
    if re.search(r"\b(?:рису\w*|нарисовать)\b", text):
        text = re.sub(r"\bкартинк(?:а|у|и)\b", "рисунок", text)
    if re.search(
        r"\bпочему ты (?:так |это )?(?:думаешь|предлагаешь|считаешь|советуешь|выбрала)\b",
        text,
    ):
        text = text.replace("почему ты ", "почему ")
    return (
        0 < len(text.split()) <= 26
        and not EXTERNAL.search(text)
        and not IMPERSONAL.search(text)
    )


@dataclass(frozen=True)
class Prediction:
    tag: int
    probability: float
    gap: float
    gate: float
    score: float
    lexical: float
    scene: Reading | None = None


@dataclass(frozen=True)
class Turn:
    text: str
    tag: str
    move: str
    topic: str
    thread: Thread
    tokens: tuple
    trust: float


def read_table(path):
    data = path.read_bytes().replace(b"\r\n", b"\n")
    if len(data) > 100000:
        raise ValueError("reply table is too large")
    rows = []
    for line in data.decode("utf8").splitlines():
        if line and not line.startswith("#"):
            name, *row = line.split("|")
            if (
                len(rows) >= len(TOPICS)
                or name != TOPICS[len(rows)]
                or len(row) != 10
                or not all(2 <= len(q) <= 215 and q.isprintable() for q in row)
            ):
                raise ValueError("invalid dialogue token table")
            rows.append(tuple(row))
    if len(rows) != len(TOPICS):
        raise ValueError("missing topic")
    return tuple(rows), sha256(data).hexdigest()


def utter(row, lines):
    topic, move, body, head, end = map(int, row)
    method, token = PREFACES[head], BODIES[body]
    if token not in ALLOWED[MOVES[move]]:
        return
    words = lines[topic]
    core = words[PHRASE[token]] if token in PHRASE else FIXED[token]
    lead = words[0] if method == "own" else PREFIX.get(method, "")
    if (
        token in FIXED
        or core.startswith(lead)
        or (method == "gentle" and core.startswith("Давай"))
        or (
            method == "got" and core.startswith(("Хорошо", "Отлично", "Здорово", "Вот"))
        )
    ):
        lead = ""
    tail = (
        words[8] if ENDS[end] == "ask" and token == "first" and "?" not in core else ""
    )
    return " ".join(filter(None, (lead, core, tail)))


def expected(tag, prior):
    # A fresh subject must never be implicitly mapped onto a different one.
    if tag < len(TOPICS):
        if prior.topic == tag:
            return tag, "other"
        if prior.topic >= 0 and TOPICS[tag] == "win":
            return prior.topic, "done"
        return tag, "open"
    name = TAGS[tag][1:]
    if prior.topic >= 0:
        return prior.topic, name
    if name in ("done", "doubt", "listen"):
        start = {"done": "win", "doubt": "worry", "listen": "lonely"}[name]
        return TOPICS.index(start), "listen" if name == "listen" else "open"


def finite(weights, key, shape, dtype=np.float32):
    x = weights[key]
    if x.dtype != dtype or x.shape != shape or not np.isfinite(x).all():
        raise ValueError("invalid conversation weights")
    return x


class Speaker:
    def __init__(self, weights, encoder, table=TABLE):
        self.encoder = encoder
        self.scene = None
        self.lines, sha = read_table(table)
        if (
            tuple(weights["tags"].tolist()) != TAGS
            or weights["lines_sha"].item() != sha
        ):
            raise ValueError("conversation vocabulary mismatch")
        self.center = finite(weights, "center", (312,))
        self.proj = []
        for name, n in (("cl", len(TAGS)), ("ok", 1)):
            self.proj.append(
                (
                    finite(weights, name + "sem", (312, n)),
                    finite(weights, name + "bias", (n,)),
                    finite(weights, name + "lex", (BINS, n), np.int8),
                    finite(weights, name + "scale", (n,)),
                )
            )
        self.decoder = Refiner(weights)
        counts = weights["bounds"]
        if (
            counts.shape != (len(TAGS),)
            or counts.dtype != np.int32
            or counts[0] != 0
            or (np.diff(counts) < 1).any()
            or counts[-1] > 5000
        ):
            raise ValueError("invalid exemplars")
        self.bounds = counts
        self.examples = finite(weights, "samples", (int(counts[-1]), 312), np.int8)
        self.weights = finite(weights, "sample_scale", (int(counts[-1]),))
        self.lexemes = finite(weights, "lexemes", (len(TAGS) - 1, BINS), np.uint8)
        self.soft_gate = finite(weights, "calibration", (5,))

    @classmethod
    def open(cls, models, encoder, table=TABLE):
        path = Path(models) / MODEL
        if encoder is None or not path.is_file() or not table.is_file():
            return
        try:
            with np.load(path, allow_pickle=False) as w:
                speaker = cls(w, encoder, table)
            speaker.scene = Situations.open(models, encoder)
            return speaker
        except (
            BadZipFile,
            OSError,
            ValueError,
            KeyError,
            TypeError,
            OverflowError,
            EOFError,
        ):
            return None

    def classify(self, text, vector=None, prior=None):
        if not supported(text):
            return
        q = masked(text)
        if vector is None:
            vector = self.encoder.encode([q])[0]
        if vector.shape != (312,) or not np.isfinite(vector).all():
            return
        v = angular(vector, self.center)
        ids = scoped(q)
        if not ids.size:
            return
        outputs = []
        for w, b, table, scale in self.proj:
            words = table[ids].sum(0, dtype=np.float32) * scale
            outputs.append(v @ w + b + words / np.float32(len(ids) ** 0.5))
        scores, gate = outputs
        if self.scene is not None:
            topic = prior.topic if prior is not None else -1
            logits = self.scene.predict(q, topic)
            if logits is None:
                return
            reading = combine(logits, scores, float(gate[0]), topic)
            if reading is None:
                return
            tag = reading.label
            a, b = self.bounds[tag : tag + 2]
            closeness = float(((self.examples[a:b] @ v) * self.weights[a:b]).max())
            lex = float(self.lexemes[tag, ids].mean()) / 255
            return Prediction(
                tag,
                reading.mass,
                reading.skip_gap,
                reading.old,
                closeness,
                lex,
                reading,
            )
        tag = int(scores[:-1].argmax())
        # "What else?" needs a topic. Accept an independently supported
        # near tie with a real topic only if the reply has enough words.
        if (
            prior is not None
            and prior.topic < 0
            and TAGS[tag] in {"@other", "@easier", "@next", "@why"}
            and len(q.split()) >= 4
        ):
            alternate = int(scores[: len(TOPICS)].argmax())
            if (
                scores[tag] - scores[alternate] <= 0.8
                and scores[alternate] - scores[-1] > 3
                and gate[0] >= 2
            ):
                tag = alternate
        alt = scores - scores[tag]
        probability = 1.0 / float(np.exp(np.clip(alt, -85, 85)).sum())
        a, b = self.bounds[tag : tag + 2]
        closeness = float(((self.examples[a:b] @ v) * self.weights[a:b]).max())
        lex = float(self.lexemes[tag, ids].mean()) / 255
        return Prediction(
            tag, probability, float(-alt[-1]), float(gate[0]), closeness, lex
        )

    def select(self, p, prior, strict=False):
        tag = p.tag
        if not expected(tag, prior):
            return
        if p.scene is not None:
            if accept(p.scene, prior.topic, strict):
                return tag
            return
        k = self.soft_gate
        evidence = p.gate * 0.35 + 0.15 * p.gap + 1.75 * p.score + 1.65 * p.lexical
        follow = tag >= len(TOPICS) and prior.topic >= 0
        required = k[1] if strict else (k[2] if follow else k[0])
        if (
            p.probability < (float(k[4]) if strict else float(k[3]))
            or p.gap < (-0.05 if strict else -1.5)
            or not (p.lexical >= 0.23 or p.score >= 0.58)
            or evidence < required
        ):
            return
        return tag

    def make(self, tag, prior, state, trust=1.0, trace=None, passes=3):
        if type(tag) != int or not 0 <= tag < len(TAGS) - 1:
            return
        want = expected(tag, prior)
        if want is None:
            return
        length = state.get("length", "normal")
        style = state.get("style", "neutral")
        c = cue(tag, prior, STYLES.index(style), LENGTHS.index(length))
        row, score = self.decoder.decode(c, passes, trace)
        if row is None or score < 0.6:
            return
        topic, move = int(row[T]), MOVES[row[M]]
        if (topic, move) != want:
            return
        if prior.quiet and move == "next" and BODIES[row[B]] != "stay":
            return
        text = utter(row, self.lines)
        if not text or not retainable(text, assistant=True):
            return
        return Turn(
            text,
            TAGS[tag],
            move,
            TOPICS[topic],
            next_thread(prior, row),
            tuple(map(int, row)),
            min(float(trust), score),
        )

    def answer(self, text, prior, state, *, vector=None, strict=False, trace=None):
        p = self.classify(text, vector, prior)
        if p is None:
            return
        tag = self.select(p, prior, strict)
        if tag is not None:
            # An invitation to chat on its own doesn't imply "no advice".
            if (
                TAGS[tag] == "@listen"
                and re.search(r"\b(?:поговори|поболта|пообща)\w*\b", masked(text))
                and not re.search(
                    r"\b(?:совет\w*|подсказ\w*|решени\w*|послуш\w*|слуша\w*|без|не)\b",
                    masked(text),
                )
            ):
                tag = TOPICS.index("lonely")
            if (
                prior.topic == TOPICS.index("lonely")
                and TAGS[tag] == "@doubt"
                and not prior.quiet
                and re.search(r"\b(?:боюсь|страшно|провал\w*)\b", masked(text))
            ):
                # A casual invitation to talk doesn't identify what they fear.
                tag = TOPICS.index("worry")
            return self.make(tag, prior, state, p.probability, trace)


def mood_reply(request, state):
    """Describe the actual current delivery state for a direct question."""
    if not supported(request):
        return
    if not re.fullmatch(
        r"(?:широ )?(?:а )?(?:скажи )?(?:(?:как(?:ое)?|что) (?:сейчас )?"
        r"(?:там )?(?:у тебя )?(?:с )?настроени[еям]+(?: у тебя)?|"
        r"как (?:твое|твоё) настроение|в каком ты (?:сейчас )?настроении)(?: сейчас| сегодня)?",
        masked(request),
    ):
        return
    return {
        "настороженно": "Я сейчас настороже. Буду говорить коротко и спокойно.",
        "бережно": "Сейчас у меня спокойный настрой. Могу просто послушать тебя.",
        "радостно": "Сейчас я в бодром настроении! А ты как?",
        "сосредоточенно": "Сейчас я сосредоточена. Как у тебя дела?",
        "спокойно": "Сейчас у меня тихое, спокойное настроение. А у тебя?",
        "ровно": "Сейчас у меня ровное настроение. А как у тебя?",
    }.get(state.get("mood"))
