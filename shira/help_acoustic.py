"""Optional read-only help topics from uncertain phonemes at the end of a question.

The result is a key in a closed set of support pages. No decoded text, voice
input, contact name, filename or proposed action crosses this boundary.
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import numpy as np

from .language import clean
from .race_ear import ALPHABET
from .reply_match import normalize, view
from .windows_help import (
    EXCLUDE,
    FUNCTION,
    checksum,
    compatible,
    examples,
    novelty,
    read,
    restrict,
)

APPS = {
    "windows": "виндовс",
    "chrome": "хром",
    "edge": "эдж",
    "gmail": "джимейл",
    "word": "ворд",
    "excel": "эксель",
    "google": "гугл",
    "microsoft": "майкрософт",
    "inprivate": "ин прайвет",
}
FILE = "help_acoustic.npz"
TABLE = Path("data/windows_help.tsv")
STOP = re.compile(
    r"\b(?:не|нет|без|вместо|отмени\w*|стоп|стой|запрет\w*|никак\w*|нельзя|никогда|кроме|необходимо|удали\w*|отключ\w*|останов\w*|нажми|перешли|включи|сделай|создай|выполни|настроить|закрой|открой|покажи|запусти|введи|сохрани|расскажи|придумай|забудь|запомни)\b"
)
ASK = re.compile(
    r"^(?:(?:так |а |пожалуйста |широ )*(?:как\w*|где|куда|чем|что|можно|подскажи|напомни|есть|когда|объясни|скажи|каки\w*))\b"
)
# Conditions that cannot be expressed by the simple shortcut on a card.
QUALIFIER = re.compile(
    r"\b(?:расписан|списан|таймер|кажды|автомат|назавтра|утром|сегодня|вечер|через \w+ минут|периодич|запланир|только|отдельн|разрешен|право|права|доступ|чуж|приватн|секрет|владельц|вместе|параллел|выключ|удал|сброс|отключ|обнов|скач|переназнач|восстанов|деактив|включить|очист|исправ|включать|отключать|назнач|проверить|скрыть|стереть|меню|услови|навсегда|кроме|запрет)\w*\b"
)
PHONEME = {"url": "урл", **APPS}

SKIP = frozenset(
    [
        "чем",
        "как",
        "это",
        "какая",
        "что",
        "какой",
        "какие",
        "каким",
        "где",
        "когда",
        "запрос",
        "подскажи",
        "можно",
        "надо",
        "мне",
        "почему",
        "куда",
        "кнопки",
        "сколько",
        "клавиши",
        "нажатие",
        "кнопка",
        "какому",
        "слова",
        "если",
        "быстро",
        "сочетание",
        "для",
        "где",
        "какая",
        "всех",
        "все",
        "какой",
        "какие",
        "в",
        "через",
        "только",
        "которое",
        "этом",
        "нужен",
        "сделать",
        "которые",
        "клавиатуры",
        "клавишами",
    ]
)
HID = 16
DIM = 41


def accepted(raw):
    text = clean(raw)
    if (
        not 12 <= len(text) <= 96
        or STOP.search(text)
        or QUALIFIER.search(text)
        or not ASK.search(text)
        or not 3 <= len(text.split()) <= 15
        or not restrict(text)
    ):
        return ""
    return text


SPECIALIZED = {
    "word": r"\b(?:ворд|ворте|ворде|во[рт]т?д|документ|абзац|шрифт|регистр|непечатн|выделенн\w* текст)\w*",
    "excel": r"\b(?:эк[сз]|ексел|эксел|ксел|иксе|книг|ячейк|заголов\w* при прокрут|формул|столбц|диапазон|лист\w* таблиц)\w*",
    "gmail": r"\b(?:джим|джинм|гугл|гмейл)\w*",
    "edge": r"\b(?:эй?дж|едж)\w*",
    "browser": r"\b(?:хром|браузер|эй?дж|едж|вкладк|вкладо|страни[цт]|сайт|полноэкран|заклад|адресн\w* строк)\w*",
    "explorer": r"\b(?:проводн|папк|файл|каталог|директори)\w*",
}
TOPIC = {k: re.compile(s) for k, s in SPECIALIZED.items()}
UNSUPPORTED = re.compile(
    r"\b(?:блокнот|сноск|профиль|либр|лебро|сортиров|скача|завис|шаблон|переверн|перенес|перемест|копирова\w* на|"
    r"прислать|переслать|пересыл|выгруз|импорт|экспорт|автоответ|сочин|письм\w* ответ|написать|поделит|шифр|"
    r"установ|отлуч|отключ|фон|картинк|заставк|почин|причин|защит|разреш|включени|при запуске|сохранени\w* настро|"
    r"сразу несколько|сразу все|по времени|по дате измен|внутри документ|бесплатн|цен[аеуы]|сколько стоит|обои)\w*"
)
# The same stem in different contexts is insufficient. Lose some coverage to
# avoid silently substituting a neighboring support page for a missing one.
ACTION = {
    "url": r"\b(скоп|копир|выдел|буфер|строк|адресн|клавиш|комбинац)",
    "preview": r"\b(пред[уп]|просмотр\w* файл|содержим|не открыв|справа)",
    "zoom": r"\b(масштаб|страниц|сайт|текст|шрифт|браузер)",
    "history": r"\b(обмен|буфер|копиров|вставля)",
    "clear": r"\b(формат|оформл|стил)",
    "layout": r"\b(переключ|сменить|выбр|поменя|менять|меняю)",
    "lock": r"\b(сеанс|экран|ноутбук|компьютер|виндо|рабочий стол)",
}
ACTION = {k: re.compile(v) for k, v in ACTION.items()}


def fuzzy_prefix(w, root):
    """Tolerate a single substituted or inserted grapheme in longer roots."""
    if len(root) < 4 or len(w) < len(root):
        return False
    if sum(a != b for a, b in zip(w[: len(root)], root, strict=True)) <= 1:
        return True
    return any((w[:i] + w[i + 1 :]).startswith(root) for i in range(len(root)))


def supports(card, raw):
    """The answer worker rechecks both the topic and the disputed operands."""
    if not isinstance(raw, str) or not accepted(raw):
        return False
    query = normalize(raw)
    v = view(query)
    words = v[1]
    scopes = restrict(raw)
    if not scopes or not compatible(card, v) or UNSUPPORTED.search(query):
        return False
    if card.key in ACTION and not ACTION[card.key].search(query):
        return False
    if len(scopes) == 1 and card.scope not in scopes:
        return False
    if card.scope in TOPIC and not TOPIC[card.scope].search(query):
        return False
    if card.scope == "windows" and card.scope not in scopes:
        return False
    found = [any(w.startswith(g) for w in words) for g in card.terms]
    if not any(found):
        return False
    if all(found):
        return True
    if card.key == "history" and "обмена" in words and found[1]:
        return True
    if sum(found) < len(found) - 1:
        return False
    missing = card.terms[found.index(False)]
    return any(fuzzy_prefix(w, t) for w in words for t in missing)


def tokens(q):
    translated = " ".join(APPS.get(w, w) for w in clean(q).split())
    return [
        w
        for w in translated.split()
        if len(w) > 2 and w not in SKIP and set(w) <= set(ALPHABET)
    ]


def phrases(words):
    return frozenset(
        g for w in words for i in range(len(w) - 1) for g in (w[i : i + 2],)
    )


@lru_cache(maxsize=4)
def layout(lexicon):
    # One query term per chain. Scores have shape n*(longest word*2+1).
    depth = 2 * max(map(len, lexicon)) + 1
    target = np.full((len(lexicon), depth), 34, np.intp)
    for i, word in enumerate(lexicon):
        target[i, 1 : 2 * len(word) : 2] = [ALPHABET.index(c) for c in word]
    skip = np.zeros_like(target, dtype=bool)
    skip[:, 2:] = (target[:, 2:] != 34) & (target[:, 2:] != target[:, :-2])
    return (
        target.ravel(),
        np.where(skip.ravel(), 0.0, -np.inf).astype(np.float32),
        np.arange(len(lexicon)) * depth + 2 * np.array(list(map(len, lexicon))) - 1,
        depth,
    )


def keyword_viterbi(logp, lexicon):
    """Best path scores relative to the unrestricted path, anywhere in the signal.
    The zero cost reset applies only to each chain's initial blank.
    """
    target, skip, final, width = layout(lexicon)
    prior = np.full(len(target) + 2, -np.inf, np.float32)
    prior[2::width] = 0.0
    result = np.full(len(lexicon), -np.inf, np.float32)
    scratch = np.empty(len(target), np.float32)
    for row in logp:
        np.maximum(prior[2:], prior[1:-1], out=scratch)
        np.maximum(scratch, prior[:-2] + skip, out=scratch)
        prior[2:] = scratch + row[target]
        prior[2::width] = 0.0
        np.maximum(result, prior[final + 2], out=result)
    return result


class Lexicon:
    def __init__(self, source=TABLE):
        self.cards = read(source)
        self.keys = [card.key for card in self.cards]
        self.examples = []
        vocab = {}
        for card in self.cards:
            for q in card.queries:
                words = tokens(q)
                if not words:
                    raise ValueError("no acoustic words")
                ids = [vocab.setdefault(w, len(vocab)) for w in words]
                self.examples.append((tuple(words), phrases(words), ids))
        self.views = examples(self.cards)
        self.terms = []
        for card in self.cards:
            self.terms.append(
                [
                    [
                        vocab.setdefault(PHONEME.get(w, w).replace(" ", ""), len(vocab))
                        for w in g
                    ]
                    for g in card.terms
                ]
            )
        self.vocab = tuple(vocab)
        self.lengths = np.array(list(map(len, self.vocab)), np.float32)
        freq = np.zeros(len(vocab), np.float32)
        for _, _, ids in self.examples:
            freq[ids] += 1
        self.idf = np.log(1 + len(self.examples) / np.maximum(1.0, freq))

        n = len(self.examples)
        self.count = np.array([len(idx) for _, _, idx in self.examples])
        self.ix = np.zeros((n, self.count.max()), np.intp)
        self.ok = np.arange(self.count.max()) < self.count[:, None]
        self.first = np.array(
            [q.split()[0].lower() for c in self.cards for q in c.queries]
        )
        self.ngram = np.array([len(g) for _, g, _ in self.examples])
        self.roots = [{s[:4] for s in words} for words, _, _ in self.examples]
        self.nroots = np.array(list(map(len, self.roots)))
        for row, (_, _, idx) in enumerate(self.examples):
            self.ix[row, : len(idx)] = idx
        self.norm = self.idf[self.ix] * self.ok
        self.norm /= self.norm.sum(axis=1, keepdims=True)

    def candidates(self, raw, rows, *, omit=None):
        q = accepted(raw)
        if (
            not q
            or rows is None
            or rows.ndim != 2
            or rows.shape[1] != 35
            or not 25 <= len(rows) <= 180
            or not np.isfinite(rows).all()
        ):
            return []
        text = tokens(q)
        if not text:
            return []
        lp = rows.astype(np.float32)
        lp -= lp.max(1, keepdims=True)
        if np.count_nonzero(lp[:, :34].max(1) > -12) < 5:
            return []
        rawscores = keyword_viterbi(lp, self.vocab)
        scores = np.exp(np.maximum(-30.0, rawscores / (1 + self.lengths)))
        gram = phrases(text)
        roots = {w[:4] for w in text}
        sub = scores[self.ix] * self.ok
        common = np.array([len(roots & r) for r in self.roots])
        pairs = np.array([len(gram & grams) for _, grams, _ in self.examples])
        norm = 2 * pairs / (len(gram) + self.ngram)
        prec = pairs / len(gram)
        weighted = (sub * self.norm).sum(1)
        value = 0.43 * weighted + 0.39 * norm + 0.18 * prec
        n = self.count
        ends = sub[np.arange(len(n)), n - 1]
        hits = np.array([w in q for w in self.vocab])
        matrix = np.stack(
            [
                value,
                norm,
                prec,
                common / self.nroots,
                common / len(roots),
                weighted,
                sub.sum(1) / n,
                np.where(self.ok, sub, 1).min(1),
                sub.max(1),
                sub[:, 0],
                ends,
                (sub > 0.65).sum(1) / n,
                (sub > 0.92).sum(1) / n,
                np.minimum(n, 8) / 8,
                np.full(len(n), min(len(text), 8) / 8),
                np.abs(n - len(text)) / 8,
                np.full(len(n), min(len(q), 100) / 100),
                self.first == q.split()[0],
                sub.max(1) > 0.9999,
                (hits[self.ix] & self.ok).sum(1) / n,
            ],
            axis=1,
        ).astype(np.float32)
        if omit is not None:
            matrix[omit] = 0.0
        grouped = matrix[:, 0].reshape(-1, 4)
        peak = grouped.max(1)
        top = np.argsort(-peak, kind="stable")[:4]
        out = []
        v = view(normalize(q))
        scopes = restrict(q)
        for i in top:
            card = self.cards[i]
            jmax = int(grouped[i].argmax())
            best = matrix[i * 4 + jmax]
            group = self.terms[i]
            present = [max(scores[t] for t in g) for g in group]
            exact = [any(w.startswith(g) for w in v[1]) for g in card.terms]
            heard = [max(float(h), p) for h, p in zip(exact, present, strict=True)]
            eligible = [k for k in range(4) if i * 4 + k != omit]
            keywords = {w[:4] for k in eligible for w in self.examples[4 * i + k][0]}
            roots_in = [
                w[:4] in keywords
                for w in text
                if len(w) >= 4 and not w.startswith(FUNCTION)
            ]
            lengths = [len(clean(card.queries[k])) for k in eligible]
            gaps = novelty(v, card, self.views[i], eligible)
            excess = max(0, len(q) - max(lengths))
            extra = np.array(
                [
                    peak[i] - max(peak[j] for j in top if j != i),
                    np.sort(grouped[i])[-2],
                    grouped[i].mean(),
                    min(present),
                    np.mean(present),
                    min(heard),
                    np.mean(heard),
                    float(all(exact)),
                    np.mean(exact),
                    float(card.scope in scopes),
                    float(len(scopes) == 1 and card.scope in scopes),
                    float(
                        card.key in EXCLUDE
                        and any(w.startswith(EXCLUDE[card.key]) for w in v[1])
                    ),
                    sum(roots_in) / max(1, len(roots_in)),
                    excess / 24,
                    abs(len(q) - len(clean(card.queries[jmax]))) / 40,
                    float(q.split()[-1][:4] in keywords),
                    *gaps,
                ],
                np.float32,
            )
            out.append((self.keys[i], np.concatenate((best, extra))))
        return out


def reliable(peak, gap, cut):
    # Wider margin for quiet near-threshold matches. This is a logit,
    # not a calibrated probability of correctness.
    return peak >= cut and gap >= (3.5 if peak < 0 else 2.0)


class Acoustic:
    def __init__(self, path, source=TABLE):
        with np.load(path, allow_pickle=False) as z:
            if str(z["digest"].item()) != checksum(source):
                raise ValueError("guide does not match acoustic head")
            params = tuple(z[f"w{i}"] for i in range(6))
            self.cut = float(z["cut"].item())
        if (
            not -8 <= self.cut <= 30
            or tuple(x.shape for x in params)
            != ((DIM,), (DIM,), (HID, DIM), (HID,), (HID,), (1,))
            or not all(np.isfinite(x).all() and x.dtype == np.float32 for x in params)
            or np.any(params[1] <= 0)
        ):
            raise ValueError("invalid weights")
        self.params = params
        self.lex = Lexicon(source)

    def score(self, candidates):
        if not candidates:
            return []
        m, s, w, b, u, c = self.params
        x = np.stack([x for _, x in candidates])
        y = np.tanh(np.clip((x - m) / s, -5, 5) @ w.T + b) @ u + c[0]
        return sorted(
            ((float(a), key) for a, (key, _) in zip(y, candidates, strict=True)),
            reverse=True,
        )

    def choose(self, raw, rows):
        options = self.score(self.lex.candidates(raw, rows))
        if len(options) < 2 or not reliable(
            options[0][0], options[0][0] - options[1][0], self.cut
        ):
            return None
        key = options[0][1]
        card = self.lex.cards[self.lex.keys.index(key)]
        return key if supports(card, raw) else None
