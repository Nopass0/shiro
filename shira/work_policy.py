"""Small listwise ranker for visible office operations, no task IDs or answer key."""

from __future__ import annotations

import re
from collections import Counter

import numpy as np

# The interface describes operation classes, not the order or the right variant.
# Variable names and filenames are compared at run time and never embedded by ID.
BIND = {"doc", "read", "extract", "catalog", "receiver", "package"}
REF = {
    "doc": "document",
    "inbox": "mail",
    "read": "mail",
    "extract": "mail",
    "index": "browser",
    "catalog": "browser",
    "follow": "browser",
    "csv": "ledger",
    "book": "ledger",
}
CUES = {
    "document": r"\b(?:документ\w*|договор\w*|docx)\b",
    "mail": r"\b(?:письм\w*|почт\w*|входящ\w*)\b",
    "browser": r"\b(?:страниц\w*|выпуск\w*|каталог\w*|сайт\w*)\b",
    "ledger": r"\b(?:реестр\w*|csv|xlsx|книг\w*|объедините)\b",
}
TOKEN = re.compile(r"[а-яёa-z]+")
NFEAT = 12


def normalize(s):
    return " ".join(str(s).casefold().replace("ё", "е").split())


def source(obs):
    f = obs["facts"]
    return tuple(
        normalize(t) for t in [obs["task"], f.get("document", ""), f.get("letter", "")]
    )


def terms(texts):
    """A sparse query containing word and phrase tokens separated by provenance."""
    for tag, line in zip("tdl", texts):
        seq = TOKEN.findall(line)
        # Case numbers and scenario headings are not evidence for unit prices.
        if tag == "t":
            seq = TOKEN.findall(re.sub(r"^.*?\b[a-z]{3}-\d{4}\.", "", line, count=1))
        for i, w in enumerate(seq):
            yield tag + " " + w
            if i:
                yield tag + " " + seq[i - 1] + " " + w


def positions(text):
    words = {}
    # Prefer explicit references to quoted input files over generic mentions
    # of the same topic in a scenario description.
    named = {
        "document": r"«[^»]*\.docx»",
        "ledger": r"«[^»]*\.csv»",
        "browser": r"«выпуск\b",
        "mail": r"«[a-z]{2,6}-\d+\b",
    }
    for key, rx in CUES.items():
        m = re.search(named[key], text) or re.search(rx, text)
        if m:
            words[key] = m.start()
    return {key: i for i, key in enumerate(sorted(words, key=words.get))}


def identity(candidate):
    key = candidate["id"].split(".")
    stage = key[1]
    if stage in BIND or len(key) < 3:
        return stage
    return ".".join(key[1:])


def attributes(candidates, texts, places=None):
    task, doc, letter = texts
    if places is None:
        places = positions(task)
    x = np.zeros((len(candidates), NFEAT), np.float32)
    names = []
    for i, entry in enumerate(candidates):
        stage = entry["id"].split(".")[1]
        title = normalize(entry["title"])
        names.append(stage)
        for j, t in enumerate((task, doc, letter)):
            if not title or not t:
                continue
            k = t.find(title)
            x[i, j] = float(k >= 0)
            x[i, j + 3] = float(
                k >= 0 and (k + len(title) == len(t) or t[k + len(title)] in ".!?»")
            )
        if stage in REF:
            place = places.get(REF[stage], 4)
            x[i, 6] = 1
            x[i, 7] = 1.0 - place * 0.25
            x[i, 8] = float(place == 0)
        x[i, 9] = stage in BIND
        x[i, 10] = min(len(title), 100) / 100.0
    for i, stage in enumerate(names):
        if stage in BIND:
            x[i, 11] = float(
                x[i, :3].any()
                and not any(
                    names[j] == stage and x[j, :3].any() and x[j, 10] > x[i, 10]
                    for j in range(len(names))
                )
            )
    return x


def vector(texts, vocab):
    x = np.zeros(len(vocab), np.float32)
    for term, count in Counter(terms(texts)).items():
        i = vocab.get(term)
        if i is not None:
            x[i] = min(1, count)
    return x


def files_and_choices(obs):
    return [c for c in obs["candidates"] if c["id"] != "review.reconsider"]


def _silu(x):
    return x / (1.0 + np.exp(-np.clip(x, -40, 40)))


class WorkPolicy:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as f:
            self.w = dict(f)
        self.vocab = {t: i for i, t in enumerate(self.w.pop("vocab").tolist())}
        self.actions = {t: i for i, t in enumerate(self.w.pop("actions").tolist())}
        self.last = None

    def reset(self):
        self.last = None

    def scores(self, obs):
        choices = files_and_choices(obs)
        if not choices or obs["status"] != "active":
            return None
        ids = [self.actions.get(identity(c)) for c in choices]
        if any(i is None for i in ids):
            return None
        texts = source(obs)
        w = self.w
        if self.last is None or texts != self.last[0]:
            raw = vector(texts, self.vocab)
            query = _silu(raw @ w["embed"] + w["bias"])
            self.last = (texts, query, positions(texts[0]))
        _, query, places = self.last
        geo = attributes(choices, texts, places)
        # One neural score per visible candidate, independent of menu ordering.
        logits = w["head"][ids] @ query + w["prior"][ids]
        z = _silu(geo @ w["linear"] + w["shift"][ids])
        logits += z @ w["out"]
        return choices, logits, geo

    def suggest(self, obs):
        if not obs.get("ok") or obs.get("status") != "active":
            return None
        result = self.scores(obs)
        if result is None:
            return None
        choices, logits, geo = result
        best = int(logits.argmax())
        score = 1.0 / float(np.exp((logits - logits[best]) * 0.72).sum())
        item = choices[best]
        stage = item["id"].split(".")[1]
        if stage in BIND:
            if not geo[best, 11]:
                return None
            count = sum(
                c["id"].split(".")[1] == stage and bool(g[11])
                for c, g in zip(choices, geo)
            )
            if count != 1:
                return None
        reason = "Доступный шаг по ходу дела."
        if stage in BIND:
            ref = ("поручении", "договоре", "письме")[int(geo[best, :3].argmax())]
            reason = "Нашла совпадение в " + ref + "."
        elif item["kind"] == "select":
            reason = "Выбор по условиям задания и прочитанным материалам."
        elif item["kind"] == "review":
            reason = "Все результаты собраны. Осталась независимая проверка файлов."
        elif item["kind"] == "write":
            reason = "Все источники для этого файла уже собраны."
        return {
            "candidate": item["id"],
            "confidence": round(score, 6),
            "reason": reason,
        }
