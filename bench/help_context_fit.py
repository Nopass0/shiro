"""Train on authored situations and hard counterexamples, then replay each pause.

Challenge traces are never added to training. An early answer counts as a
miss. We report possible guide selections only, not a full application score.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from bench.help_acoustic_fit import records
from bench.help_voice_data import phrases
from bench.windows_help_fit import BASE, CONTRAST, TABLE, fit, lines
from shira.continuation import ChatPause
from shira.help_context import (
    FILE,
    STORIES,
    Context,
    Corpus,
    examples,
    features,
    question,
    ranking,
    segments,
)
from shira.reply_match import matrix, normalize
from shira.semantic import Meaning
from shira.windows_help import Help, checksum


def replay(record, gate=True):
    g = ChatPause()
    out = []
    for frame, kind, i, text, code in record["turns"]:
        event = {"event": kind, "id": i, "text": text, "code": code}
        if gate:
            out.extend(g.tick(frame))
            out.extend(g.route(event, frame))
        else:
            out.append(event)
    out.extend(g.tick(9999))
    replies = [x for x in out if x["event"] == "heard"]
    stop = any(x["event"] in ("stop", "incomplete") for x in out)
    if stop or len(replies) != 1:
        return "", "split" if not stop else "cancelled"
    ans = replies[0]
    if "prior_clause" in ans:
        return ans["prior_clause"] + ". " + ans["text"], "joined"
    if sum(x[1] == "heard" for x in record["turns"]) != 1:
        return ans["text"], "suffix"
    return ans["text"], "single"


def traces(data, split, speaker):
    cases = phrases(split)
    for i, (key, prompt) in enumerate(cases):
        path = data / "turns" / split / speaker / f"{i:04d}.json"
        record = json.loads(path.read_text("utf8"))
        if (key, prompt, speaker, i) != (
            record["key"],
            record["prompt"],
            record["voice"],
            record["index"],
        ):
            raise ValueError("changed prompt or speaker")
        yield record


def train_rows(data, guide, datasets):
    regular = [
        "Слушай можно подсказать ",
        "Подскажи пожалуйста мне на работе ",
        "Помоги понять про компьютер ",
        "Я первый раз на этом компьютере ",
        "Я не могу вспомнить ",
        "Мы сейчас за ноутбуком ",
    ]
    stories = phrases("compound")
    for i, c in enumerate(guide.cards):
        key, text = stories[i]
        assert c.key == key
        intro, ask = text.split(". ", 1)
        yield key, text, 6
        yield key, ask, 5
        for j, short in enumerate(c.queries):
            yield key, regular[(i + j) % len(regular)] + short, j
            yield key, intro + " " + short, j
            if j % 2 == 0:
                yield key, short + " а то я совсем запутался в кнопках", j
    for _, text in phrases("detours"):
        yield "", text, None
        yield "", text.replace(". ", " "), None
    for text in lines(CONTRAST):
        yield "", "Я сейчас за компьютером. " + text, None
    for speaker in ("denis", "dmitri"):
        for i, k, t, _ in records(data / "voice" / "train" / speaker):
            if k and t:
                yield k, regular[i % len(regular)] + t, i % 4
    for pair in datasets:
        split, speaker = pair.split("/")
        if split not in ("compound", "detours"):
            raise ValueError("only named training files")
        for r in traces(data, split, speaker):
            q, mode = replay(r)
            if q and mode != "suffix":
                yield r["key"], q, 6 if r["key"] else None
            text = " ".join(x[3] for x in r["turns"] if x[1] == "heard")
            if text and normalize(q) != normalize(text):
                yield r["key"], text, 6 if r["key"] else None


def fit_context(args, guide, encoder):
    entries = examples(guide.cards)
    vectors = matrix([q for group in entries for q in group], encoder)
    corpus = Corpus(guide.cards, entries, vectors)
    keys = [c.key for c in guide.cards]
    unique = {}
    for key, text, drop in train_rows(args.data, guide, args.learn):
        q = question(text)
        if q:
            unique[q] = (key, drop)
    qs = list(unique)
    vectors2 = matrix([s for q in qs for s in (q, segments(q)[1])], encoder)
    rows = []
    labels = []
    for ix, q in enumerate(qs):
        key, drop = unique[q]
        omit = (keys.index(key), drop) if drop is not None else None
        for excluded in (None, omit) if omit else (None,):
            results = features(q, vectors2[2 * ix : 2 * ix + 2], corpus, drop=excluded)
            for i, x, _ in results:
                rows.append(x)
                labels.append(keys[i] == key)
    weights, stats = fit(
        np.asarray(rows, np.float32), np.asarray(labels), seed=3511, steps=460
    )
    np.savez(
        args.out / FILE,
        guide=checksum(TABLE),
        stories=checksum(STORIES),
        cut=args.cut,
        gap=args.gap,
        vectors=vectors,
        **{f"w{i}": v for i, v in enumerate(weights)},
    )
    stats.update(
        inputs=len(qs),
        extras=args.learn,
        guide=checksum(TABLE),
        stories=checksum(STORIES),
    )
    (args.out / "training.json").write_text(json.dumps(stats, indent=2) + "\n", "utf8")
    print(stats, flush=True)


def evaluate(data, model, encoder, split, speaker):
    calls = []
    if speaker == "text":
        cases = [(k, raw, "text") for k, raw in phrases(split)]
    else:
        cases = [(r["key"], *replay(r)) for r in traces(data, split, speaker)]
    texts = list(dict.fromkeys(question(raw) for _, raw, _ in cases if question(raw)))
    vec = (
        matrix([s for q in texts for s in (q, segments(q)[1])], encoder)
        if texts
        else []
    )
    emb = {q: vec[i * 2 : i * 2 + 2] for i, q in enumerate(texts)}
    for key, raw, mode in cases:
        q = question(raw)
        row = {
            "key": key,
            "raw": raw,
            "mode": mode,
            "guess": "",
            "score": -100,
            "gap": -100,
            "allowed": False,
            "ms": 0,
            "gate": bool(q),
        }
        if q:
            start = time.perf_counter()
            scores = ranking(features(q, emb[q], model.corpus), model.weights)
            peak, idx, valid = scores[0]
            row.update(
                guess=model.corpus.cards[idx].key,
                score=round(peak, 5),
                gap=round(peak - scores[1][0], 5),
                allowed=valid,
                ms=round((time.perf_counter() - start) * 1e3, 3),
            )
        calls.append(row)
    return calls


def metrics(rows, cut, gap):
    from collections import Counter

    known = sum(bool(r["key"]) for r in rows)
    hits = [r for r in rows if r["allowed"] and r["score"] >= cut and r["gap"] >= gap]
    out = {
        "n": len(rows),
        "known": known,
        "other": len(rows) - known,
        "mode": dict(Counter(r["mode"] for r in rows)),
        "considered": sum(r["gate"] for r in rows),
        "correct": sum(r["key"] == r["guess"] for r in hits),
        "wrong": sum(bool(r["key"]) and r["key"] != r["guess"] for r in hits),
        "false": sum(not r["key"] for r in hits),
        "missed": known - sum(bool(r["key"]) for r in hits),
    }
    return out


def run(args):
    args.out.mkdir(exist_ok=True, parents=True)
    guide = Help(Path("models"))
    encoder = Meaning(BASE)
    if args.train:
        fit_context(args, guide, encoder)
    model = Context(args.out / FILE, guide)
    report = {"cut": model.cut, "gap": model.gap}
    for pair in args.evaluate:
        split, speaker = pair.split("/")
        if split == "longtest" and args.train:
            raise ValueError("evaluation is never a training input")
        rows = evaluate(args.data, model, encoder, split, speaker)
        (args.out / (pair.replace("/", "-") + ".json")).write_text(
            json.dumps(rows, ensure_ascii=False, indent=2) + "\n", "utf8"
        )
        result = metrics(rows, model.cut, model.gap)
        print(pair, result, flush=True)
        report[pair] = result
    (args.out / args.report).write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", "utf8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--data", type=Path, default=Path("runs/help"))
    p.add_argument("--train", action="store_true")
    p.add_argument("--learn", action="append", default=[])
    p.add_argument("--cut", type=float, default=1.0)
    p.add_argument("--gap", type=float, default=1.7)
    p.add_argument("--report", default="dev.json")
    p.add_argument(
        "--evaluate",
        nargs="+",
        default=[
            "blind/text",
            "blind/denis",
            "blind/natasha",
            "blind/dmitri",
            "audio_hold/text",
            "check/text",
        ],
    )
    run(p.parse_args())
