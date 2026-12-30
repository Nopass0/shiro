"""Слепое сравнение разбора адресов на одних и тех же блоках PCM.

1. grid_trace записывает только трассы CTC искусственных голосов.
2. prepare подаёт варианты текста исходному парсеру Rust.
3. grid_dictation_candidates в Rust принимает решение по каждой строке.
4. report проверяет неизменность входов и публикует только агрегаты.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from hashlib import sha256
from pathlib import Path

import numpy as np

from bench.office_mail_verify import check
from shira.row_speech import (
    COLUMNS,
    DIGITS,
    KEYS,
    LABELS,
    edits,
    eligible,
    graph,
    private_vote,
    suggest,
)

from .grid_challenge import VOICES, fresh, neighbors
from .grid_speech import SPEAKERS, templates

METHODS = ("strict", "edit", "one_edit", "ctc", "agreement", "client")


def cases(args, who):
    draw = neighbors if args.neighbors else fresh if args.fresh else templates
    return draw(args.seed, who)


def nearest(raw):
    out = []
    vocab = {*DIGITS, *KEYS, *LABELS}
    vocab.update(w for f in COLUMNS for w in f.split())
    for word in raw.split():
        if word not in vocab:
            same = [w for w in vocab if edits(w, word) == 1]
            if len(same) == 1:
                word = same[0]
        out.append(word)
    return " ".join(out)


def propose(heard, scores):
    before = time.process_time_ns()
    verdict = private_vote(heard, scores)
    spent = (time.process_time_ns() - before) / 1e6
    if scores is None:
        candidate = None
    else:
        candidate = graph().read(scores)
    return (
        {
            "strict": heard,
            "edit": nearest(heard),
            "one_edit": eligible(heard) or heard,
            "ctc": candidate["words"] if candidate else heard,
            "agreement": suggest(heard, scores) or heard,
            "client": True if verdict is None else verdict,
        },
        round(spent, 4),
    )


def read_json(path):
    return json.loads(path.read_text("utf8"))


def compare_previous(root, speaker, trace):
    items = [
        json.loads(x)
        for x in (root / f"{speaker}.jsonl").read_text("utf8").splitlines()
    ]
    check(len(items) == len(trace), "Размер выборки изменён")
    for item, line in zip(items, trace, strict=True):
        check(
            item["sha256"] == line["sha256"]
            and item["q7"]["heard"] == line["heard"]
            and item["id"] == line["id"]
            and item["speaker"] == speaker,
            "Изменена звуковая дорожка",
        )


def write(path, x):
    with path.open("x", encoding="utf8") as file:
        file.write(json.dumps(x, ensure_ascii=False, indent=2) + "\n")


def prepare(args):
    rows = []
    args.case.mkdir()
    graph()
    for speaker in VOICES if args.fresh else SPEAKERS:
        with np.load(args.traces / f"{speaker}.npz", allow_pickle=False) as data:
            lines = json.loads(str(data["metadata"]))
            if args.previous:
                check(not args.fresh, "Ранний прогон относится к набору настройки")
                compare_previous(args.previous, speaker, lines)
            expected = cases(args, speaker)
            for spec, line in zip(expected, lines, strict=True):
                check(all(line[k] == v for k, v in spec.items()), "Фраза изменилась")
                check(
                    line["text_sha256"] == sha256(spec["text"].encode()).hexdigest(),
                    "Изменён исходный текст",
                )
                check(
                    len(line["sha256"]) == 64
                    and len(bytes.fromhex(line["sha256"])) == 32,
                    "Нет контрольной суммы записи",
                )
                key = f"x{spec['id']}"
                scores = data.get(key, None)
                check(
                    (line["frames"] == 0)
                    if scores is None
                    else scores.shape == (line["frames"], 35),
                    "Ошибка размера",
                )
                raw = line["heard"]
                check(
                    line["complete"] or (not raw and scores is None), "Частичный ввод"
                )
                methods, spent_ms = propose(raw, scores)
                rows.append({**line, "methods": methods, "cpu_ms": spent_ms})
    write(args.case / "proposals.json", rows)


def totals(rows, method):
    n = correct = false = wrong = positives = negatives = 0
    for row in rows:
        answer = row["output"][method]
        target = row["target"]
        n += 1
        if target:
            positives += 1
            if answer == target:
                correct += 1
            elif answer is not None:
                wrong += 1
        else:
            negatives += 1
            if answer is not None:
                false += 1
    return {
        "all": n,
        "positive": positives,
        "correct": correct,
        "wrong": wrong,
        "missed": positives - correct - wrong,
        "negative": negatives,
        "false_positive": false,
        "rejected": negatives - false,
    }


def stats(samples):
    if not samples:
        return None
    return {
        k: round(float(np.percentile(samples, p)), 3)
        for k, p in (("p50", 50), ("p95", 95), ("max", 100))
    }


def results(rows, methods):
    by = {k: totals(rows, k) for k in methods}
    new = [
        x
        for x in rows
        if x["output"]["strict"] is None and x["output"]["agreement"] is not None
    ]
    errors = sum(1 for x in new if x["output"]["agreement"] != x["target"])
    check(
        all(
            x["output"]["strict"] == x["output"]["agreement"]
            for x in rows
            if x["output"]["strict"] is not None
        ),
        "Изменён уже разобранный ответ",
    )
    clocks = [
        x["cpu_ms"]
        for x in rows
        if (
            x["frames"]
            and 8 <= len(x["heard"]) <= 150
            and set(x["heard"].split()).intersection((*KEYS, *LABELS))
        )
    ]
    return {
        "metrics": by,
        "agreement_additional": len(new),
        "agreement_wrong_additional": errors,
        "client_added": sum(
            x["output"]["strict"] is None and x["output"]["client"] is not None
            for x in rows
        ),
        "client_bad_additions": sum(
            x["output"]["strict"] is None
            and x["output"]["client"] is not None
            and x["output"]["client"] != x["target"]
            for x in rows
        ),
        "client_held_correct": sum(
            x["target"] is not None
            and x["output"]["strict"] == x["target"]
            and x["output"]["client"] is None
            for x in rows
        ),
        "client_held_wrong": sum(
            x["output"]["strict"] is not None
            and x["output"]["strict"] != x["target"]
            and x["output"]["client"] is None
            for x in rows
        ),
        "enough_frames": sum(1 for x in rows if x["frames"]),
        "ctc_requested": len(clocks),
        "client_cpu_ms": stats([x["cpu_ms"] for x in rows]),
        "requested_cpu_ms": stats(clocks),
    }


def report(args):
    rows = read_json(args.case / "proposals.json")
    answers = read_json(args.case / "decisions.json")
    speakers = VOICES if args.fresh else SPEAKERS
    methods = list(METHODS)
    previous = {}
    if args.previous:
        previous = {
            (r["speaker"], r["id"]): r
            for r in read_json(args.previous / "decisions.json")
        }
        methods.append("strict_full")
    wanted = [s for v in speakers for s in cases(args, v)]
    check(len(rows) == len(answers) == len(wanted), "Неполный ответ")
    fingerprint = sha256()
    for x, z, s in zip(rows, answers, wanted, strict=True):
        check(
            all(x[k] == v for k, v in s.items())
            and all(z[k] == x[k] for k in ("id", "speaker", "sha256")),
            "Нарушено соответствие",
        )
        if previous:
            p = previous[z["speaker"], z["id"]]
            check(
                p["q7"] == z["strict"] and p["sha256"] == x["sha256"],
                "Отличается прежний разбор",
            )
            z["strict_full"] = p["base"]
        x["output"] = z
        check(
            all(math.isfinite(x[k]) and x[k] >= 0 for k in ("time_ms", "cpu_ms")),
            "Некорректное время",
        )
        fingerprint.update(bytes.fromhex(x["sha256"]))
    out = {
        "split": "neighbors"
        if args.neighbors
        else "new"
        if args.fresh
        else "development",
        "seed": args.seed,
        "sources": "Вымышленные задания, искусственная речь. Без микрофона. Строгий парсер Rust одинаков для всех вариантов.",
        "pcm_sha256_chain": fingerprint.hexdigest(),
        "parser": "src/deskwork/sheet/statement/receipt/row_voice.rs",
        "initial_filter": "d6416b6",
        "client_sha256": sha256(Path("shira/row_speech.py").read_bytes()).hexdigest(),
        "client_title_gap": 4,
        "cap_frames": 270,
        "limits": {"max_loss": 5.5, "min_digit_gap": 7, "min_field_gap": 7},
        "voice": {
            v: results([x for x in rows if x["speaker"] == v], methods)
            for v in speakers
        },
        "total": results(rows, methods),
    }
    write(args.output, out)
    print(json.dumps(out["total"], ensure_ascii=False, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("prepare", "report"))
    p.add_argument("case", type=Path)
    p.add_argument("--seed", type=int, required=True)
    suite = p.add_mutually_exclusive_group()
    suite.add_argument("--fresh", action="store_true")
    suite.add_argument("--neighbors", action="store_true")
    p.add_argument("--traces", type=Path)
    p.add_argument("--previous", type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.op == "prepare":
        check(args.traces is not None, "Нет исходных трасс")
        prepare(args)
    else:
        check(args.output is not None, "Нет пути к отчёту")
        report(args)


if __name__ == "__main__":
    main()
