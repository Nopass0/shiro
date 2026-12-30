"""Measure whether alternatives from streaming ASR recover read-only help topics.

Fit on two synthetic voices, guide examples and additional distractors. Tune a single rejection
threshold on withheld prompts and unrelated speech. Keep the standard help
route when it already knows the answer. The raw transcript stays unchanged.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from bench.windows_help_fit import BASE, fit, predict
from shira.help_acoustic import FILE, TABLE, Acoustic, Lexicon, reliable, supports
from shira.reply_match import matrix, normalize
from shira.semantic import Meaning
from shira.windows_help import Help, checksum


def records(folder):
    manifest = json.loads((folder / "count.json").read_text("utf8"))
    for i in range(manifest["total"]):
        with np.load(folder / f"{i:04d}.npz", allow_pickle=False) as z:
            if str(z["graph"]) != manifest["graph"]:
                raise ValueError("inconsistent acoustic graph")
            yield i, str(z["key"]), str(z["raw"]), z["rows"]


def other(folder, speaker):
    for path in sorted(folder.glob(f"{speaker}-*.npz")):
        with np.load(path, allow_pickle=False) as z:
            yield -1, "", str(z["baseline"]), z["rows"]


def train(root, letters, extra):
    lex = Lexicon()
    data = []
    for speaker in ("dmitri", "denis"):
        for idx, key, raw, rows in list(records(root / "train" / speaker)) + list(
            other(letters / "questions", speaker)
        ):
            if key and key != lex.keys[idx // 4]:
                raise ValueError("bad training order")
            for skip in (None, idx) if key else (None,):
                for k, x in lex.candidates(raw, rows, omit=skip):
                    data.append((x, key == k))
    for split, speaker in (p.split("/") for p in extra):
        if split not in ("varied", "traps"):
            raise ValueError("only approved training prompts")
        for _, key, raw, rows in records(root / split / speaker):
            for k, x in lex.candidates(raw, rows):
                data.append((x, key == k))
    x, y = zip(*data, strict=True)
    return fit(np.stack(x), np.array(y), seed=1805, steps=280)


def raw_results(rows, model, typed, encoder):
    inputs = [normalize(raw) or "пусто" for _, _, raw, _ in rows]
    vectors = matrix(inputs, encoder)
    items = []
    for (_, key, raw, sound), v in zip(rows, vectors, strict=True):
        standard = predict(typed, raw, v, "learned", typed.cut) if raw else ""
        start = time.perf_counter()
        scores = model.score(model.lex.candidates(raw, sound))
        elapsed = 1000 * (time.perf_counter() - start)
        guess = ""
        peak = -1e3
        gap = -1e3
        if scores:
            peak, guess = scores[0]
            gap = peak - scores[1][0]
            if not supports(model.lex.cards[model.lex.keys.index(guess)], raw):
                guess = ""
        items.append(
            {
                "key": key,
                "raw": raw,
                "base": standard,
                "guess": guess,
                "peak": peak,
                "gap": gap,
                "ms": elapsed,
            }
        )
    return items


def metrics(items, cut):
    d = {
        "n": len(items),
        "known": 0,
        "unknown": 0,
        "correct": 0,
        "missed": 0,
        "wrong": 0,
        "false": 0,
        "extra_correct": 0,
        "extra_wrong": 0,
    }
    for row in items:
        key = row["key"]
        d["known" if key else "unknown"] += 1
        chosen = row["base"]
        if not chosen and reliable(row["peak"], row["gap"], cut):
            chosen = row["guess"]
            if chosen:
                d["extra_correct" if chosen == key else "extra_wrong"] += 1
        if chosen:
            d["correct" if chosen == key else ("wrong" if key else "false")] += 1
        elif key:
            d["missed"] += 1
    return d


def tune(dev):
    choices = []
    for threshold in np.arange(-0.5, 8.01, 0.25):
        m = metrics(dev, threshold)
        if not m["extra_wrong"]:
            choices.append((m["extra_correct"], float(threshold)))
    if not choices:
        raise RuntimeError("no safe threshold on development")
    return max(choices)[1]


def main(args):
    root = args.data
    folder = args.out
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / FILE
    report = {}

    def save(params, cut):
        np.savez(
            path,
            cut=cut,
            digest=checksum(TABLE),
            **{f"w{i}": x for i, x in enumerate(params)},
        )

    if args.train:
        params, report["training"] = train(root, args.letters, args.extra)
        save(params, 0.0)
    typed = Help(Path("models"))
    model = Acoustic(path)
    encoder = Meaning(BASE)
    for pair in args.cases:
        split, speaker = pair.split("/")
        if split == "out":
            rows = list(other(args.letters / "controls", speaker))
        else:
            rows = list(records(root / split / speaker))
        if args.train and pair == "dev/dmitri":
            rows.extend(other(args.letters / "controls", "dmitri"))
        raw = raw_results(rows, model, typed, encoder)
        if args.train and pair == "dev/dmitri":
            save(params, args.cut if args.cut is not None else tune(raw))
            model = Acoustic(path)
        timing = [r["ms"] for r in raw if r["guess"]]
        table = {
            "raw": metrics(raw, 999.0),
            "extended": metrics(raw, model.cut),
            "count": len(timing),
            "p50_p95_ms": np.round(np.percentile(timing, [50, 95]), 3).tolist()
            if timing
            else [],
        }
        report[pair] = table
        print(pair, model.cut, table, flush=True)
        (folder / (pair.replace("/", "-") + ".json")).write_text(
            json.dumps(raw, ensure_ascii=False, indent=1) + "\n", "utf8"
        )
    report["threshold"] = model.cut
    (folder / args.report).write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", "utf8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("runs/help/voice"))
    p.add_argument("--out", type=Path, default=Path("runs/help/acoustic"))
    p.add_argument("--letters", type=Path, default=Path("runs/letters"))
    p.add_argument("--train", action="store_true")
    p.add_argument("--extra", action="append", default=[])
    p.add_argument(
        "--cut",
        type=float,
        help="fixed output threshold after calibration. Only when fitting.",
    )
    p.add_argument("--report", default="summary.json")
    p.add_argument("cases", nargs="+")
    args = p.parse_args()
    if args.cut is not None and not args.train:
        p.error("a reported evaluation cannot change the published weights")
    if args.train and args.cases[0] != "dev/dmitri":
        p.error("training requires dev/dmitri as the first case")
    main(args)
