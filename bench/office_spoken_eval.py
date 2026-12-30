"""Диктовка, распознавание и структура команды на новых фразах, без выполнения."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from bench import office_spoken_cases as cases
from bench.office_request_audio import BASE
from bench.office_request_turns import chunks
from shira.hearing import Listener
from shira.office_request import Clarify, load, normal, plan

KEYS = ("fields", "inspect", "document", "mail", "condition")
MODES = ("neutral", "focused", "calm", "playful")
ID = "44069a7bec1383d13f0e3549b41d104f5b9a0f48f3d1a4f0a5e70b922e5196a5"


def record(index, row):
    fields, flags, condition, text = row
    goal = None
    if fields:
        goal = dict(
            zip(
                KEYS,
                [
                    fields,
                    *(c == "1" for c in flags),
                    dict(zip(("field", "relation", "value"), condition))
                    if condition
                    else None,
                ],
                strict=True,
            )
        )
    return {
        "text": "Учебная почта. " + text,
        "seed": 620244 + index,
        "mode": MODES[index % 4],
        "expected": goal,
    }


def requests(split):
    if split in ("session", "limits"):
        from bench.office_followthrough_cases import SESSIONS
        from bench.office_limit_cases import LIMITS

        values, start = (SESSIONS, 52000) if split == "session" else (LIMITS, 61000)

        rows = []
        for i, (bits, condition, text) in enumerate(values):
            flags = "".join("1" if bits & n else "0" for n in (8, 32, 16))
            rows.append(record(start + i, (bits & 7, flags, condition, text)))
        return rows
    if split in ("check", "blind"):
        from bench.office_unbound_cases import BLIND, CHECK

        group, offset = (CHECK, 26000) if split == "check" else (BLIND, 34000)
        rows = []
        for i, (bits, text) in enumerate(group):
            flags = "".join("1" if bits & n else "0" for n in (8, 32, 16))
            rows.append(record(offset + i, (bits & 7, flags, None, text)))
        return rows
    if split not in ("dev", "held"):
        raise ValueError("Неизвестная выборка")
    group, offset = (cases.DEV, 0) if split == "dev" else (cases.HELD, 8000)
    return [record(offset + i, row) for i, row in enumerate(group)]


def speech(base, split, output, cache):
    from scipy.signal import resample_poly

    from shira.mel_sampler import DesktopVoice

    ear = Listener(base, threads=1, with_events=False)
    reuse = cache is not None and cache.exists()
    if cache is not None and not reuse:
        cache.mkdir(exist_ok=False)
    speaker = DesktopVoice(base, threads=1) if not reuse else None
    if speaker is not None and speaker.identity != ID:
        raise ValueError("Ожидался cl15")
    with output.open("x", encoding="utf-8") as stream:
        for i, rec in enumerate(requests(split)):
            name = f"{rec['seed']:06}.pcm"
            if reuse:
                raw = np.fromfile(cache / name, "<i2")
                synth = None
            else:
                start = time.process_time_ns()
                audio = np.concatenate(
                    list(
                        speaker.stream(rec["text"], mode=rec["mode"], seed=rec["seed"])
                    )
                )
                raw = (
                    np.rint(resample_poly(audio.astype(np.float32), 2, 3))
                    .clip(-32768, 32767)
                    .astype("<i2")
                )
                synth = round((time.process_time_ns() - start) * 1.0e-6, 1)
                if cache is not None:
                    with (cache / name).open("xb") as f:
                        f.write(raw.tobytes())
            head, ms = chunks(base, ear, raw)
            events = [(e["event"], e["offset_ms"], e.get("text")) for e in head]
            heard = " ".join(t for k, _, t in events if k == "heard")
            ok = (
                sum(k == "voicing" for k, _, _ in events)
                == sum(k == "heard" for k, _, _ in events)
                > 0
            )
            data = {
                **rec,
                "sha256": hashlib.sha256(raw.tobytes()).hexdigest(),
                "pcm_samples": len(raw),
                "heard": heard,
                "turns": events,
                "completed": ok,
                "voice_cpu_ms": synth,
                "decode_cpu_ms": ms,
            }
            print(json.dumps(data, ensure_ascii=False), file=stream, flush=True)
            print(split, i + 1, ok, heard, flush=True)


def prediction(text, weights):
    if not normal(text).startswith("учебная почта ") and not text.startswith(
        "Учебная почта."
    ):
        return None
    try:
        goal = plan(text, BASE, weights)
    except Clarify:
        return None
    return {k: goal[k] for k in KEYS}


def metric(expected, proposal):
    if proposal == expected:
        return "exact" if expected else "rejected"
    if not expected:
        return "false_plan"
    return "wrong" if proposal else "clarified"


def evaluate(path, split):
    rows = [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines()]
    inputs = requests(split)
    weights = load("models")
    counts = {}
    for i, (ref, sample) in enumerate(zip(inputs, rows, strict=True)):
        if not all(sample[k] == v for k, v in ref.items()):
            raise ValueError("Изменились контрольные команды")
        for route in ("text", "heard"):
            expected = ref["expected"]
            proposal = (
                prediction(sample[route], weights)
                if sample["completed"] or route == "text"
                else None
            )
            result = metric(expected, proposal)
            counts.setdefault(route, {}).setdefault(result, 0)
            counts[route][result] += 1
            sample[route + "_goal"] = proposal
            sample[route + "_result"] = result
            if result in ("wrong", "clarified", "false_plan"):
                print(split, route, i + 1, result, sample[route], proposal)
    listing = Path(cases.__file__)
    if split in ("check", "blind"):
        listing = listing.with_name("office_unbound_cases.py")
    elif split == "session":
        listing = listing.with_name("office_followthrough_cases.py")
    elif split == "limits":
        listing = listing.with_name("office_limit_cases.py")
    return {
        "split": split,
        "acoustic": ID,
        "cases_sha256": hashlib.sha256(listing.read_bytes()).hexdigest(),
        "evaluation": "Authored closed UI goals. Offline serial Front + Decoder. Joined final transcripts. No application launch.",
        "counts": counts,
        "cases": rows,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "split", choices=["dev", "held", "check", "blind", "session", "limits"]
    )
    p.add_argument("source", type=Path)
    p.add_argument("--base", type=Path)
    p.add_argument("--cache", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.base:
        speech(args.base, args.split, args.source, args.cache)
    if args.out:
        result = evaluate(args.source, args.split)
        print(result["counts"])
        with args.out.open("x", encoding="utf8") as out:
            json.dump(result, out, ensure_ascii=False, indent=2)
            print(file=out)


if __name__ == "__main__":
    main()
