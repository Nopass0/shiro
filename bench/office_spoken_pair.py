"""Парная проверка двух версий планировщика по одним и тем же сигналам и T-One."""

import argparse
import hashlib
import json
from pathlib import Path

from bench.office_spoken_eval import requests


def score(values, baseline, ref):
    same = (
        "text",
        "expected",
        "mode",
        "seed",
        "sha256",
        "pcm_samples",
        "heard",
        "completed",
    )
    for before, after in zip(baseline["cases"], values["cases"], strict=True):
        if not all(before[k] == after[k] for k in same):
            raise ValueError("Пара не соответствует одной записи")
    expected = requests(values["split"])
    changed = []
    pcm = []
    timing = 0.0
    for i, (old, new, source, args) in enumerate(
        zip(baseline["cases"], values["cases"], ref["cases"], expected, strict=True), 1
    ):
        if (
            not all(new[k] == args[k] for k in args)
            or new["sha256"] != source["sha256"]
        ):
            raise ValueError("Разные команды или аудиосигналы")
        pcm.append(bytes.fromhex(new["sha256"]))
        timing += new["decode_cpu_ms"]
        for key in ("heard", "text"):
            if new[key + "_goal"] != old[key + "_goal"]:
                changed.append(
                    {
                        "index": i,
                        "input": key,
                        "before": old[key + "_result"],
                        "after": new[key + "_result"],
                    }
                )
    audio_ms = sum(row["pcm_samples"] for row in values["cases"]) / 16
    return {
        "pcm_list_sha256": hashlib.sha256(b"".join(pcm)).hexdigest(),
        "count": len(pcm),
        "same_transcript": sum(
            x["heard"] == y["heard"]
            for x, y in zip(values["cases"], ref["cases"], strict=True)
        ),
        "same_prediction": sum(
            x["heard_goal"] == y["heard_goal"]
            for x, y in zip(values["cases"], ref["cases"], strict=True)
        ),
        "audio_ms": audio_ms,
        "cpu_ms": round(timing, 2),
        "rtf": round(timing / audio_ms, 5),
        "before": baseline["counts"],
        "after": values["counts"],
        "changed": changed,
    }


def compact(summary):
    return [
        dict(
            index=i,
            **{
                k: v[k]
                for k in (
                    "seed",
                    "mode",
                    "text",
                    "heard",
                    "expected",
                    "sha256",
                    "completed",
                    "text_result",
                    "heard_result",
                    "heard_goal",
                )
            },
        )
        for i, v in enumerate(summary["cases"], 1)
    ]


def run(root, filename, model_dirs):
    result = {
        "scope": "Synthetic 16 kHz mono commands. Front + Decoder on the same PCM for all recognition graphs. No live microphone, UI or execution. Inputs authored in ebc009f before evaluation. RTF is process CPU time per audio second, excludes loading and synthesis, includes silence padding.",
        "baseline": "ebc009f",
        "candidate": "ffcc717",
        "synthetic_voice_commit": "c79f8de",
        "graphs": {},
    }
    for split in ("dev", "held"):
        report = {}
        result[split] = report
        for j, (label, folder) in enumerate(
            zip(("original", "q7", "q8"), model_dirs, strict=True)
        ):
            with (folder / "tone.onnx").open("rb") as f:
                result["graphs"][label] = hashlib.file_digest(f, "sha256").hexdigest()
            before, after = [
                json.loads(
                    (
                        root
                        / filename.format(
                            name=("cl15", "q7", "q8")[j], split=split, version=v
                        )
                    ).read_bytes()
                )
                for v in ("old", "new")
            ]
            if not j:
                ref = after
                result["voice_id"] = after["acoustic"]
                result["cases_sha256"] = after["cases_sha256"]
                report["reference"] = compact(ref)
            values = score(after, before, ref)
            if j:
                values["transcript_changes"] = [
                    {"index": i, "heard": v["heard"]}
                    for i, (v, x) in enumerate(
                        zip(after["cases"], ref["cases"], strict=True), 1
                    )
                    if v["heard"] != x["heard"]
                ]
            report[label] = values
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    p.add_argument("--pattern", default="res1-{split}-{name}-{version}.json")
    p.add_argument("--graphs", type=Path, nargs=3, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    report = run(args.results, args.pattern, args.graphs)
    with args.out.open("x", encoding="utf8") as stream:
        print(json.dumps(report, ensure_ascii=False, indent=2), file=stream)


if __name__ == "__main__":
    main()
