"""Summaries by conversation, excluding exact normalized train overlaps as groups."""

from __future__ import annotations
import argparse
from collections import Counter
from pathlib import Path
import json
import numpy as np

from .fact_playback import summarize
from .smalltalk_eval import stats


def read(path):
    return json.loads(path.read_bytes())


def rows(groups, edges, policy):
    result = {}
    for key, q in groups.items():
        result[key] = {}
        for g in q["details"]:
            name = (g["name"], g["id"])
            if name in edges:
                continue
            y = [t["result"][policy] for t in g["turns"] if t["expected"][0] != "skip"]
            if y:
                result[key][name] = y
    assert all(k.keys() == next(iter(result.values())).keys() for k in result.values())
    return result


def compare(samples, base, next_key):
    keys = list(samples[base])
    x = np.array(
        [
            [
                len(samples[base][k]),
                sum(t == "ok" for t in samples[base][k]),
                sum(t == "ok" for t in samples[next_key][k]),
            ]
            for k in keys
        ],
        dtype=int,
    )

    def metric(a):
        exact = a[:, 1:] == a[:, :1]
        rng = np.random.default_rng(7114)
        idx = rng.integers(len(a), size=(10000, len(a)))
        delta = (exact[idx, 1].astype(float) - exact[idx, 0].astype(float)).mean(1)
        diff = a[:, 2] - a[:, 1]
        turns = diff[idx].sum(1) / a[idx, 0].sum(1)
        return dict(
            perfect_switches=[
                int(np.sum(~exact[:, 0] & exact[:, 1])),
                int(np.sum(exact[:, 0] & ~exact[:, 1])),
            ],
            conversations=int(len(a)),
            turns=int(a[:, 0].sum()),
            exact_delta_95=np.percentile(delta, [2.5, 97.5]).round(4).tolist(),
            turn_delta_95=np.percentile(turns, [2.5, 97.5]).round(4).tolist(),
        )

    return metric(x)


def next_set(root):
    candidates = {
        k: read(root / f"next{i}.json")
        for i, k in enumerate(("v1", "context", "without_topic_input"), 1)
    }
    excluded = {(n, i) for q in candidates.values() for n, i, _, _ in q["duplicates"]}
    assert len({tuple(q["sha"].values()) for q in candidates.values()}) == 1
    result = {
        "drop_whole_dialogues": sorted(excluded),
        "files": candidates["context"]["sha"],
        "versions": {},
    }
    eligible = rows(candidates, excluded, "system")
    for name, q in candidates.items():
        data = eligible[name]
        result["versions"][name] = {
            **{
                k: q[k]
                for k in [
                    "weights",
                    "table",
                    "compare_sha",
                    "counts",
                    "exact_sequences",
                    "sources",
                    "phase",
                    "time",
                    "net",
                    "duplicates",
                ]
            },
            "graph": q.get("scene_graph"),
            "no_train_matches": dict(
                totals=Counter(x for group in data.values() for x in group),
                trials=len(data),
                exact=sum(all(x == "ok" for x in g) for g in data.values()),
            ),
        }
    result["paired"] = {
        k: compare(eligible, k, "context") for k in ["v1", "without_topic_input"]
    }
    result["audit"] = [
        dict(
            source=g["name"],
            line=g["id"],
            excluded=(g["name"], g["id"]) in excluded,
            rows=[
                dict(
                    prompt=t["expected"][2],
                    expected=t["expected"][:2],
                    found=[t["answer"]["topic"], t["answer"]["move"]],
                    status=t["answer"]["status"],
                    origin=t["answer"]["source"],
                    result=t["result"]["system"],
                    output=t["answer"]["text"],
                )
                for t in g["turns"]
            ],
        )
        for g in candidates["context"]["details"]
    ]
    return result


def fit(root):
    data = {}
    for key in ("s1", "adam", "s2", "s3"):
        d = read(root / key / "training.json")
        d["history"] = [
            dict(
                epoch=i + 1,
                step=v["step"],
                loss=v["loss"],
                score=v["score"],
                seconds=v["seconds"],
            )
            for i, v in enumerate(d["history"])
        ]
        data[key] = d
    return data


def audio(folders):
    measurements = []
    for root in folders:
        for q in sorted(root.glob("voice*/")):
            v = summarize(q)
            measurements.append(v)
    if (
        len(measurements) != 6
        or len({(row["voice"], row["scenario"]) for row in measurements}) != 6
    ):
        raise ValueError("expected three cases in both voice folders")
    turns = [t for r in measurements for t in r["turns"]]
    return {
        "trials": len(measurements),
        "passed": sum(v["verified_session"] for v in measurements),
        "mic_to_pause": stats(
            [
                v["hold_after_user_ms"]
                for v in measurements
                if v.get("hold_after_user_ms") is not None
            ]
        ),
        "speech_end_to_first_playout": stats(
            [
                v["last_voice_to_sound"]
                for v in turns
                if v.get("last_voice_to_sound") is not None
            ]
        ),
        "peak_mib_max": round(
            max(v["process"]["peak_by_counter"]["rss_sum"] for v in measurements)
            / 2**20,
            2,
        ),
        "recordings": measurements,
    }


def write(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=1, allow_nan=False) + "\n", "utf8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--measure", type=Path, nargs=2)
    p.add_argument("--version", default="ac4bd26")
    p.add_argument("--out", type=Path, default=Path("reports"))
    a = p.parse_args()
    if a.measure:
        write(a.out / f"win_dialogue_{a.version}.json", audio(a.measure))
    else:
        write(a.out / "dialogue_fit.json", fit(a.root))
        write(a.out / "dialogue_next.json", next_set(a.root))
