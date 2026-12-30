"""Development and held-out testing of a local stop template experiment."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from bench.brake_packets import SilentSpot, render
from bench.preview_rows import PACKET
from shira.brake_memory import LENGTH, Memory, enroll, speech_band
from shira.duplex import Front


def samples(root):
    for r in json.loads((root / "index.json").read_text(encoding="utf-8")):
        x = np.load(root / r["name"], allow_pickle=False)
        if (
            sha256(x.tobytes()).hexdigest() != r["sha256"]
            or x.dtype != np.dtype("<i2")
            or x.ndim != 1
        ):
            raise ValueError("Changed audio")
        yield r, x


def reference(root, person):
    items = []
    for part in ("reference", "distractors"):
        for r, x in samples(root / person / part):
            if r["overlap"]:
                raise ValueError("Leaked reference")
            try:
                a = enroll(x)
            except ValueError:
                if r["label"]:
                    raise
                continue
            items.append((r["label"], a))
    return Memory(items)


def calls(a, who):
    pipe = Front(a.base, a.models, lambda *_: None, lambda *_: None, lambda *_: None)
    pipe.preview = pipe.gain = None
    pipe.spot = SilentSpot()
    result = []
    for row, x in samples(a.reference / who / "call"):
        test = np.pad(x, (5120, 8192 + (-len(x)) % PACKET))
        feat, gate, start = render(pipe, test, None)
        k = row["label"]
        result.append(
            (["other", "call_stop", "call_stoy"][k], k > 0, -1, feat, gate, start)
        )
    return result


def clips(data, who, excluded):
    with np.load(data, allow_pickle=False) as file:
        rows = {k: file[k] for k in file}
    items = []
    cursor = 0
    for i, n in enumerate(rows["n"]):
        sl = slice(cursor, cursor + n)
        cursor += n
        kind = str(rows["kind"][i])
        if i in excluded or (kind.startswith("tts") and rows["group"][i] != who):
            continue
        items.append(
            (
                kind,
                bool(rows["target"][i]),
                int(rows["first"][i]),
                rows["x"][sl],
                rows["speech"][sl],
                rows["reset"][sl],
            )
        )
    return items


def score(memory, items):
    # Vectorize the same streaming comparison over a file. Each window
    # ends at the current 16 ms half-packet and cannot see the sequel.
    out = []
    for kind, target, first, data, speech, reset in items:
        y = speech_band(data.astype("f"))
        spans = np.flatnonzero(reset)
        z = []
        for start, stop in zip(spans, [*spans[1:], len(data)], strict=True):
            x = y[2 * start : 2 * stop]
            prefix = np.zeros((LENGTH - 1, x.shape[1]), "f")
            prefix[:, -1] = -12.0
            v = np.concatenate((prefix, x))
            windows = np.lib.stride_tricks.sliding_window_view(
                v, LENGTH, axis=0
            ).transpose(0, 2, 1)
            f = memory.match(np.ascontiguousarray(windows))
            best = np.stack(
                [np.max(f[:, memory.labels == k], axis=1) for k in (1, 2, 0)], axis=1
            )
            z.append(best)
        out.append((kind, target, first, speech, np.concatenate(z)))
    return out


def traces(rows, strength=0.0):
    sizes = [len(row[-2]) for row in rows]
    final = np.full((len(sizes), max(sizes)), -1.0, dtype="f")
    for i, (_, _, _, speech, z) in enumerate(rows):
        pos = z[:, :2].max(1)
        val = pos - strength * np.maximum(0.0, z[:, 2] - 0.48)
        final[i, : len(speech)] = np.where(
            (speech > 0) & (speech <= 86), val.reshape(-1, 2).max(1), -1
        )
    return final


def stats(rows, z, hold, cut=None, slack=0.02):
    for _ in range(hold - 1):
        z = np.minimum(z, np.pad(z[:, :-1], ((0, 0), (1, 0)), constant_values=-1))
    kinds, good, first = (np.asarray([q[i] for q in rows]) for i in range(3))
    if cut is None:
        cut = round(float(z[~good].max()) + slack, 5)
    hit = z >= cut
    has = hit.any(axis=1)
    when = (hit.argmax(1) + 1) * 32 - first / 16
    known = has & good & (first >= 0)

    def one(selected):
        lag = when[selected & known]
        return {
            "hits": int(sum(selected & has & good)),
            "pos": int(sum(selected & good)),
            "false": int(sum(selected & has & ~good)),
            "neg": int(sum(selected & ~good)),
            "p50": round(float(np.median(lag)), 1) if len(lag) else None,
            "p95": round(float(np.percentile(lag, 95)), 1) if len(lag) else None,
            "too_early": int(sum(lag < 96)),
        }

    return {
        "cut": float(cut),
        "hold": hold,
        **one(np.ones(len(rows), bool)),
        "groups": {str(k): one(kinds == k) for k in sorted(set(kinds))},
    }


def pick(rows):
    trials = []
    for ratio in (0.0, 0.25, 0.5, 0.75, 1.0):
        z = traces(rows, ratio)
        for hold in (1, 2, 3):
            item = stats(rows, z, hold)
            item["ratio"] = ratio
            trials.append(item)
    key = lambda q: (
        q["too_early"] + q["false"],
        -q["hits"],
        q["p50"] or 999,
        q["ratio"],
        q["hold"],
    )
    return sorted(trials, key=key)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("packets", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--selection", type=Path)
    p.add_argument("--base", type=Path, default=Path("runs/phrases/winbase"))
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--extra", nargs="+", default=[])
    a = p.parse_args()
    taken = set()
    result = {}
    if a.selection:
        part = "test"
        policy = json.loads(a.selection.read_text(encoding="utf8"))["winner"]
        result.update(
            selection=sha256(a.selection.read_bytes()).hexdigest(), winner=policy
        )
        group = ["denis"]
    else:
        part = "dev"
        group = ["natasha", "dmitri"]
    for k in ["train", "dev"] if a.selection else ["train"]:
        taken.update(r["sha256"] for r, x in samples(a.root / k))
    bad = {i for i, (r, x) in enumerate(samples(a.root / part)) if r["sha256"] in taken}
    result["excluded"] = sorted(bad)
    rows = []
    for who in group:
        m = reference(a.reference, who)
        data = clips(a.packets / (part + ".npz"), who, bad) + calls(a, who)
        print(who, len(data), len(m.labels), flush=True)
        rows.extend(score(m, data))
    if a.selection:
        for name in a.extra:
            if name not in ("golos", "validation", "gtts"):
                raise ValueError(name)
            rows.extend(score(m, clips(a.packets / (name + ".npz"), who, set())))
        z = traces(rows, policy["ratio"])
        result["actual"] = stats(rows, z, policy["hold"], policy["cut"])
    else:
        options = pick(rows)
        result["winner"] = {k: options[0][k] for k in ("ratio", "hold", "cut")}
        result["actual"] = options[0]
        result["trials"] = [
            {k: v for k, v in item.items() if k != "groups"} for item in options
        ]
    a.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        result["winner"], {k: v for k, v in result["actual"].items() if k != "groups"}
    )


if __name__ == "__main__":
    main()
