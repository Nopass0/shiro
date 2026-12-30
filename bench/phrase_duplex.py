"""Replay fixed local prompts through the same activity and ASR segmentation as live chat."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from time import perf_counter_ns
import wave
import numpy as np
from scipy.signal import resample_poly
from bench.phrase_lead import words, lev
from bench.phrase_sessions import evaluate
from shira.hearing import Listener
from shira.duplex import Front, Decoder, BLOCK
from shira.phrase_input import Composer
from shira.semantic import Meaning


def main():
    p = argparse.ArgumentParser()
    p.add_argument("audio", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--lead", type=int, default=30, help="number of silent 32 ms host packets"
    )
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    a = p.parse_args()
    from bench.phrase_assets import verify

    manifest = verify(a.base, a.audio)
    labels = json.loads((a.audio / "input.json").read_text(encoding="utf8"))
    observed = []
    pending = []

    def inert(*_):
        pass

    front = Front(a.base, Path("models"), observed.append, pending.append, inert)
    net = Listener(a.base, threads=1, with_events=False)
    decoder = Decoder(net, observed.append)
    traces = []
    heard = []
    for i, row in enumerate(labels):
        with wave.open(str(a.audio / f"{i:03}.wav"), "rb") as f:
            assert f.getnchannels() == 1 and f.getframerate() == 24000
            s = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2")
        x = (
            np.rint(resample_poly(s.astype("f"), 2, 3))
            .clip(-32768, 32767)
            .astype("<i2")
        )
        x = np.pad(x, (BLOCK * a.lead, (-len(x)) % BLOCK + BLOCK * 32))
        observed.clear()
        pending.clear()
        front.reset()
        costs = []
        for v in x.reshape(-1, BLOCK):
            t = perf_counter_ns()
            front.packet(v)
            costs.append((perf_counter_ns() - t) / 1000)
        front.end()
        t = perf_counter_ns()
        for job in pending:
            decoder.consume(job)
        elapsed = (perf_counter_ns() - t) / 1000000
        segments = [m["text"] for m in observed if m["event"] == "heard"]
        events = [
            m["event"]
            for m in observed
            if m["event"] not in ("partial", "prevoice", "preview")
        ]
        one = (
            segments[0]
            if len(segments) == 1
            and not any(k in events for k in ("incomplete", "stop"))
            else "-"
        )
        core, source = row["original"].rsplit("\t", 1)
        heard.append(core + "\t" + one)
        left, right = words(source), words(one)
        onset = [v.get("frame") for v in observed if v["event"] == "voicing"]
        stats = dict(
            index=i,
            text=one,
            segments=segments,
            detected=[k - a.lead for k in onset],
            p95_front_us=round(float(np.percentile(costs, 95)), 2),
            asr_total_ms=round(elapsed, 2),
            events=events,
            edits=lev(left, right),
            words=len(left),
            first=int(left[:1] == right[:1]),
            last=int(left[-1:] == right[-1:]),
        )
        traces.append(stats)
        print(i, one, flush=True)
    path = a.audio / f"duplex-{a.lead}.tsv"
    path.write_text("\n".join(heard) + "\n", encoding="utf8")
    evaluation = evaluate(
        Composer.open(Path("models"), Meaning(a.base)), False, path=path
    )
    report = dict(
        assets=manifest,
        lead_packets=a.lead,
        n=len(traces),
        totals={
            k: sum(v[k] for v in traces) for k in ("words", "edits", "first", "last")
        },
        scores=evaluation,
        traces=traces,
    )
    print(report["totals"])
    a.out.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
