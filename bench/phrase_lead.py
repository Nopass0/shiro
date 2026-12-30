"""Separate ASR boundary effects from interpretation and correction quality."""

from pathlib import Path
import wave
import argparse
import json
import re
from collections import Counter
import numpy as np
from scipy.signal import resample_poly
from shira.hearing import Listener
from shira.semantic import Meaning
from shira.phrase_input import Composer
from bench.phrase_sessions import evaluate


def words(s):
    return re.findall("[а-я]+", s.casefold().replace("ё", "е"))


def lev(a, b):
    line = list(range(len(b) + 1))
    for i, x in enumerate(a):
        nextline = [i + 1]
        for j, y in enumerate(b):
            nextline.append(min(line[j + 1] + 1, nextline[-1] + 1, line[j] + (x != y)))
        line = nextline
    return line[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cache", type=Path)
    ap.add_argument("--base", type=Path, default=Path(".local/models"))
    ap.add_argument("--reuse", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--all", nargs="+", type=int, default=[0, 96, 192, 288, 384, 480])
    a = ap.parse_args()
    path = a.cache
    from bench.phrase_assets import verify

    verify(a.base, path)
    info = json.loads((path / "input.json").read_text(encoding="utf8"))
    traces = [x["original"].split("\t") for x in info]
    net = Listener(a.base, threads=1, with_events=False)
    model = Composer.open(Path("models"), Meaning(a.base))
    result = {}
    for ms in a.all:
        target = path / f"heard-{ms}.tsv"
        content = []
        if a.reuse:
            transcript = [
                r.rsplit("\t", 1)[1]
                for r in target.read_text(encoding="utf8").splitlines()
            ]
        count = Counter()
        for i, (sid, act, fields, s) in enumerate(traces):
            if a.reuse:
                heard = transcript[i]
            else:
                with wave.open(str(path / f"{i:03}.wav"), "rb") as f:
                    x = np.frombuffer(f.readframes(f.getnframes()), "<i2")
                pcm = (
                    np.rint(resample_poly(x.astype("f"), 2, 3))
                    .clip(-32768, 32767)
                    .astype("<i2")
                )
                heard = net.transcribe(np.pad(pcm, (16 * ms, 0))) or "-"
            content.append("\t".join([sid, act, fields, heard]))
            ref = words(s)
            hyp = words(heard)
            count["edits"] += lev(ref, hyp)
            count["words"] += len(ref)
            count["first"] += int(ref[:1] == hyp[:1])
            count["last"] += int(ref[-1:] == hyp[-1:])
            count["all"] += int(ref == hyp)
            count["n"] += 1
        if not a.reuse:
            target.write_text("\n".join(content) + "\n", encoding="utf8")
        scores = evaluate(model, False, path=target)
        print(ms, dict(count), flush=True)
        result[str(ms)] = {
            "words": dict(count),
            "session": {k: v for k, v in scores.items() if k != "errors"},
        }
        a.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
