"""Play local Russian TTS through T-One, then replay the transcripts. No microphone."""

import argparse
import json
import time
import wave
from pathlib import Path
from scipy.signal import resample_poly
import numpy as np
from bench.phrase_sessions import evaluate
from shira.hearing import Listener
from shira.mel_sampler import DesktopVoice
from shira.semantic import Meaning
from shira.phrase_input import Composer


def save(path, x, rate=24000):
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, rate, 0, "NONE", ""))
        f.writeframes(np.asarray(x, dtype="<i2").tobytes())


def readback(x, listener):
    pcm = np.rint(resample_poly(x.astype("f"), 2, 3)).clip(-32768, 32767).astype("<i2")
    return listener.transcribe(pcm)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--set", type=Path, default=Path("data/phrase_oral.tsv"))
    p.add_argument("--out", type=Path)
    p.add_argument("--reuse", action="store_true")
    p.add_argument("--verbose", action="store_true")
    a = p.parse_args()
    path = a.cache
    path.mkdir(parents=True, exist_ok=True)
    from bench.phrase_assets import verify

    manifest = verify(a.base, path, create=not a.reuse)
    trace = path / "input.json"
    if not a.reuse:
        voice = DesktopVoice(a.base, threads=1, turn_pauses=True)
        asr = Listener(a.base, threads=1, with_events=False)
        list(voice.stream("Я на месте. Уже можно начинать."))
        info = []
        source = a.set.read_text(encoding="utf-8").strip().splitlines()
        for i, row in enumerate(source):
            sid, act, expected, q = row.split("\t", 3)
            ts = time.perf_counter()
            blocks = []
            for samples in voice.stream(
                q, style="neutral", rate=1.0, expression={}, seed=None
            ):
                if not blocks:
                    first = 1000 * (time.perf_counter() - ts)
                blocks.append(samples)
            x = np.concatenate(blocks)
            done = time.perf_counter()
            save(path / f"{i:03}.wav", x)
            heard = readback(x, asr)
            end = time.perf_counter()
            print(i, heard, flush=True)
            info.append(
                dict(
                    original=row,
                    heard=heard,
                    tts_first_ms=round(first, 2),
                    tts_total_ms=round(1000 * (done - ts), 2),
                    asr_ms=round((end - done) * 1000, 2),
                    samples=len(x),
                )
            )
        trace.write_text(
            json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    info = json.loads(trace.read_text(encoding="utf8"))
    if [x["original"] for x in info] != a.set.read_text(
        encoding="utf-8"
    ).strip().splitlines():
        raise ValueError("input mismatch")
    path_tsv = path / "heard.tsv"
    path_tsv.write_text(
        "\n".join(
            x["original"].rsplit("\t", 1)[0] + "\t" + (x["heard"] or "-") for x in info
        )
        + "\n",
        encoding="utf-8",
    )
    model = Composer.open(a.models, Meaning(a.base))
    result = evaluate(model, a.verbose, path=path_tsv)
    result["input"] = (
        "cl15 through 24→16 kHz PCM and T-One, independent recordings with end padding; no human or room noise"
    )
    result["assets"] = manifest
    result["trace"] = info
    if a.out:
        a.out.write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
