"""Off-the-shelf Russian speech recognition on held-out natural read speech."""

import io
import json
import tarfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from bench.hearing import edit
from scripts.sound_data import fleurs
from shira.hearing import Listener
from shira.language import clean
from shira.ocr import session


def recordings(folder=Path("data/raw/fleurs")):
    if not (folder / "dev.tsv").exists() or not (folder / "dev.tar.gz").exists():
        fleurs()
    texts = {
        r[1]: r[3]
        for line in (folder / "dev.tsv").read_text(encoding="utf8").splitlines()
        if len(r := line.split("\t")) >= 4
    }
    with tarfile.open(folder / "dev.tar.gz", "r|gz") as t:
        for rec in t:
            if rec.isfile() and Path(rec.name).name in texts and rec.size < 5_000_000:
                name = Path(rec.name).name
                pcm, rate = sf.read(
                    io.BytesIO(t.extractfile(rec).read()), dtype="float32"
                )
                assert rate == 16000 and pcm.ndim == 1
                peak = max(0.1, np.max(np.abs(pcm)))
                yield (
                    name,
                    texts[name],
                    np.clip(pcm * (24000 / peak), -32767, 32767).astype("<i2"),
                )


def main():
    models = Path(".local/models")
    m = Listener(models, 2)
    vad = session(models / "vad.onnx", 1)
    seconds = elapsed = words = errors = letters = cers = 0
    frames = []
    onsets = []
    delays = []
    hits = 0
    start = time.perf_counter()
    for i, (_, text, pcm) in enumerate(recordings()):
        x = np.pad(pcm.astype(np.float32) / 32768, (64, 0))
        state = np.zeros((2, 1, 128), np.float32)
        probs = []
        for j in range(0, len(pcm) - 511, 512):
            v, state = vad.run(
                None,
                {
                    "input": x[j : j + 576][None],
                    "state": state,
                    "sr": np.array(16000, dtype=np.int64),
                },
            )
            probs.append(v.item())
        speech = np.array(probs) > 0.58
        idx = np.flatnonzero(speech)
        trig = np.flatnonzero(
            np.convolve(speech.astype(int), np.ones(3, int), "valid") == 3
        )
        if len(idx) and len(trig):
            hits += 1
            onsets.append(32 * int(trig[0] + 3))
            delays.append(32 * int(trig[0] + 3 - idx[0]))
        m.reset()
        x = np.pad(pcm, (0, (-len(pcm)) % 4800 + 3 * 4800))
        for j in range(0, len(x), 4800):
            t = time.perf_counter()
            y = m.recognize(x[j : j + 4800])
            cost = time.perf_counter() - t
            elapsed += cost
            frames.append(cost * 1000)
        ref = clean(text)
        hyp = clean(y)
        seconds += len(pcm) / 16000
        words += len(ref.split())
        errors += edit(ref.split(), hyp.split())
        letters += len(ref)
        cers += edit(ref, hyp)
        if i % 20 == 0:
            print(
                i,
                round(seconds),
                round(time.perf_counter() - start),
                round(errors / words, 3),
                flush=True,
            )
    rep = dict(
        dataset="Google FLEURS ru_ru dev, normalized, all clips",
        files=i + 1,
        seconds=seconds,
        words=words,
        word_errors=errors,
        wer=errors / words,
        characters=letters,
        character_errors=cers,
        cer=cers / letters,
        asr_seconds=elapsed,
        rtf=elapsed / seconds,
        threads=2,
        frame_p50_ms=float(np.median(frames)),
        frame_p95_ms=float(np.percentile(frames, 95)),
        vad_speech_detected=hits,
        first_trigger_from_clip_ms_p50=float(np.median(onsets)),
        vad_p50_ms_from_first_positive=float(np.median(delays)),
        vad_p95_ms_from_first_positive=float(np.percentile(delays, 95)),
    )
    Path("reports/fleurs.json").write_text(json.dumps(rep, indent=2) + "\n")
    print(rep)


if __name__ == "__main__":
    main()
