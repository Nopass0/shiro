import json
import subprocess
import time
from pathlib import Path

import numpy as np

from shira.hearing import Listener
from shira.language import clean


def read(path):
    return np.frombuffer(
        subprocess.check_output(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(path),
                "-ar",
                "16000",
                "-ac",
                "1",
                "-f",
                "s16le",
                "-",
            ]
        ),
        np.int16,
    )


def edit(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a):
        new = [i + 1]
        for j, y in enumerate(b):
            new.append(min(prev[j] + (x != y), new[-1] + 1, prev[j + 1] + 1))
        prev = new
    return prev[-1]


def main():
    listener = Listener(Path(".local/models"), threads=2)
    directory = Path("assets/voice")
    lines = json.loads((directory / "lines.json").read_text(encoding="utf8"))
    edits = 0
    words = 0
    duration = elapsed = 0.0
    output = []
    for path in sorted(directory.glob("*.wav")):
        pcm = read(path)
        tags = listener.tag(pcm)
        if path.stem not in lines:
            print(path.name, tags)
            continue
        t = time.perf_counter()
        heard = listener.transcribe(pcm)
        elapsed += time.perf_counter() - t
        duration += len(pcm) / 16000
        expected = clean(lines[path.stem]).split()
        d = edit(expected, clean(heard).split())
        edits += d
        words += len(expected)
        sample = dict(
            id=path.stem, asr=heard, words=len(expected), edits=d, event=tags[0]
        )
        output.append(sample)
        print(sample, flush=True)
    result = dict(
        frames_ms=300,
        seconds=duration,
        decode_seconds=elapsed,
        rtf=elapsed / duration,
        words=words,
        edits=edits,
        wer=edits / words,
        source="15 synthetic voice prompts, no microphone",
        samples=output,
    )
    print(result["rtf"], result["wer"])
    Path("reports/hearing.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    )


if __name__ == "__main__":
    main()
