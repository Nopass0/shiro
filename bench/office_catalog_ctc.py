"""Локальная проверка гипотез о глаголах в одноразовой диктовке.

Вход — только созданные здесь треки cl15. Слова имён и столбцов изменять
нельзя. Файл не открывается, рабочая программа не вызывается. Лаборатория
для количественного решения о целесообразности интеграции в будущем.
"""

import argparse
import hashlib
import json
import time
import wave
from pathlib import Path

import numpy as np

from bench.office_folder_audio import COMMANDS, SEED
from bench.office_request_turns import chunks
from shira.hearing import Listener
from shira.letter_beam import paths, text
from shira.race_ear import ALPHABET, ctc, edits, trim_outer_spaces
from shira.race_prefix import marginal


class Posterior(Listener):
    """Оставляет только временные оценки букв последней реплики в лаборатории."""

    def __init__(self, base):
        self.rows = None
        super().__init__(base, threads=1, with_events=False)
        self.original = self.asr

    def reset(self):
        if self.rows:
            self.completed.append(self.rows)
            self.rows = []
        super().reset()

    def run(self, *args):
        result = self.original.run(*args)
        if self.rows is not None:
            if len(self.rows) < 24 and result[0].shape == (1, 10, 35):
                self.rows.append(result[0][0].copy())
            else:
                self.rows = None
        return result

    def capture(self, base, raw):
        self.asr = self
        self.rows = []
        self.completed = []
        try:
            events, ms = chunks(base, self, raw)
        finally:
            self.asr = self.original
            self.rows = None
        changed = [e["text"] for e in events if e["event"] == "heard"]
        clear = len(changed) == 1 and all(
            e["event"] not in {"incomplete", "stop"} for e in events
        )
        if not clear or len(self.completed) != 1:
            return changed, None, ms
        return changed, np.concatenate(self.completed.pop()), ms


def audit(source, base, dest):
    dest.mkdir(parents=True, exist_ok=False)
    metadata = []
    net = Posterior(base)
    seen = set()
    for folder in source:
        data = json.loads((folder / "metadata.json").read_bytes())
        for sample in data["samples"]:
            i = sample["seed"] - SEED
            if (
                not 0 <= i < len(COMMANDS)
                or i in seen
                or sample["text"] != COMMANDS[i]
                or sample["wav"] != f"folder-{i + 1:02}.wav"
            ):
                raise ValueError("Только тестовые фразы из генератора")
            seen.add(i)
            with wave.open(str(folder / sample["wav"]), "rb") as w:
                if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (
                    16000,
                    1,
                    2,
                ) or w.getnframes() > 140000:
                    raise ValueError("Параметры аудио изменены")
                pcm = w.readframes(w.getnframes())
            if hashlib.sha256(pcm).hexdigest() != sample["sha256_pcm"]:
                raise ValueError("Проверка исходника")
            heard, rows, ms = net.capture(base, np.frombuffer(pcm, "<i2"))
            if heard != sample["transcript"]:
                raise ValueError("Гипотеза отличается от первого прогона")
            if rows is not None:
                np.save(dest / f"example-{i:03}.npy", rows)
            metadata.append(
                {
                    "index": i,
                    "raw": heard,
                    "source": sample["text"],
                    "sha256_pcm": sample["sha256_pcm"],
                    "captured": rows is not None,
                    "ms": ms,
                }
            )
            print(i + 1, heard, rows.shape if rows is not None else None, flush=True)
    if len(seen) != len(COMMANDS):
        raise ValueError("Нужен исходный набор целиком")
    with open(dest / "tracks.json", "x", encoding="utf8") as f:
        print(json.dumps(metadata, ensure_ascii=False, indent=2), file=f)


def normalized(q):
    return q.lower().replace("ё", "е").replace(",", "").replace(".", "").strip()


def trace(base):
    entries = []
    for entry in json.loads((base / "tracks.json").read_bytes()):
        if not entry["captured"]:
            continue
        i = entry["index"]
        raw = entry["raw"][0]
        label = normalized(entry["source"])
        if not 0 <= i < len(COMMANDS) or entry["source"] != COMMANDS[i]:
            raise ValueError("Использовать только фразы генератора")
        score = np.load(base / f"example-{i:03}.npy", allow_pickle=False)
        beam = paths(score, width=48, cutoff=10)
        beam = [(text(w), round(s, 3)) for w, s in beam]
        rows = trim_outer_spaces(score)
        candidates = (raw, label, "не " + label)
        start = time.thread_time_ns()
        mass = marginal(rows, candidates, ALPHABET)
        if mass is None:
            mass = ctc(rows, candidates)
        proc = (time.thread_time_ns() - start) / 1e6
        delta = mass[1] - mass[0]
        alters = [j for j, (w, _) in enumerate(beam) if w == label]
        entries.append(
            {
                "sample": i + 1,
                "source": label,
                "heard": raw,
                "edits": edits(raw, label),
                "cl15_sha256_pcm": entry["sha256_pcm"],
                "oracle_rank_in_48": alters[0] + 1 if alters else None,
                "oracle_minus_greedy": round(float(delta), 3),
            }
        )
        print(
            i + 1,
            edits(raw, label),
            round(float(delta), 3),
            alters,
            round(float(mass[1] - mass[2]), 3),
            round(proc, 2),
            raw,
            flush=True,
        )
    if {e["sample"] for e in entries} != set(range(1, len(COMMANDS) + 1)):
        raise ValueError("Не вся калибровочная серия доступна")
    return {
        "scope": "Known synthetic cl15 prompts, upper bound with reference. No live command correction.",
        "width": 48,
        "cutoff": 10,
        "exact_asr": sum(e["edits"] == 0 for e in entries),
        "oracle_present": sum(e["oracle_rank_in_48"] is not None for e in entries),
        "samples": entries,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("--base", type=Path)
    p.add_argument("--source", type=Path, nargs="+")
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    if args.base:
        audit(args.source, args.base, args.dest)
    summary = trace(args.dest)
    if args.report:
        with args.report.open("x", encoding="utf8") as f:
            print(json.dumps(summary, ensure_ascii=False, indent=2), file=f)
