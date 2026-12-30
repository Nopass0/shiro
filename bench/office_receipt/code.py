"""Независимая оценка печатного числа и кода. Ответы и изображения не сохраняются."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from collections import Counter
from importlib.metadata import version
from pathlib import Path

from integrations.office.receipt import decode, preview
from integrations.office.receipt_qr import extract, match
from integrations.office.receipt_scan import Reader, Reading

from .public import MODEL, REVISION, SPLITS, documents
from .stream import Recorder


class LettersOnly:
    """Контроль на тех же рамках, с выключенной сетью назначения строки."""

    def read(self, gray, boxes):
        return [(1.0, 0.0, 0.0)] * len(boxes)


def run(split, first=0, count=0, *, letters_only=False):
    if split not in SPLITS or first < 0 or count < 0:
        raise ValueError("Неизвестная группа")
    if split == "test" and (count or first or letters_only):
        raise ValueError("Нельзя выбрать часть итогового контроля")
    reader = Reader()
    if letters_only:
        reader.payment = LettersOnly()
    model = Path("models/receipt_thermal.onnx")
    qr = Recorder(model)
    reader.thermal = qr.thermal
    proof = Recorder(model)
    times = []
    paired = Counter()
    sources = Counter()
    timings = {key: [] for key in ("detect_ms", "total_ms", "extra_ms")}
    crops = []
    active = hashlib.sha256()
    unique = set()
    for i, (raw, truth) in enumerate(documents(split, first, count)):
        for res in (qr, proof):
            res.counts["labeled"] += 1
        if raw is None:
            for res in (qr, proof):
                res.counts["missing"] += 1
            continue
        digest = hashlib.sha256(raw).digest()
        active.update(digest)
        unique.add(digest)
        try:
            image = decode(raw)
        except ValueError:
            for res in (qr, proof):
                res.counts["unsupported"] += 1
            continue
        start = time.perf_counter_ns()
        code = extract(image)
        t1 = (time.perf_counter_ns() - start) * 1e-6
        detail = {}
        answer, screen = match(reader, image, code, details=detail)
        if answer.amount is not None:
            before_crop = time.perf_counter_ns()
            preview(screen, answer)
            crops.append((time.perf_counter_ns() - before_crop) * 1e-6)
        total = (time.perf_counter_ns() - start) * 1e-6
        if code.amount is not None:
            times.append(total)
        # Справочный режим только для диагностики. Клиент никогда не выдаёт
        # сумму по единственному коду без подтверждения печатным числом.
        if detail:
            sources[detail["source"] + " -> " + answer.reason] += 1
            for key, entries in timings.items():
                if key != "extra_ms" or detail["primary"] not in ("read", "duplicate"):
                    entries.append(detail[key])
        a = qr.record(Reading(code.status, code.amount), t1, truth)
        b = proof.record(answer, total, truth)
        if b != 0 and (
            a == 0
            or code.amount != answer.amount
            or (answer.label is None and answer.reason != "found")
            or answer.number is None
            or answer.unit
        ):
            raise ValueError("Не подтверждено")
        paired[f"{a},{b}"] += 1
        if (i + 1) % 25 == 0:
            print("Обработано", i + 1, flush=True)
    return {
        "dataset": MODEL,
        "revision": REVISION,
        "annotations_sha256": SPLITS[split],
        "images_sha256": active.hexdigest(),
        "split": split,
        "first": first,
        "limit": count,
        "distinct_downloaded": len(unique),
        "zxing_cpp": version("zxing-cpp"),
        "letters_only": letters_only,
        "roles_sha256": hashlib.sha256(
            Path("models/receipt_payment.onnx").read_bytes()
        ).hexdigest(),
        "code_only_not_client": qr.export(),
        "cross_check": proof.export(),
        "median_when_code_present_ms": round(statistics.median(times), 2)
        if times
        else None,
        "paired": dict(paired),
        "sources": dict(sources),
        "timings": {
            key: {
                "n": len(t),
                "median": round(statistics.median(t), 2) if t else None,
                "p95": round(sorted(t)[min(len(t) - 1, int(len(t) * 0.95))], 2)
                if t
                else None,
            }
            for key, t in {**timings, "crop_ms": crops}.items()
        },
        "raw_saved": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=SPLITS)
    parser.add_argument("report", type=Path)
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--count", type=int, default=0)
    parser.add_argument("--letters-only", action="store_true")
    args = parser.parse_args()
    results = run(args.split, args.first, args.count, letters_only=args.letters_only)
    args.report.write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    for mode in ("code_only_not_client", "cross_check"):
        print(mode, results[mode]["aggregate"], results[mode]["reasons"])
