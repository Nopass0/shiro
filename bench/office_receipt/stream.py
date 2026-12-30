"""Потоковая оценка по русским чекам, без журнала содержимого или картинок."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from collections import Counter
from pathlib import Path

from integrations.office.receipt import decode
from integrations.office.receipt_paper import fields, read_fields
from integrations.office.receipt_scan import Reader
from integrations.office.thermal import Thermal

from .public import MODEL, REVISION, SPLITS, documents


class Recorder:
    def __init__(self, model):
        blob = model.read_bytes()
        self.thermal = Thermal(blob)
        self.digest = hashlib.sha256(blob).hexdigest()
        self.counts = Counter(
            labeled=0,
            images=0,
            read=0,
            correct=0,
            rejected=0,
            disagree=0,
            missing=0,
            unsupported=0,
        )
        self.reasons = Counter()
        self.times = []

    def record(self, result, ms, truth):
        self.times.append(ms)
        self.counts["images"] += 1
        if result.amount is None:
            self.counts["rejected"] += 1
            self.reasons[result.reason] += 1
            return 0
        self.counts["read"] += 1
        ok = result.amount == truth and result.unit == ""
        self.counts["correct"] += ok
        self.counts["disagree"] += not ok
        return 1 if ok else -1

    def export(self):
        if not self.times:
            raise ValueError("Нет загруженных примеров")
        c = self.counts
        if not (
            c["labeled"] == c["images"] + c["missing"] + c["unsupported"]
            and c["images"] == c["read"] + c["rejected"]
            and c["read"] == c["correct"] + c["disagree"]
            and c["rejected"] == sum(self.reasons.values())
        ):
            raise ValueError("Не все случаи учтены")
        return {
            "thermal_sha256": self.digest,
            "aggregate": dict(c),
            "reasons": dict(self.reasons),
            "median_ms": round(statistics.median(self.times), 1),
            "slowest_ms": round(max(self.times), 1),
        }


def run(
    split,
    count=0,
    first=0,
    model=Path("models/receipt_thermal.onnx"),
    diagnose=False,
    compare=(),
):
    if split == "test" and diagnose:
        raise ValueError("Разбор отдельных случаев разрешён только до контроля")
    reader = Reader()
    if split == "test" and (count or first or compare):
        raise ValueError(
            "Контроль только по полной выборке на одной фиксированной модели"
        )
    if not 0 <= len(compare) <= 3:
        raise ValueError("Слишком много вариантов")
    trials = [Recorder(p) for p in (model, *compare)]
    if len({entry.digest for entry in trials}) != len(trials):
        raise ValueError("Повторный вариант")
    paired = Counter()
    images = hashlib.sha256()
    unique = set()
    for i, (raw, expected) in enumerate(documents(split, first, count)):
        for item in trials:
            item.counts["labeled"] += 1
        if raw is None:
            for item in trials:
                item.counts["missing"] += 1
            continue
        digest = hashlib.sha256(raw).digest()
        images.update(digest)
        unique.add(digest)
        try:
            image = decode(raw)
        except ValueError:
            for item in trials:
                item.counts["unsupported"] += 1
            continue
        results = []
        # Между вариантами совпадают и входы и веса двух первых моделей.
        # Считаем одинаковую стоимость для каждого из них.
        before = time.perf_counter_ns()
        prepared = fields(reader, image)
        initial = time.perf_counter_ns() - before
        for item in trials:
            reader.thermal = item.thermal
            start = time.perf_counter_ns()
            answer, _ = read_fields(reader, *prepared)
            ms = (initial + time.perf_counter_ns() - start) * 1e-6
            results.append(item.record(answer, ms, expected))
        paired[",".join(str(v) for v in results)] += 1
        if diagnose:
            print(
                i,
                answer.reason,
                "same" if answer.amount == expected else "",
                round(ms),
                flush=True,
            )
        elif (i + 1) % 20 == 0:
            print("Обработано", i + 1, flush=True)
    return {
        "dataset": MODEL,
        "revision": REVISION,
        "annotations_sha256": SPLITS[split],
        "images_sha256": images.hexdigest(),
        "distinct_downloaded": len(unique),
        "split": split,
        "first": first,
        "limit": count,
        "shared_detection": bool(compare),
        "trials": [item.export() for item in trials],
        "paired": dict(paired),
        "raw_saved": False,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=SPLITS)
    p.add_argument("report", type=Path)
    p.add_argument("--model", type=Path, default=Path("models/receipt_thermal.onnx"))
    p.add_argument("--compare", type=Path, action="append", default=[])
    p.add_argument("--count", type=int, default=0)
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--diagnose", action="store_true")
    a = p.parse_args()
    report = run(a.split, a.count, a.first, a.model, a.diagnose, a.compare)
    a.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    print(report)
