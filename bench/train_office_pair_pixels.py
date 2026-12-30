"""Обучение чтению рисунка отдельных цифр временных окон Calc и Writer.

На входе — проверенный архив собственных учебных снимков Windows без
пользовательских файлов. Первые 12 пар обучают. Ещё 6 пар подбирают эпоху.
Последующие независимые запуски оцениваются только после заморозки весов.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from integrations.office.pair_pixels import (
    CUTS,
    Uncertain,
    decode,
    extract,
    locate,
    segment,
    vector,
)
from integrations.office.pair_win import KINDS, validate

from .office_pair_apps import checked, digest, generated


def source(directory):
    record = json.loads((directory / "source.json").read_bytes())
    checked(record["n"] == len(record["cases"]) and record["n"] <= 64)
    return record


def pages(directory, selection):
    record = source(directory)
    for k in selection:
        entry = record["cases"][k]
        checked(entry["i"] == k)
        transfer = record.get("transfer", False)
        packet, truth = generated(
            record["seed"] + k,
            len(entry["truth"]),
            transfer=transfer,
            missing=transfer and k % 5 == 0,
        )
        checked(entry["truth"] == truth)
        checked([p["kind"] for p in entry["windows"]] == list(KINDS))
        for win in entry["windows"]:
            kind = win["kind"]
            checked(win["ok"] and win["file"] == f"{k:03}-{kind}.png")
            checked(win["input"] == digest(validate(packet)[1][kind]))
            encoded = (directory / win["file"]).read_bytes()
            checked(digest(encoded) == win["frame"])
            bgr = cv2.imdecode(np.frombuffer(encoded, np.uint8), cv2.IMREAD_COLOR)
            yield entry, win, bgr


def dataset(directory, selection, *, training):
    labels = []
    vectors = []
    signed, cells, letters, skipped = 0, 0, 0, 0
    provenance = hashlib.sha256()
    seen = set()
    for entry, win, frame in pages(directory, selection):
        provenance.update(bytes.fromhex(win["frame"]))
        kind = win["kind"]
        table = locate(frame, kind)
        checked(len(table.rows) == len(entry["truth"]))
        for row, truth in zip(table.rows, entry["truth"], strict=True):
            for box, number in zip(row[1:], truth[1:], strict=True):
                cells += 1
                if number is None:
                    continue
                signed += int(number < 0)
                target = list(map(int, str(abs(number)).zfill(3)))
                letters += len(target)
                runs = []
                if training:
                    for level in CUTS:
                        try:
                            runs.append(segment(frame, box, kind, level))
                        except Uncertain:
                            pass
                else:
                    run = extract(frame, box, kind)
                    if run is not None:
                        runs.append(run)
                if not runs:
                    skipped += 1
                for run in runs:
                    # Для обучения и отбора нет поправки к распознанным границам.
                    # Несовпадение длины массива считается неисправностью разметки.
                    checked(
                        len(run.glyphs) == len(target)
                        and run.sign == (1 if number >= 0 else -1)
                    )
                    for glyph, digit in zip(run.glyphs, target, strict=True):
                        features = vector(glyph)
                        signature = features.tobytes()
                        if training and signature in seen:
                            continue
                        seen.add(signature)
                        labels.append(digit)
                        vectors.append(features)
    x, y = np.stack(vectors), np.array(labels, dtype=np.int64)
    return (
        x,
        y,
        {
            "indices": list(selection),
            "frame_hash_sequence": provenance.hexdigest(),
            "cells": cells,
            "negative": signed,
            "digits": letters,
            "samples": len(y),
            "unique": len(seen),
            "skipped_cells": skipped,
            "frequencies": {str(k): v for k, v in sorted(Counter(labels).items())},
        },
    )


def measure(x, y, weights):
    answer, p = decode(x, weights)
    known = p >= 0.90
    z = np.maximum(0, x @ weights["w0"] + weights["b0"]) @ weights["w1"] + weights["b1"]
    z = z.astype(np.float64) - z.max(axis=1, keepdims=True)
    loss = (np.log(np.exp(z).sum(axis=1)) - z[np.arange(len(z)), y]).mean()
    return {
        "wrong": int(np.count_nonzero(answer != y)),
        "weak": int(np.count_nonzero(~known)),
        "confident_errors": int(np.count_nonzero(known & (answer != y))),
        "log_loss": round(float(loss), 7),
        "min_probability": round(float(p.min()), 7),
    }


def run(src, out, report):
    import torch
    from torch import nn

    from shira.optim import optimizer

    from .train_read import serialize

    cv2.setNumThreads(1)
    seed = 2817031
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    record = source(src)
    checked(record["n"] == 18 and not record.get("transfer", False))
    x, y, training = dataset(src, range(12), training=True)
    vx, vy, validation = dataset(src, range(12, 18), training=False)
    checked(len(set(y.tolist())) == 10 and len(set(vy.tolist())) == 10)
    print("Обучение и проверка", training, validation, flush=True)
    model = nn.Sequential(nn.Linear(141, 48), nn.ReLU(), nn.Linear(48, 10))
    step = optimizer("shira", model.parameters(), 0.004)
    tx, ty = torch.from_numpy(x), torch.from_numpy(y)
    prior = torch.bincount(ty).float().rsqrt()
    losses = []
    best_quality = None
    best = None
    for epoch in range(81):
        if epoch:
            for ix in torch.randperm(len(x)).split(64):
                model.train()
                step.zero_grad(set_to_none=True)
                values = model((tx[ix] + 0.025 * torch.randn_like(tx[ix])).clamp(0, 1))
                cost = nn.functional.cross_entropy(values, ty[ix], weight=prior)
                cost.backward()
                step.step()
        if epoch % 5 == 0:
            model.eval()
            w = serialize(model)
            train = measure(x, y, w)
            valid = measure(vx, vy, w)
            stats = {"epoch": epoch, "train": train, "validation": valid}
            losses.append(stats)
            key = (
                valid["confident_errors"],
                valid["wrong"],
                valid["weak"],
                valid["log_loss"],
            )
            if best_quality is None or key < best_quality:
                best_quality = key
                best = w, stats
    chosen, stats = best
    checked(stats["validation"]["confident_errors"] == 0)
    np.savez_compressed(out, **chosen)
    data = {
        "seed": seed,
        "source": record["seed"],
        "platform": record["platform"],
        "msi": record["msi"],
        "optimizer": "ShiraStep",
        "rate": 0.004,
        "batch": 64,
        "noise": 0.025,
        "sizes": [141, 48, 10],
        "parameters": sum(int(v.size) for v in chosen.values()),
        "training": training,
        "validation": validation,
        "history": losses,
        "best": stats,
        "bytes": out.stat().st_size,
        "sha256": digest(out.read_bytes()),
    }
    report.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    print("Лучший шаг", stats, data["sha256"])


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("src", type=Path)
    args.add_argument("--weights", type=Path, required=True)
    args.add_argument("--report", type=Path, required=True)
    opts = args.parse_args()
    run(opts.src, opts.weights, opts.report)
