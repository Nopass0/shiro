"""Сверить побайтово модель в файле и численно вывод Rust на всём словаре."""

import argparse
import hashlib
import json
import struct
import subprocess
from pathlib import Path

import numpy as np

from bench.train_office_fields import KEYS, MODEL, SOURCE, D, N, features, words


def verify(probe):
    data = MODEL.read_bytes()
    magic, n, classes, keys, pad, scale = struct.unpack_from("<4sHHHHf", data)
    if (magic, n, classes, keys, pad) != (b"SOF1", D, N, KEYS, 0) or not 0 < scale <= 1:
        raise ValueError("Неверный формат модели.")
    matrix = np.frombuffer(data, dtype=np.int8, offset=16).reshape(n, classes)
    labels = []
    for entry in SOURCE.read_text(encoding="utf-8").splitlines():
        tag, *titles = entry.split("\t")
        labels.extend((tag[0], t) for t in titles)
    wire = "".join(f"{tag}\t{' '.join(words(title))}\n" for tag, title in labels)
    observed = subprocess.run(
        [str(probe.resolve())], input=wire, text=True, capture_output=True, check=True
    ).stdout
    errors = []
    for result, (field, title) in zip(observed.splitlines(), labels, strict=True):
        choice, p = result.split("\t")
        tags = features(title)
        a, b = (0, KEYS) if field == "k" else (KEYS, N)
        scores = matrix[tags, a:b].sum(0) * (scale / np.sqrt(len(tags)))
        pred = int(scores.argmax())
        confidence = 1 / np.exp(scores - scores.max()).sum()
        if pred + a != int(choice):
            raise ValueError("Выбор лучшего класса в Rust и Python различается.")
        errors.append(abs(float(p) - float(confidence)))
    if max(errors) > 1e-5:
        raise ValueError("Расхождение вероятностей за пределами допуска.")
    return {
        "sha256": hashlib.sha256(data).hexdigest(),
        "titles": len(labels),
        "changed": 0,
        "max_abs_score": max(errors),
        "tolerance": 1e-5,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("probe", type=Path)
    cli.add_argument("--report", type=Path)
    a = cli.parse_args()
    result = verify(a.probe)
    print(result)
    if a.report:
        a.report.write_text(json.dumps(result, indent=2) + "\n")
