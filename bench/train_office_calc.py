"""Учебная выборка и отдельная проверка чтения чисел на кадрах Calc."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from bench.train_read import serialize
from shira.calc_read import EMPTY, SLOTS, Grid, Reader, Unreadable, decode, features
from shira.optim import optimizer


def extract(directory, *, window=False):
    digest = hashlib.sha256()
    cells, labels, seeds = [], [], set()
    sources = sorted(directory.glob("*.json"))
    for source in sources:
        image = source.with_suffix(".png").read_bytes()
        digest.update(source.read_bytes())
        digest.update(image)
        if window:
            from shira.calc_view import View

            frame = cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_COLOR)
            gray = cv2.cvtColor(View.locate(frame).page(frame), cv2.COLOR_BGR2GRAY)
        else:
            gray = cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_GRAYSCALE)
        grid = Grid.locate(gray)
        record = json.loads(source.read_text(encoding="utf8"))
        seeds.add(record["seed"])
        for i, row in enumerate(record["values"], 1):
            for j, value in enumerate(row, 1):
                digits = list(map(int, reversed(str(value))))
                labels.append(digits + [EMPTY] * (SLOTS - len(digits)))
                cells.append(grid.at(gray, i, j).copy())
    if len(seeds) != 1 or not sources:
        raise ValueError("Проверь каталог с отдельным набором.")
    return (
        cells,
        features(cells),
        np.array(labels),
        {
            "seed": seeds.pop(),
            "sheets": len(sources),
            "sha256": digest.hexdigest(),
            "cells": len(labels),
            "digits": int((np.array(labels) != EMPTY).sum()),
        },
    )


def measure(x, y, weights):
    labels, confidence = decode(x, weights)
    return {
        "incorrect_slots": int((labels != y).sum()),
        "incorrect_numbers": int((labels != y).any(1).sum()),
        "uncertain_numbers": int((confidence.min(1) < 0.95).sum()),
    }


def train(root, dev, out, report, *, window=False):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.manual_seed(784376)
    _, tx, ty, training = extract(root, window=window)
    cells, xv, yv, validation = extract(dev, window=window)
    if training["seed"] == validation["seed"]:
        raise ValueError("Пересечение заданий.")
    net = nn.Sequential(
        nn.Linear(tx.shape[1], 48),
        nn.ReLU(),
        nn.Linear(48, 24),
        nn.ReLU(),
        nn.Linear(24, 11),
    )
    opt = optimizer("shira", net.parameters(), 0.004)
    x, y = torch.from_numpy(tx), torch.from_numpy(ty.reshape(-1))
    weight = torch.ones(11)
    weight[EMPTY] = 0.2
    initial = measure(xv, yv, serialize(net))
    hist = []
    for step in range(35):
        net.train()
        for idx in torch.randperm(len(x)).split(384):
            batch = x[idx]
            noisy = batch * torch.empty(len(idx), 1).uniform_(0.9, 1.1)
            noisy = (noisy + torch.randn_like(batch) * 0.018).clamp(0, 1)
            loss = nn.functional.cross_entropy(net(noisy), y[idx], weight=weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if step in (0, 4, 9, 14, 24, 34):
            check = {"epoch": step + 1, "dev": measure(xv, yv, serialize(net))}
            print(check, flush=True)
            hist.append(check)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **serialize(net))
    reader = Reader(out)
    rejected, errors = 0, 0
    for cell, row in zip(cells, yv, strict=True):
        number = sum(int(n) * 10**i for i, n in enumerate(row) if n != EMPTY)
        try:
            errors += int(reader.read([cell]) != [number])
        except Unreadable:
            rejected += 1
    result = {
        "scope": "Целые числа в положительном формате Calc, светлая тема, пять масштабов и два начертания. Учебный и отладочный наборы из разных синтетических книг одного вида. Разряды внутри листа зависимы.",
        "training": training,
        "development": validation,
        "parameters": sum(p.numel() for p in net.parameters()),
        "optimizer": "ShiraStep",
        "epochs": 35,
        "initial_dev": initial,
        "final_train": measure(tx, ty, serialize(net)),
        "validation": hist,
        "reader_dev": {"rejected": rejected, "incorrect": errors},
        "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
    }
    if window:
        result["scope"] = (
            "Окна LibreOffice Calc 26.8.4 в Windows Server 2025. Раздельные серии синтетических книг, 125% в параметрах XLSX, фактическая геометрия 170×23 пикселя на ячейку, обычное и полужирное начертание. Разряды одного листа зависимы. Данные визуальной проверки итогов не участвовали в обучении."
        )
        result["baseline_dev"] = measure(xv, yv, Reader().weights)
    print(result["reader_dev"])
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--dev", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--window", action="store_true")
    args = p.parse_args()
    train(args.train, args.dev, args.out, args.report, window=args.window)


if __name__ == "__main__":
    main()
