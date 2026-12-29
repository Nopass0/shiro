"""Обучение проверки фокуса по парам кадров до и после щелчка."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from bench.office_agent import fresh
from bench.train_read import serialize
from shira.office_focus import Probe, edges
from shira.optim import optimizer

SPLITS = {"collect": (6738129, 8), "dev": (573819, 4)}


def scenes(name):
    seed, count = SPLITS[name]
    return [asdict(c) for c in fresh(seed)[:count]]


def extract(root, name):
    """Щелчок перед удачным вводом даёт положительную пару.

    Для отрицательных примеров оставляем предыдущее поле без фокуса,
    убираем фокус или берём ту же область на следующем экране.
    """
    xs, ys, seeds = [], [], []
    for num, scene in enumerate(scenes(name), 1):
        folder = root / name / f"episode-{num:03d}"
        result = json.loads((folder / "result.json").read_text("utf8"))
        if not result["ok"] or any(result[k] != v for k, v in scene.items()):
            raise ValueError("Нужна успешная базовая запись указанной смены.")
        seeds.append(scene["seed"])
        lines = (folder / "shots" / "actions.jsonl").read_text("utf8").splitlines()
        actions = [json.loads(line) for line in lines]

        def read(index, folder=folder):
            return cv2.imread(str(folder / "shots" / f"{index + 1:04d}.png"))

        for i, action in enumerate(actions):
            if action["action"] != "type":
                continue
            before, after = read(i - 1), read(i)
            probe = Probe.at(before, actions[i - 1], search=False)
            if probe is None or probe.change(read(i + 1)) < 50:
                raise ValueError(
                    "На кадре нет целевого поля или изменения после ввода."
                )
            a, b = probe.border, edges(after, probe.box)
            alt = edges(read(0 if i > 6 else len(actions) - 1), probe.box)
            for start, end, label in (
                (a, b, 1.0),
                (a, a, 0.0),
                (b, b, 0.0),
                (b, a, 0.0),
                (a, alt, 0.0),
            ):
                xs.append(np.concatenate([start, end], 1))
                ys.append(np.full(4, label, "f"))
    return torch.from_numpy(np.vstack(xs)), torch.from_numpy(np.concatenate(ys)), seeds


def measure(net, x, y):
    with torch.no_grad():
        yes = torch.sigmoid(net(x)[:, 0]) >= 0.95
        return {
            "positive": int(y.sum()),
            "negative": len(y) - int(y.sum()),
            "missed": int((~yes & (y > 0)).sum()),
            "extra": int((yes & (y == 0)).sum()),
        }


def train(root, out, report):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.manual_seed(8207)
    x, y, seeds = extract(root, "collect")
    xv, yv, dev = extract(root, "dev")
    if set(seeds) & set(dev):
        raise ValueError("Пересечение наборов.")
    net = nn.Sequential(
        nn.Linear(x.shape[1], 16),
        nn.ReLU(),
        nn.Linear(16, 8),
        nn.ReLU(),
        nn.Linear(8, 1),
    )
    opt = optimizer("shira", net.parameters(), 0.008)
    initial = measure(net, xv, yv)
    hist = []
    for step in range(60):
        for idx in torch.randperm(len(x)).split(64):
            values = x[idx]
            # Небольшие изменения яркости и контраста.
            noisy = values * torch.empty(len(idx), 1).uniform_(0.85, 1.15)
            noisy = (noisy + torch.randn_like(values) * 0.01).clamp(0, 1)
            loss = nn.functional.binary_cross_entropy_with_logits(
                net(noisy)[:, 0], y[idx]
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if step in (0, 4, 9, 19, 27, 39, 59):
            hist.append({"epoch": step + 1, "dev": measure(net, xv, yv)})
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **serialize(net))
    metrics = {
        "scope": "Единица оценки — сторона поля. В каждой паре кадров четыре зависимые стороны. Одна положительная и четыре отрицательные пары на ввод. В проверке используется тот же шаблон с другими размерами и данными.",
        "training_episodes": seeds,
        "validation_episodes": dev,
        "pairs_with_focus": {"train": int(y.sum()) // 4, "dev": int(yv.sum()) // 4},
        "parameters": sum(p.numel() for p in net.parameters()),
        "optimizer": "ShiraStep",
        "epochs": 60,
        "threshold": 0.95,
        "initial_dev": initial,
        "training": measure(net, x, y),
        "validation": hist,
        "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
    }
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    print(json.dumps(hist[-1], ensure_ascii=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--out", type=Path, default=Path("models/office_focus.npz"))
    p.add_argument("--report", type=Path, default=Path("reports/office-focus.json"))
    p.add_argument(
        "--cases", action="store_true", help="Подготовить списки для bench.office_agent"
    )
    a = p.parse_args()
    if a.cases:
        a.root.mkdir(exist_ok=True, parents=True)
        for name in SPLITS:
            path = a.root / (name + ".json")
            path.write_text(json.dumps(scenes(name)), encoding="utf8")
    else:
        train(a.root, a.out, a.report)


if __name__ == "__main__":
    main()
