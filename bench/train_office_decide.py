"""Обучить адаптер на кратчайших путях по маленькому графу интерфейса.

Эталон работает только здесь. Воспроизведение и реальный стенд его не вызывают.
"""

import argparse
import hashlib
import itertools
import json
from collections import deque
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from integrations.office.decide import ACTIONS, MODEL, STEPS, Observation, bits
from shira.optim import optimizer, state_bytes

SEED = 917629
# Ни один пример с целью 101 не участвует в подборе весов.
HELD = 5


def edges(page, selected, read):
    if page == "table":
        yield 1, ("report", selected, read)
        for i in range(3):
            new = selected ^ (1 << i)
            if new:
                yield 3 + i, ("table", new, read)
        yield 6, ("book", selected, read)
    if page == "report":
        yield 2, ("table", selected, True)
    if page == "book":
        yield 7, ("letter", selected, read)
    if page == "letter":
        yield 8, ("saved", selected, read)


def oracle(start, goal):
    target, inspect, mail = goal
    terminal = "saved" if mail else "book"
    todo = deque([(start, ())])
    best = {}
    steps = None
    actions = set()
    while todo:
        state, path = todo.popleft()
        if steps is not None and len(path) > steps:
            break
        if state in best and len(path) > best[state]:
            continue
        best[state] = len(path)
        page, mask, read = state
        if page == terminal and mask == target and (not inspect or read):
            steps = len(path)
            actions.add(path[0] if path else 0)
        for move, next_state in edges(*state):
            todo.append((next_state, (*path, move)))
    # Если одинаково коротки и правка, и просмотр, сначала открыть документ.
    return {1} if 1 in actions else actions or {9}


def rows():
    for goal in itertools.product(range(1, 8), (False, True), (False, True)):
        for page in STEPS:
            for read in (False, True):
                masks = range(1, 8) if page == "table" else [goal[0]]
                if page != "table" and page != "report" and goal[1] and not read:
                    continue
                for mask in masks:
                    start = (page, mask, read)
                    best = oracle(start, goal)
                    obs = Observation(page, mask if page == "table" else 0)
                    yield obs, goal, read, best


class Student(nn.Module):
    def __init__(self):
        super().__init__()
        self.item = nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 1))
        self.global_head = nn.Sequential(nn.Linear(10, 24), nn.Tanh(), nn.Linear(24, 8))

    def forward(self, batch):
        current, wanted = batch[:, 5:8], batch[:, 8:11]
        fields = self.item(torch.stack([current, wanted], -1)).squeeze(-1)
        # Признаки конкретных полей переходят в общий выбор через сумму.
        # Порядок строк не попадает в глобальную голову.
        states = torch.cat(
            [
                batch[:, :5],
                batch[:, 11:],
                fields.sigmoid().sum(1, keepdim=True),
                current.sum(1, keepdim=True),
            ],
            dim=1,
        )
        return self.global_head(states), fields


def data():
    observations = list(rows())
    batch = torch.from_numpy(
        np.stack([obs.tokens(goal, read) for obs, goal, read, _ in observations])
    )
    masks = torch.tensor(
        [[a in options for a in range(len(ACTIONS))] for *_, options in observations],
        dtype=torch.float,
    )
    targets = torch.cat(
        [masks[:, :3], masks[:, 3:6].sum(-1, keepdim=True).clamp_max(1), masks[:, 6:]],
        1,
    ).argmax(1)
    available = batch[:, 0] == 1
    field_targets = (batch[:, 5:8] != batch[:, 8:11]).float()
    train = torch.tensor(
        [goal[0] != HELD for _, goal, _, _ in observations], dtype=torch.bool
    )
    return batch, targets, field_targets, available, train, observations


def assess(model, dataset, train):
    batch, targets, field_targets, available, _, rows = dataset
    with torch.no_grad():
        scores, marks = model(batch)
    good = 0
    confident = 0
    for i, (obs, _, _, answers) in enumerate(rows):
        if not train[i]:
            continue
        level = int(scores[i].argmax())
        values = marks[i].sigmoid().numpy()
        valid = [
            j for j, q in enumerate(values) if q > 0.5 and (obs.selected ^ (1 << j))
        ]
        if level == 3:
            action = -1 if not valid else 3 + max(valid, key=lambda j: values[j])
        else:
            action = level if level <= 2 else level + 2
        ok = action in answers
        p = scores[i].softmax(-1)[level].item()
        sure = (not available[i]) or np.all((values > 0.95) | (values < 0.05))
        good += int(ok)
        confident += int(ok and sure and p >= 0.98)
    table = available & train
    return {
        "samples": int(train.sum()),
        "optimal": good,
        "confident_optimal": confident,
        "controller_loss": round(
            F.cross_entropy(scores[train], targets[train]).item(), 8
        ),
        "field_loss": round(
            F.binary_cross_entropy_with_logits(
                marks[table], field_targets[table]
            ).item(),
            8,
        ),
    }


def fit(dataset, method):
    batch, targets, field_targets, available, train, _ = dataset
    torch.manual_seed(SEED)
    net = Student()
    opt = optimizer(method, net.parameters(), 0.009)
    history = []
    active = available[train]
    for step in range(501):
        if step in {0, 25, 100, 200, 500}:
            history.append({"step": step, **assess(net, dataset, train)})
        if step == 500:
            break
        prediction, marks = net(batch[train])
        loss = F.cross_entropy(
            prediction, targets[train]
        ) + F.binary_cross_entropy_with_logits(
            marks[active], field_targets[train][active]
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return net, {
        "optimizer": method,
        "lr": 0.009,
        "state_bytes": state_bytes(opt),
        "history": history,
    }


def train_summary(weights, report):
    torch.set_num_threads(1)
    dataset = data()
    train = dataset[-2]
    held = ~train
    contents = {
        "seed": SEED,
        "held_goal_mask": HELD,
        "held_fields": [ACTIONS[3 + i] for i, b in enumerate(bits(HELD)) if b],
        "train_goals": 24,
        "held_goals": 4,
        "comparisons": [],
    }
    for method in ("shira", "adamw", "sgd"):
        net, info = fit(dataset, method)
        info["held"] = assess(net, dataset, held)
        contents["comparisons"].append(info)
        print(method, info["history"][-1], info["held"])
        if method == "shira":
            contents["weights"] = sum(p.numel() for p in net.parameters())
            with weights.open("xb") as dst:
                np.savez(
                    dst, **{k: p.detach().numpy() for k, p in net.named_parameters()}
                )
            contents["sha256"] = hashlib.sha256(weights.read_bytes()).hexdigest()
    with report.open("x", encoding="utf8") as dst:
        print(json.dumps(contents, indent=2, ensure_ascii=False), file=dst)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, default=MODEL)
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    train_summary(args.weights, args.report)
