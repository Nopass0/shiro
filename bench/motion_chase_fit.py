"""Train compact classifiers and motion heads for the local RGB pursuit arena."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import torch
from torch import nn

from shira.optim import ShiraStep

EYES = (72, 32, 7)
EYE_DATA = (14001, 300, 64, 0)
EYE_DEV = 14241
EYE_SEED = 51681
EYE_UPDATES = 850
EYE_BATCH = 384
FLOOR = 0.95
ROOT = Path("integrations/chase")
COMPILE = ("rustc", "--edition=2021", "-O", "-Ctarget-cpu=x86-64")


def sum256(data):
    return hashlib.sha256(data).hexdigest()


def load_rows(data, columns):
    a = np.frombuffer(data, dtype="<f4")
    if not a.size or a.size % columns or not np.isfinite(a).all():
        raise ValueError("Missing, non-finite or incomplete samples")
    return a.reshape(-1, columns)


def classifier_samples(data):
    rows = load_rows(data, 3 + EYES[0])
    first, count, images, _ = EYE_DATA
    if not (
        np.array_equal(np.unique(rows[:, 0]), np.arange(first, first + count))
        and np.all((rows[:, 1] >= 0) & (rows[:, 1] < images))
        and np.array_equal(np.unique(rows[:, 2]), np.arange(EYES[-1]))
    ):
        raise ValueError("Scene, view or label out of range")
    return rows[:, 3:], rows[:, 2].astype("int64"), rows[:, 0] < EYE_DEV


def standardize(x, train):
    centre = x[train].mean(0)
    scale = 1 / np.maximum(0.03, x[train].std(0))
    return np.clip((x - centre) * scale, -5, 5), centre, scale


def encode(net, magic, mean, inv):
    p = [mean, inv, *[v.detach().numpy() for v in net.parameters()]]
    return magic + b"".join(v.astype("<f4").tobytes() for v in p)


def fit_sight(x, y, train):
    torch.manual_seed(EYE_SEED)
    z, centre, scale = standardize(x, train)
    a = torch.from_numpy(z[train])
    b = torch.from_numpy(y[train])
    net = nn.Sequential(
        nn.Linear(x.shape[1], EYES[1]), nn.Tanh(), nn.Linear(EYES[1], EYES[2])
    )
    opt = ShiraStep(net.parameters(), lr=0.014, weight_decay=0.002)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EYE_UPDATES, eta_min=0.0006)
    for _ in range(EYE_UPDATES):
        i = torch.randint(len(a), (EYE_BATCH,))
        opt.zero_grad()
        loss = nn.functional.cross_entropy(net(a[i]), b[i])
        loss.backward()
        opt.step()
        decay.step()
    with torch.no_grad():
        logits = net(torch.from_numpy(z[~train]))
        prob = logits.softmax(-1).numpy()
    return encode(net, b"CSE1", centre, scale), logits.numpy(), prob


def check_eyes(labels, prob):
    valid = labels < 6
    guess = prob.argmax(1)
    accepted = (guess < 6) & (prob.max(1) >= FLOOR)
    same = (guess == labels) & valid
    return {
        "counts": np.bincount(labels, minlength=7).tolist(),
        "foreground": int(valid.sum()),
        "not_foreground": int((~valid).sum()),
        "recognized_top1": int(same.sum()),
        "accepted": int(accepted.sum()),
        "accepted_correct": int((same & accepted).sum()),
        "wrong_class": int((valid & accepted & ~same).sum()),
        "wrong_patch": int((~valid & accepted).sum()),
        "recall": round(float((accepted & same).sum() / valid.sum()), 6),
        "precision": round(float((accepted & same).sum() / max(1, accepted.sum())), 6),
    }


def parity(exe, command, folder, model_path, raw, logits):
    rows = folder / (command + ".bin")
    rows.write_bytes(raw.astype("<f4").tobytes())
    data = subprocess.check_output([exe, command, model_path, rows])
    deployed = load_rows(data, logits.shape[1])
    if deployed.shape != logits.shape:
        raise ValueError("Export dimensions do not match")
    delta = np.abs(logits - deployed)
    if delta.max() > 3e-4:
        raise ValueError(f"Deployment differs from torch {delta.max()}")
    return {
        "rows": len(raw),
        "max_error": float(delta.max()),
        "mean_error": float(delta.mean()),
    }


def sight(exe, folder):
    source = folder / "eyes.raw"
    if not source.is_file():
        with source.open("xb") as f:
            subprocess.run([exe, "glyphs", *map(str, EYE_DATA)], check=True, stdout=f)
    data = source.read_bytes()
    x, y, train = classifier_samples(data)
    result = {
        "seed": EYE_SEED,
        "shape": EYES,
        "params": (EYES[0] + 1) * EYES[1] + (EYES[1] + 1) * EYES[2],
        "updates": EYE_UPDATES,
        "batch": EYE_BATCH,
        "threshold": FLOOR,
        "train": [EYE_DATA[0], EYE_DEV - 1],
        "development": [EYE_DEV, EYE_DATA[0] + EYE_DATA[1] - 1],
        "frames_per_scene": EYE_DATA[2],
        "examples_train": int(train.sum()),
        "examples_dev": int((~train).sum()),
        "data_sha256": sum256(data),
        "candidates": {},
    }
    for design, features in [("statistics", x[:, 64:]), ("patch", x)]:
        weights, logits, prob = fit_sight(features, y, train)
        result["candidates"][design] = check_eyes(y[~train], prob)
        if design == "patch":
            model = folder / "chase_sight.bin"
            model.write_bytes(weights)
            result["model_sha256"] = sum256(weights)
            result["parity"] = parity(exe, "parity", folder, model, x[~train], logits)
    (folder / "sight.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


MOTION = (24, 36, 9)
MOVES = (15001, 300, 210)
MOVE_DEV = 15241
MOVE_SEED = 41793
MOVE_BATCH = 384
MOVE_UPDATES = 1300
BUTTONS = ["forward", "back", "left", "right", "jump", "run", "tag"]


def motion_samples(data):
    rows = load_rows(data, 4 + MOTION[0] + MOTION[2])
    first, count, images = MOVES
    if not (
        np.array_equal(np.unique(rows[:, 0]), np.arange(first, first + count))
        and np.all((rows[:, 1] >= 1) & (rows[:, 1] <= images))
        and np.array_equal(np.unique(rows[:, 2]), np.arange(6))
        and np.array_equal(np.unique(rows[:, 3]), np.arange(5))
        and np.all((rows[:, -9:-7] >= -1) & (rows[:, -9:-7] <= 1))
        and np.array_equal(np.unique(rows[:, -7:]), [0, 1])
    ):
        raise ValueError("Invalid motion samples")
    return rows[:, 4:-9], rows[:, -9:], rows[:, 0] < MOVE_DEV


def predict(x, y, train):
    torch.manual_seed(MOVE_SEED)
    z, centre, scale = standardize(x, train)
    a = torch.from_numpy(z[train])
    b = torch.from_numpy(y[train])
    net = nn.Sequential(
        nn.Linear(x.shape[1], MOTION[1]), nn.Tanh(), nn.Linear(MOTION[1], MOTION[2])
    )
    opt = ShiraStep(net.parameters(), lr=0.008, weight_decay=0.004)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, MOVE_UPDATES, eta_min=0.0004
    )
    weight = torch.tensor([1.3, 1.2, 0.95, 0.95, 1.7, 1.1, 2.0])
    bonus = torch.tensor([1.2, 1.2, 1.35, 1.35, 1.5, 1.2, 1.8])
    for _ in range(MOVE_UPDATES):
        i = torch.randint(len(a), (MOVE_BATCH,))
        opt.zero_grad()
        t = b[i]
        out = net(a[i])
        keys = nn.functional.binary_cross_entropy_with_logits(
            out[:, 2:], t[:, 2:], weight=weight, pos_weight=bonus
        )
        axes = nn.functional.smooth_l1_loss(out[:, :2], t[:, :2], beta=0.1)
        loss = keys + 2 * axes
        loss.backward()
        opt.step()
        decay.step()
    with torch.no_grad():
        logits = net(torch.from_numpy(z[~train])).numpy()
    return encode(net, b"CSM1", centre, scale), logits


def describe(y, logits):
    turns = np.abs(y[:, :2] - np.clip(logits[:, :2], -1, 1)) * [21, 9]
    mask = y[:, 2:] > 0
    chosen = logits[:, 2:] > 0
    hit = (mask & chosen).sum(0)
    score = (2 * hit / np.maximum(1, mask.sum(0) + chosen.sum(0))).round(6)
    return {
        "mae_yaw_pitch": turns.mean(0).round(6).tolist(),
        "buttons_f1": dict(zip(BUTTONS, score.tolist())),
        "all_buttons": round(float(np.mean((mask == chosen).all(1))), 6),
        "target_counts": mask.sum(0).tolist(),
    }


def motion(exe, folder):
    source = folder / "motion.raw"
    if not source.is_file():
        with source.open("xb") as f:
            subprocess.run([exe, "motion", *map(str, MOVES), "-"], check=True, stdout=f)
    data = source.read_bytes()
    x, y, train = motion_samples(data)
    result = {
        "seed": MOVE_SEED,
        "shape": MOTION,
        "params": (MOTION[0] + 1) * MOTION[1] + (MOTION[1] + 1) * MOTION[2],
        "updates": MOVE_UPDATES,
        "batch": MOVE_BATCH,
        "train": [MOVES[0], MOVE_DEV - 1],
        "development": [MOVE_DEV, MOVES[0] + MOVES[1] - 1],
        "ticks_per_scene": MOVES[2],
        "examples_train": int(train.sum()),
        "examples_dev": int((~train).sum()),
        "data_sha256": sum256(data),
        "candidates": {},
    }
    for design, features in [("single", x[:, :6]), ("sequence", x)]:
        weights, logits = predict(features, y, train)
        result["candidates"][design] = describe(y[~train], logits)
        if design == "sequence":
            model = folder / "chase_motor.bin"
            model.write_bytes(weights)
            result["model_sha256"] = sum256(weights)
            result["parity"] = parity(
                exe, "driveparity", folder, model, x[~train], logits
            )
    (folder / "motion.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


EXTRA = (14301, 240, 64, 1)
NEW_DEV = (15801, 80, 64, 1)


def collect_set(exe, source, mode, spec, extra=()):
    if not source.exists():
        with source.open("xb") as f:
            subprocess.run([exe, mode, *map(str, spec), *extra], check=True, stdout=f)
    data = source.read_bytes()
    values = load_rows(data, 75 if mode in ("glyphs", "chroma") else 37)
    if not np.array_equal(
        np.unique(values[:, 0]), np.arange(spec[0], spec[0] + spec[1])
    ):
        raise ValueError("Unexpected sample split")
    return data, values


def watch(exe, folder, colour=False):
    datasets = []
    split = {}
    for name, spec in [
        ("eyes", EYE_DATA),
        ("extra-vision", EXTRA),
        ("glyph-hard", NEW_DEV),
    ]:
        raw, samples = collect_set(exe, folder / (name + ".raw"), "glyphs", spec)
        split[name] = {"collection": spec, "sha256": sum256(raw), "rows": len(samples)}
        datasets.append(samples)
    if colour:
        spec = (14601, 180, 128)
        raw, samples = collect_set(exe, folder / "chroma.raw", "chroma", spec)
        split["chroma"] = {
            "collection": spec,
            "sha256": sum256(raw),
            "rows": len(samples),
        }
        datasets.append(samples)
    data = np.concatenate(datasets)
    x = data[:, 3:]
    y = data[:, 2].astype("int64")
    train = (data[:, 0] < EYE_DEV) | (
        (data[:, 0] >= EXTRA[0]) & (data[:, 0] < EXTRA[0] + EXTRA[1])
    )
    if colour:
        train |= (data[:, 0] >= 14601) & (data[:, 0] <= 14780)
    weights, logits, _ = fit_sight(x, y, train)
    model = folder / ("chase_colour.bin" if colour else "chase_watch.bin")
    model.write_bytes(weights)
    hard = data[~train, 0] >= NEW_DEV[0]
    criteria = {}
    commands = folder / "watch-dev.bin"
    commands.write_bytes(x[~train].astype("<f4").tobytes())
    for name, path in [
        ("original", Path("models/motion/chase_sight.bin")),
        ("augmented", model),
    ]:
        z = load_rows(subprocess.check_output([exe, "parity", path, commands]), 7)
        p = np.exp(z - z.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        criteria[name] = {
            "normal": check_eyes(y[~train][~hard], p[~hard]),
            "perturbed": check_eyes(y[~train][hard], p[hard]),
        }
    report = {
        "collections": split,
        "seed": EYE_SEED,
        "shape": EYES,
        "updates": EYE_UPDATES,
        "batch": EYE_BATCH,
        "examples_train": int(train.sum()),
        "examples_dev": int((~train).sum()),
        "model_sha256": sum256(weights),
        "candidates": criteria,
        "parity": parity(exe, "parity", folder, model, x[~train], logits),
    }
    (folder / ("colour.json" if colour else "watch.json")).write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


SUPPORT = (15401, 300, 190)
SUPPORT_DEV = 15641


def fine(exe, folder):
    base = Path("models/motion")
    motor = base / "chase_motor.bin"
    eyes = base / "chase_watch.bin"
    raw1, normal = collect_set(exe, folder / "motion.raw", "motion", MOVES, ["-"])
    raw2, extra = collect_set(
        exe, folder / "support.raw", "support", SUPPORT, [motor, eyes]
    )
    data = np.concatenate([normal, extra])
    perturbed = data[:, 0] >= SUPPORT[0]
    train = ((~perturbed) & (data[:, 0] < MOVE_DEV)) | (
        perturbed & (data[:, 0] < SUPPORT_DEV)
    )
    x = data[:, 4:-9]
    y = data[:, -9:]
    weights, logits = predict(x, y, train)
    model = folder / "chase_fine.bin"
    model.write_bytes(weights)
    criteria = {}
    keys = folder / "support-dev.bin"
    keys.write_bytes(x[~train].astype("<f4").tobytes())
    for name, path in [("original", motor), ("augmented", model)]:
        z = load_rows(subprocess.check_output([exe, "driveparity", path, keys]), 9)
        m = perturbed[~train]
        criteria[name] = {
            "normal": describe(y[~train][~m], z[~m]),
            "perturbed": describe(y[~train][m], z[m]),
        }
    result = {
        "seed": MOVE_SEED,
        "shape": MOTION,
        "updates": MOVE_UPDATES,
        "batch": MOVE_BATCH,
        "train": [[MOVES[0], MOVE_DEV - 1], [SUPPORT[0], SUPPORT_DEV - 1]],
        "development": [
            [MOVE_DEV, MOVES[0] + MOVES[1] - 1],
            [SUPPORT_DEV, SUPPORT[0] + SUPPORT[1] - 1],
        ],
        "ticks_per_scene": [MOVES[2], SUPPORT[2]],
        "examples_train": int(train.sum()),
        "examples_dev": int((~train).sum()),
        "data_sha256": [sum256(raw1), sum256(raw2)],
        "model_sha256": sum256(weights),
        "candidates": criteria,
        "parity": parity(exe, "driveparity", folder, model, x[~train], logits),
    }
    (folder / "fine.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=["sight", "motion", "watch", "colour", "fine"])
    p.add_argument("folder", type=Path)
    p.add_argument("--binary", type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    a.folder.mkdir(exist_ok=True, parents=True)
    exe = a.binary or a.folder / "check"
    if not a.binary:
        subprocess.run([*COMPILE, ROOT / "check.rs", "-o", exe], check=True)
    if a.task == "sight":
        sight(exe, a.folder)
    elif a.task == "colour":
        watch(exe, a.folder, True)
    elif a.task == "fine":
        fine(exe, a.folder)
    elif a.task == "watch":
        watch(exe, a.folder)
    else:
        motion(exe, a.folder)


if __name__ == "__main__":
    main()
