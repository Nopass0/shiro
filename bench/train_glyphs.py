"""Build a compact icon encoder from pinned Fluent and public OS-Atlas training crops."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import tarfile
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from shira.glyph_vocab import INDEX, NAMES, SHAPES, UI_NAMES
from shira.glyphs import ink
from shira.language import clean

FLUENT_SHA = "480f00b88a01e901091be5fe3dfa2aeece46d3ad31da68414327a7e6161b0183"


def fluent(path):
    import cairosvg

    if hashlib.sha256(path.read_bytes()).hexdigest() != FLUENT_SHA:
        raise ValueError("Unexpected Fluent archive")
    ids = {
        key: INDEX[label] for label, group in SHAPES.items() for key in group.split()
    }
    rng = random.Random(983)
    with tarfile.open(path, "r:gz") as z:
        for entry in z:
            m = re.fullmatch(
                r"package/icons/(\w+)_(\d+)_(filled|regular).svg", entry.name
            )
            if not m:
                continue
            key, size, style = m.groups()
            label = ids.get(key, 0)
            dev = int(size) == 24
            if not label:
                if size != "20" or style != "regular" or rng.random() > 0.42:
                    continue
                if key.split("_")[0] in ids:
                    continue
            elif not dev and int(size) > 36:
                continue
            png = cairosvg.svg2png(
                bytestring=z.extractfile(entry).read(),
                output_width=44,
                output_height=44,
            )
            data = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_UNCHANGED)
            if data.ndim == 3 and data.shape[2] == 4:
                yield dev, label, ink(data[:, :, 3])


def atlas(path, dual=True):
    """Deduplicate after the split, preferring training for exact duplicates."""
    seen = set()
    for dev in (False, True):
        for p in sorted(path.glob("atlas-*.npz")):
            with np.load(p, allow_pickle=False) as data:
                for text, (w, h), tile, group in zip(
                    data["labels"],
                    data["dims"],
                    data["crops"],
                    data["ids"],
                    strict=True,
                ):
                    bucket = (
                        int.from_bytes(
                            hashlib.sha256(str(group).encode()).digest()[:2], "big"
                        )
                        % 10
                    )
                    if (bucket >= 8) != dev or not 0.48 < w / h < 2.1:
                        continue
                    digest = hashlib.sha256(tile.tobytes()).digest()
                    if digest in seen:
                        continue
                    seen.add(digest)
                    name = clean(re.sub(r"\(.*?\)", "", str(text)))
                    label = INDEX.get(UI_NAMES.get(name), 0)
                    if max(w, h) > 126:
                        continue
                    # Cached squares are stretched UI crops. Restore their native
                    # aspect ratio before canonicalization.
                    patch = cv2.resize(
                        tile, (int(w), int(h)), interpolation=cv2.INTER_LINEAR
                    )
                    native = ink(patch)
                    yield dev, label, native
                    if dual and not dev:
                        square = ink(tile)
                        if not np.array_equal(square, native):
                            yield False, label, square


def letters():
    rng = random.Random(45)
    for _ in range(1200):
        patch = np.zeros((44, 48), np.uint8)
        c = rng.choice("abcdefghijklmnopqrstuvwxyzACEFGHKLMNOPRSTVWYZ1234567890%!$#")
        cv2.putText(
            patch,
            c,
            (4, 35),
            rng.choice([0, 1, 3, 4]),
            rng.uniform(0.6, 1.36),
            255,
            rng.choice((1, 2)),
            cv2.LINE_AA,
        )
        yield False, 0, ink(patch)


def prepare(raw, cache, dual=True):
    chunks = {}
    for tag, source in (
        ("svg", fluent(raw / "fluent.tgz")),
        ("atlas", atlas(cache / "atlas", dual)),
        ("neg", letters()),
    ):
        rows = list(source)
        for dev in (False, True):
            pairs = [(x, y) for test, y, x in rows if dev == test]
            if not pairs:
                continue
            images, labels = zip(*pairs, strict=True)
            k = tag + ("_dev" if dev else "")
            chunks[k + "_x"] = np.stack(images)
            chunks[k + "_y"] = np.asarray(labels, dtype=np.int64)
            print(k, len(labels), sum(np.asarray(labels) > 0), flush=True)
    chunks["names"] = np.asarray(NAMES)
    chunks["dual"] = np.asarray(dual)
    return chunks


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        for a, b, s in (
            (1, 16, 2),
            (16, 24, 2),
            (24, 32, 1),
            (32, 48, 2),
            (48, 64, 1),
            (64, 80, 2),
        ):
            layers.extend(
                (nn.Conv2d(a, b, 3, s, 1, bias=False), nn.BatchNorm2d(b), nn.SiLU())
            )
        layers.extend(
            (nn.Flatten(), nn.Linear(320, 128, bias=False), nn.BatchNorm1d(128))
        )
        self.features = nn.Sequential(*layers)
        self.classes = nn.Sequential(nn.Dropout(0.08), nn.Linear(128, len(NAMES)))

    def forward(self, pixels):
        z = self.features(pixels)
        return self.classes(z), z


def jitter(x):
    n = len(x)
    affine = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]]) + torch.randn(
        n, 2, 3
    ) * torch.tensor([[[0.087, 0.041, 0.06], [0.041, 0.087, 0.06]]])
    y = F.grid_sample(
        x, F.affine_grid(affine, x.shape, align_corners=False), align_corners=False
    )
    b = torch.rand(n, 1, 1, 1)
    small = F.interpolate(
        F.interpolate(y, size=random.randrange(8, 24), mode="area"),
        size=32,
        mode="bilinear",
    )
    y = torch.where(b < 0.58, small, y)
    y = torch.where(b < 0.09, F.max_pool2d(y, 3, 1, 1), y)
    y = y / (y.amax((2, 3), keepdim=True) + 0.01)
    return (y + torch.randn_like(y) * 0.03).clamp_(0, 1)


@torch.inference_mode()
def metrics(net, x, y):
    net.eval()
    z = torch.cat([net(batch)[0] for batch in x.split(128)])
    mask = y > 0
    pred = z.argmax(1)
    top5 = (z.topk(5, 1).indices == y[:, None]).any(1)
    return {
        "n": int(mask.sum()),
        "top1": round(float((pred[mask] == y[mask]).float().mean()), 5),
        "top5": round(float(top5[mask].float().mean()), 5),
        "unmapped": int((~mask).sum()),
        "high_score_unmapped": round(
            float(
                ((pred[~mask] > 0) & (z.softmax(1)[~mask].amax(1) > 0.82))
                .float()
                .mean()
            ),
            5,
        )
        if (~mask).any()
        else 0.0,
    }


def fit(args, data):
    def tensors(*keys):
        return (
            torch.from_numpy(np.concatenate([data[k + "_x"] for k in keys])).float()[
                :, None
            ]
            / 255.0,
            torch.from_numpy(np.concatenate([data[k + "_y"] for k in keys])),
        )

    x, y = tensors("svg", "atlas", "neg")
    held = tensors("svg_dev")
    av = tensors("atlas_dev")
    counts = torch.bincount(y, minlength=len(NAMES))
    if (counts == 0).any():
        raise ValueError(
            "No examples for " + repr([NAMES[i] for i, n in enumerate(counts) if not n])
        )
    weights = counts.float().pow(-0.7)
    weights[0] = 0
    weights[0] = weights[y].sum() * 0.36 / counts[0]
    draw = torch.multinomial(weights[y], args.batch * args.steps, True).reshape(
        args.steps, args.batch
    )
    net = Encoder()
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.01)
    best = -1.0
    history = []
    start = time.process_time()
    for step, ids in enumerate(draw, 1):
        net.train()
        z, _ = net(jitter(x[ids]))
        loss = F.cross_entropy(z, y[ids], label_smoothing=0.009)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        opt.param_groups[0]["lr"] = args.lr * (
            0.05 + 0.95 * np.cos(step / args.steps * np.pi / 2.0) ** 2
        )
        if step % 250 == 0 or step in (1, 50, args.steps):
            sm = metrics(net, *held)
            am = metrics(net, *av)
            score = (
                0.28 * sm["top1"]
                + 0.44 * am["top1"]
                + 0.28 * am["top5"]
                - 1.1 * am["high_score_unmapped"]
            )
            rec = {
                "step": step,
                "loss": round(loss.item(), 4),
                "svg": sm,
                "atlas": am,
                "cpu_seconds": round(time.process_time() - start, 2),
            }
            history.append(rec)
            print(rec, flush=True)
            if score > best:
                best = score
                best_step = step
                best_net = {k: v.detach().clone() for k, v in net.state_dict().items()}

    net.load_state_dict(best_net, strict=True)
    net.eval()
    args.out.parent.mkdir(exist_ok=True, parents=True)
    torch.onnx.export(
        net,
        x[:4],
        args.out,
        input_names=["pixels"],
        output_names=["logits", "embedding"],
        dynamic_axes={s: {0: "N"} for s in ("pixels", "logits", "embedding")},
        opset_version=17,
        dynamo=False,
    )
    import onnx

    model = onnx.load(str(args.out))
    model.doc_string = "Shiro glyph encoder trained on Fluent UI Icons (MIT) and OS-Atlas (Apache-2.0). See docs/glyphs.md"
    onnx.helper.set_model_props(model, {"labels": json.dumps(NAMES), "author": "Shiro"})
    onnx.checker.check_model(model)
    onnx.save(model, str(args.out))
    report = {
        "cpu_threads": 1,
        "seed": args.seed,
        "batch": args.batch,
        "learning_rate": args.lr,
        "steps": args.steps,
        "best_step": best_step,
        "train": len(y),
        "dual_geometry": bool(data["dual"]),
        "n_classes": len(NAMES),
        "n_parameters": sum(p.numel() for p in net.parameters()),
        "source_fluent_sha256": FLUENT_SHA,
        "training_samples": {k: len(data[k + "_y"]) for k in ("svg", "atlas", "neg")},
        "dev_split": "Fluent size 24 and OS-Atlas group hash modulo 10 in {8,9}; exact OS-Atlas duplicate crops removed. Unmapped labels are weak negatives, not confirmed background.",
        "history": history,
        "sha256": hashlib.sha256(args.out.read_bytes()).hexdigest(),
    }
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--cache", type=Path, default=Path("data/cache"))
    parser.add_argument(
        "--prepared", type=Path, help="Optional temporary cache of public training data"
    )
    parser.add_argument("--out", type=Path, default=Path("models/glyphs.onnx"))
    parser.add_argument(
        "--report", type=Path, default=Path("reports/glyph-training.json")
    )
    parser.add_argument("--steps", type=int, default=4100)
    parser.add_argument(
        "--native-only",
        action="store_true",
        help="Ablation without square-crop augmentation",
    )
    parser.add_argument("--batch", type=int, default=112)
    parser.add_argument("--seed", type=int, default=803)
    parser.add_argument("--lr", type=float, default=0.0033)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.prepared and args.prepared.exists():
        with np.load(args.prepared, allow_pickle=False) as z:
            data = dict(z)
        if tuple(data["names"]) != NAMES or bool(data["dual"]) == args.native_only:
            raise ValueError("Stale training cache")
    else:
        data = prepare(args.raw, args.cache, dual=not args.native_only)
        if args.prepared:
            np.savez_compressed(args.prepared, **data)
    fit(args, data)


if __name__ == "__main__":
    main()
