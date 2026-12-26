"""Geometric evaluation for viewing filmed displays. No text or commands in labels."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from scripts.open_puzzles import CC, ROOT, digest
from shira.panel import SIZE, Panel, rectify


def read(split):
    labels = json.loads(Path(f"data/panel_{split}.json").read_text("utf8"))
    use = json.loads(Path("reports/panel_training_sources.json").read_text("utf8"))[
        "credits"
    ]
    val = {i for i, d in use.items() if d["split"] == "validation"}
    train_authors = {r["url"].split("/")[4].casefold() for r in use.values()}
    file = "camera_tune.json" if split == "tune" else "monitors.json"
    for row in json.loads((ROOT / file).read_text("utf8")):
        key = row["id"]
        if split == "tune" and key not in val:
            continue
        if split == "test" and (
            key in use or row["url"].split("/")[4].casefold() in train_authors
        ):
            raise ValueError("overlap")
        buf = (ROOT / (key + ".jpg")).read_bytes()
        if digest(buf) != row["sha256"]:
            raise ValueError("image changed")
        photo = cv2.imdecode(np.frombuffer(buf, np.uint8), 1)
        points = labels[key]
        if isinstance(points, list):
            points = np.float32(points).reshape(4, 2)
        yield row, photo, points


def report(path, split):
    net = Panel(path)
    details = {}
    times = []
    for row, im, q in read(split):
        t = time.perf_counter()
        z = net.estimate(im)
        times.append((time.perf_counter() - t) * 1000)
        d = {k: row[k] for k in ("author", "url", "sha256")}
        d["predicted"] = np.round(z.quad * SIZE, 1).tolist()
        d["accepted"] = z.trusted()
        d["agreement"] = round(z.agreement, 4)
        d["mass"] = round(z.mass, 4)
        if isinstance(q, str):
            d["kind"] = q
        else:
            d["kind"] = "visible"
            d["max_corner_error"] = round(
                float(np.linalg.norm(z.quad * SIZE - q, axis=-1).max()), 3
            )
        details[row["id"]] = d
    hits = [r for r in details.values() if r["kind"] == "visible"]
    errors = np.array([r["max_corner_error"] for r in hits])
    auto = np.array([r["accepted"] for r in hits])
    extra = {}
    for reason in ("absent", "partial", "digital", "screenshot"):
        rows = [r for r in details.values() if r["kind"] == reason]
        if rows:
            extra[reason] = {
                "n": len(rows),
                "accepted": sum(r["accepted"] for r in rows),
            }
    return {
        "model_sha256": digest(path.read_bytes()),
        "split": split,
        "license": CC,
        "visible": len(hits),
        "auto": int(sum(auto)),
        "all4_lt_8px": int((errors < 8).sum()),
        "auto_lt_8px": int(((errors < 8) & auto).sum()),
        "all4_lt_16px": int((errors < 16).sum()),
        "auto_lt_16px": int(((errors < 16) & auto).sum()),
        "median_max_error": round(float(np.median(errors)), 3),
        "other": extra,
        "ms_p50_p95": np.quantile(times, [0.5, 0.95]).round(3).tolist(),
        "details": details,
    }


def compare(model1, model2, split, keys, output):
    """Plot the two estimated polygons for each independent labelled example."""
    from PIL import Image, ImageDraw, ImageFont

    a, b = Panel(model1), Panel(model2)
    bg = Image.new("RGB", (1320, 160 + 366 * len(keys)), "#101921")
    draw = ImageDraw.Draw(bg)

    def line(x, y, s, size=18, c="#f1f6fb", bold=False):
        path = "DejaVuSans" + ("-Bold" if bold else "") + ".ttf"
        draw.text((x, y), s, font=ImageFont.truetype(path, size), fill=c)

    line(36, 20, "ШИРО    /    КАМЕРА", 16, "#67e6cb", True)
    line(36, 49, "Где заканчивается экран", 32, bold=True)
    line(36, 100, "01    Обучение на проекциях", 20, "#ffb085", True)
    line(458, 100, "02    После реальных фото", 20, "#67e6cb", True)
    line(880, 100, "03    Вид после выравнивания", 20, bold=True)
    for row, im, q in read(split):
        if row["id"] not in keys:
            continue
        i = keys.index(row["id"])
        y = 140 + i * 366

        def block(im, x, top, overlay=None):
            photo = Image.fromarray(im[:, :, ::-1].copy())
            photo.thumbnail((400, 252), Image.Resampling.LANCZOS)
            xx = x + (400 - photo.width) // 2
            yy = top + (252 - photo.height) // 2
            bg.paste(photo, (xx, yy))
            if overlay is not None:
                z, c = overlay
                points = [
                    tuple(map(float, p * [photo.width, photo.height] + [xx, yy]))
                    for p in z.quad
                ]
                draw.line(points + [points[0]], fill="#000000", width=5)
                draw.line(points + [points[0]], fill=c, width=3)
                for u, v in points:
                    draw.ellipse((u - 4, v - 4, u + 4, v + 4), c, outline="#000000")

        for net, x, c in [(a, 36, "#ffab78"), (b, 458, "#67e6cb")]:
            z = net.estimate(im)
            block(im, x, y, (z, c))
            maxerr = np.linalg.norm(z.quad * SIZE - q, axis=1).max()
            line(x, y + 258, f"Ошибка худшего угла   {maxerr:.1f} пкс", 17, c, True)
        if z.trusted():
            crop, _ = rectify(im, z.quad, 640)
            block(crop, 880, y)
            line(880, y + 258, "Углы приняты автоматически", 17, "#67e6cb")
        else:
            line(905, y + 92, "Нужна ручная разметка", 21, "#ffbf8f", True)
            line(905, y + 130, "Автоматическая рамка отклонена", 17, "#c3cfdd")
        line(
            36,
            y + 297,
            "©  "
            + row["author"]
            + "    ·    "
            + row["url"]
            + "    ·    CC BY 2.0    ·    Масштаб, рамки и перспектива изменены",
            14,
            "#b6c5d1",
        )
        draw.line((36, y + 336, 1280, y + 336), fill="#364552", width=1)
    line(
        36,
        bg.height - 43,
        "Координаты приведены к входу сети 256 × 160.    Лицензия фотографий    https://creativecommons.org/licenses/by/2.0/",
        16,
        "#b6c5d1",
    )
    bg.save(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, default=Path("models/panel.onnx"))
    p.add_argument("--split", choices=["tune", "test"], default="test")
    p.add_argument("--out", type=Path, default=Path("reports/panel_photos.json"))
    args = p.parse_args()
    cv2.setNumThreads(1)
    metrics = report(args.model, args.split)
    args.out.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", "utf8"
    )
    metrics.pop("details")
    print(metrics)
