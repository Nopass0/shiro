"""Frozen icon models on new composite Office Web panels and Russian requests."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from bench.glyph_eval import center, old_box, stats
from bench.glyph_scenes import inside
from shira.glyph_dense import dense_candidates
from shira.glyphs import Glyphs
from shira.icons import LABELS, Icons
from shira.policy import Policy

# Independent hand-written test requests. No runtime import of this table.
QUERIES = {
    "search": "Вызови поиск на панели.",
    "save": "Сохрани результат.",
    "delete": "Удали выбранный файл.",
    "close": "Закрой текущее окно.",
    "menu": "Разверни главное меню.",
    "home": "Перейди на главную страницу.",
    "settings": "Покажи настройки программы.",
    "folder": "Открой папку.",
    "profile": "Перейди в мой профиль.",
    "download": "Скачай документ.",
    "print": "Распечатай страницу.",
    "help": "Где кнопка справки?",
    "notification": "Открой уведомления.",
    "undo": "Вернись на шаг назад.",
    "redo": "Повтори последнее действие.",
    "copy": "Скопируй выделенное.",
    "paste": "Вставь содержимое буфера.",
    "new": "Нажми на плюсик.",
    "calendar": "Покажи календарь.",
    "camera": "Найди значок камеры.",
    "mail": "Открой почту.",
    "lock": "Нажми на замочек.",
    "volume": "Где здесь громкость?",
    "play": "Запусти воспроизведение.",
}


def panel(rng, image, names, gallery, size, dark):
    h, w = image.shape[:2]
    columns = int(rng.choice((4, 6, 12)))
    width = columns * 44
    height = (12 // columns) * 40
    offx = int(rng.integers(14, w - width - 12))
    offy = int(rng.integers(14, h - height - 12))
    board = image[offy : offy + height, offx : offx + width]
    bg, fg = (
        ((55, 44, 35), (255, 250, 238)) if dark else ((249, 247, 244), (90, 65, 47))
    )
    cv2.addWeighted(board, 0.12, np.full_like(board, bg), 0.88, 0.0, dst=board)
    cv2.rectangle(board, (0, 0), (width - 1, height - 1), (114, 127, 139), 1)
    boxes = []
    refs = []
    for i, name in enumerate(names):
        x = offx + 22 + 44 * (i % columns) + int(rng.integers(-2, 3))
        y = offy + 20 + 40 * (i // columns) + int(rng.integers(-2, 3))
        pool = gallery[name]
        j = int(rng.integers(0, len(pool)))
        refs.append(pool[(j + 1) % len(pool)])
        side = round(size * 32 / 26)
        left, top = x - side // 2, y - side // 2
        alpha = (
            cv2.resize(pool[j], (side, side), interpolation=cv2.INTER_AREA).astype(
                np.float32
            )[:, :, None]
            / 255.0
        )
        patch = image[top : top + side, left : left + side]
        patch[:] = np.rint((1 - alpha) * patch + alpha * np.asarray(fg))
        boxes.append((x - 16, y - 16, x + 16, y + 16))
    return boxes, refs


def evaluate(args, data):
    latency = []
    old = Icons(args.models / "icons.onnx", threads=1)
    policy = Policy(args.models / "policy.npz")
    new = Glyphs(args.models)
    held = data["svg_dev_x"]
    labels = data["svg_dev_y"]
    gallery = {name: held[labels == LABELS.index(name)] for name in QUERIES}
    assert all(len(v) > 1 for v in gallery.values())
    rng = np.random.default_rng(5823)
    total = Counter()
    sizes = {s: Counter() for s in (10, 14, 20)}
    for seq in range(6):
        order = rng.permutation(list(QUERIES))
        for k, frame in enumerate((3, 17, 28, 39)):
            names = order[(k % 2) * 12 : (k % 2 + 1) * 12]
            size = (10, 14, 20)[(seq + k) % 3]
            image = cv2.imread(str(args.office / f"train{seq}" / f"{frame:04d}.png"))
            if image is None:
                raise FileNotFoundError("Office Web training frames missing")
            h, w = image.shape[:2]
            boxes, refs = panel(rng, image, names, gallery, size, bool(k // 2))
            baseline = [node for node, _ in old(image)]
            points = [center(old_box(v, w, h)) for v in baseline]
            start = time.process_time_ns()
            items = dense_candidates(new, image) if args.dense else new(image)
            latency.append((time.process_time_ns() - start) / 1.0e6)
            clean = cv2.cvtColor(np.stack(refs).reshape(-1, 32), cv2.COLOR_GRAY2BGR)
            views = new.describe(
                clean, [(0, i * 32, 32, (i + 1) * 32) for i in range(len(refs))]
            )
            results = Counter()
            for name, box, ref in zip(names, boxes, views, strict=True):
                results["n"] += 1
                results["covered_old"] += int(any(inside(box, p) for p in points))
                results["covered_new"] += int(any(inside(box, v.point) for v in items))
                for kind, query in (("ru", QUERIES[name]), ("canonical", name)):
                    i, _ = policy.point(query, baseline)
                    results[f"old_{kind}_at_1"] += int(
                        i is not None and inside(box, points[i])
                    )
                    ranked = new.rank(query, items)
                    for limit in (1, 5):
                        results[f"new_{kind}_at_{limit}"] += int(
                            any(inside(box, v.point) for _, v in ranked[:limit])
                        )
                matches = sorted(items, key=ref.similarity, reverse=True)
                for limit in (1, 5):
                    results[f"alternate_drawing_at_{limit}"] += int(
                        any(inside(box, v.point) for v in matches[:limit])
                    )
            sizes[size].update(results)
            total.update(results)
    return {
        "scope": "Post-freeze diagnostic, not a hidden benchmark. Each of 24 fictional Office Web train scenes has one 12-button translucent panel. 24 Russian requests are hand-authored examples. Background controls may be plausible alternatives and count as misses. Drawing references use another held variant of the same class. No OCR, no panel geometry passed to either model.",
        "seed": 5823,
        "scenes": 24,
        "unique_requests": len(QUERIES),
        "frozen": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (
                args.models / "glyphs.onnx",
                Path("shira/glyphs.py"),
                Path("shira/glyph_contours.py"),
                Path("shira/glyph_vocab.py"),
            )
        },
        "selection": "dense" if args.dense else "default",
        "dense_development_set": True,
        "latency_cpu_ms": stats(latency),
        "all": total,
        "by_size": sizes,
    }


if __name__ == "__main__":
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--office", type=Path, default=Path("/dev/shm/office-web"))
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--prepared", type=Path)
    p.add_argument("--dense", action="store_true")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.prepared:
        with np.load(a.prepared, allow_pickle=False) as z:
            corpus = {k: z[k] for k in ("svg_dev_x", "svg_dev_y")}
    else:
        from bench.train_glyphs import prepare

        corpus = prepare(Path("data/raw"), Path("data/cache"))
    report = evaluate(a, corpus)
    if a.dense:
        report["frozen"]["glyph_dense.py"] = hashlib.sha256(
            Path("shira/glyph_dense.py").read_bytes()
        ).hexdigest()
    if not a.out:
        a.out = Path(
            "reports/glyph-dense.json" if a.dense else "reports/glyph-transfer.json"
        )
    a.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(report["all"])
