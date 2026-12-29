"""Evaluate pixel suggestions inside stock Win32 common dialogs.

Only aggregate metrics leave the temporary directory. File dialogs are closed
with Cancel. Successful point tests never invoke Open, Save or Replace.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import tempfile
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from bench.window_dialog import MODELS, ROOT, locked
from bench.window_search import evaluate as search_evaluate
from bench.window_select import require_freeze
from shira.read_target import Word
from shira.window_control import WindowControl
from shira.window_locale import WindowLocale
from shira.window_point import WindowPoint
from shira.window_select import WindowSelect

DIGITS = ("248", "284", "428", "824", "482", "842")
SCALES = (100, 125)
ROLES = ("entry", "check", "radio", "find", "cancel", "file", "select", "primary")
DIALOGS = ("find", "replace", "open", "save_as")
# Only these unambiguous roles can be checked with window-local messages.
ACTIVE = frozenset(("entry", "check", "radio", "find", "file", "select"))


def name(ru, k):
    return ("Лотос" if ru else "Pivot") + " " + DIGITS[k] + ".txt"


@dataclass(frozen=True)
class Task:
    page: int
    index: int
    kind: str
    key: int
    box: tuple

    def query(self, ru, system_ru):
        if self.kind == "file":
            filename = name(ru, self.key)
            return (
                f"Выбери файл «{filename}»" if ru else f'Select the file "{filename}"'
            )
        eng = {
            "entry": ("Find what", "Replace with", "File name"),
            "check": ("Match whole word only", "Match case"),
            "radio": ("Up", "Down"),
            "find": ("Find next",),
            "cancel": ("Cancel",),
            "select": ("Files of type" if self.page == 2 else "Save as type",),
            "primary": ("Open", "Save"),
        }
        rus = {
            "entry": ("Образец", "Заменить на", "Имя файла"),
            "check": ("Только слово целиком", "С учетом регистра"),
            "radio": ("Вверх", "Вниз"),
            "find": ("Найти далее",),
            "cancel": ("Отмена",),
            "select": ("Тип файлов",),
            "primary": ("Открыть", "Сохранить"),
        }
        button = (rus if system_ru else eng)[self.kind][self.key]
        if ru:
            noun = {
                "entry": "поле",
                "check": "флажок",
                "radio": "переключатель",
                "select": "стрелку списка",
            }.get(self.kind, "кнопку")
            return f"Покажи {noun} «{button}»"
        noun = {
            "entry": "field",
            "check": "checkbox",
            "radio": "radio button",
            "select": "dropdown arrow",
        }.get(self.kind, "button")
        return f'Click the "{button}" {noun}'

    def inside(self, p):
        if p is None:
            return False
        x, y = p
        l, t, r, b = self.box
        return l <= x < r and t <= y < b


def temporary_parent():
    if os.name == "nt":
        return None
    prefix = os.environ.get("WINEPREFIX")
    if not prefix or not os.environ.get("DISPLAY"):
        raise RuntimeError("Use an isolated Wine prefix and display")
    return Path(prefix) / "drive_c"


def build(root):
    cc = shutil.which("x86_64-w64-mingw32-gcc") or (
        shutil.which("gcc") if os.name == "nt" else None
    )
    if not cc:
        raise RuntimeError("MinGW gcc is required")
    exe = root / "system.exe"
    subprocess.run(
        [
            cc,
            "-std=c11",
            "-Wall",
            "-Wextra",
            "-O2",
            "-municode",
            "-finput-charset=UTF-8",
            str(ROOT / "bench/window_system.c"),
            "-lcomdlg32",
            "-lcomctl32",
            "-lgdi32",
            "-lole32",
            "-loleacc",
            "-loleaut32",
            "-luuid",
            "-o",
            str(exe),
        ],
        check=True,
        timeout=70,
    )
    return exe


def invoke(exe, working, ru, replay=False):
    language = "ru" if ru else "en"
    args = [str(exe), language]
    env = os.environ.copy()
    if os.name != "nt":
        args.insert(0, "wine")
        locale = "ru_RU.UTF-8" if ru else "en_US.UTF-8"
        env.update(LC_ALL=locale, LANG=locale)
    if replay:
        args.append("clicks.tsv")
    subprocess.run(args, cwd=working, env=env, check=True, timeout=70)


def prepare(exe, working, ru):
    folder = working / "fixture"
    folder.mkdir(parents=True, exist_ok=False)
    for k in range(6):
        (folder / name(ru, k)).touch(exist_ok=False)
    invoke(exe, working, ru)
    tasks = defaultdict(list)
    for line in (working / "layout.tsv").read_text(encoding="ascii").splitlines():
        page, index, kind, key, *points = line.split("\t")
        if kind not in ROLES or len(points) != 4:
            raise ValueError("Unknown role or bad bounds")
        item = Task(int(page), int(index), kind, int(key), tuple(map(int, points)))
        tasks[item.page].append(item)
    facts = [
        tuple(map(int, row.split()))
        for row in (working / "facts.tsv").read_text().splitlines()
    ]
    if set(tasks) != set(range(4)) or [r[0] for r in facts] != list(range(4)):
        raise RuntimeError("Missing common dialog")
    return tasks, facts


def load_image(root, page):
    path = root / f"image{page}.bmp"
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.std() < 3:
        raise ValueError(f"Missing visible dialog pixels on page {page}")
    return image


def rescale(frame, scale):
    if scale == 100:
        return frame
    return cv2.resize(
        frame, None, fx=scale / 100, fy=scale / 100, interpolation=cv2.INTER_LINEAR
    )


def source_point(point, source, view):
    x, y = point
    h, w = source.shape[:2]
    vh, vw = view.shape[:2]
    return min(w - 1, int((x + 0.5) * w / vw)), min(h - 1, int((y + 0.5) * h / vh))


def replay_points(exe, working, ru, attempts):
    # Order matters for repeated queries of the same target.
    attempts.sort(key=lambda item: item[0].page)
    txt = "".join(f"{t.page}\t{t.index}\t{p[0]}\t{p[1]}\n" for t, p, _ in attempts)
    (working / "clicks.tsv").write_text(txt, encoding="ascii")
    invoke(exe, working, ru, True)
    if (working / "layout.tsv").read_bytes() != (working / "replay.tsv").read_bytes():
        raise RuntimeError("Native client geometry changed between render and replay")
    rows = (working / "events.tsv").read_text(encoding="ascii").splitlines()
    for line, (task, point, record) in zip(rows, attempts, strict=True):
        page, index, success = map(int, line.split())
        if (page, index) != (task.page, task.index) or success not in (-1, 0, 1):
            raise RuntimeError("Bad replay sequence")
        if record is None:
            if success != 1:
                raise RuntimeError(
                    f"Control self-test failed for {task.kind} on page {task.page}"
                )
        else:
            if success < 0:
                raise RuntimeError("Refused action reached active replay list")
            record["action"] = bool(success)
    expected = {name(ru, k) for k in range(6)}
    actual = {
        p.name
        for p in (working / "fixture").iterdir()
        if p.is_file() and p.stat().st_size == 0
    }
    if expected != actual or len(list((working / "fixture").iterdir())) != 6:
        raise RuntimeError("Fixture file set changed")


def aggregate(rows):
    active = [r for r in rows if r["kind"] in ACTIVE]
    offered = [r for r in active if r["offered"]]
    return {
        "n": len(rows),
        "inside": sum(r["inside"] for r in rows),
        "offered": sum(r["offered"] for r in rows),
        "offered_inside": sum(r["offered"] and r["inside"] for r in rows),
        "active": len(active),
        "acted": sum(r["action"] for r in active),
        "active_offered": len(offered),
        "offered_acted": sum(r["action"] for r in offered),
    }


def group(rows, key):
    return {
        v: aggregate([r for r in rows if r[key] == v])
        for v in sorted({r[key] for r in rows})
    }


def visibility(working, ru, tasks, facts):
    """Inspect capture and recognition *after* replay. Keep only counters.

    The primary scores always use PrintWindow. Only the separate own-client
    trials use a window-local DC and never see these measured bounds.
    No image, text, path, OCR transcript or control bounds are exported.
    """
    diagnostic = WindowControl(MODELS)
    visible = {}
    for stem in ("image", "full", "child", "surface", "wmprint"):
        stats = Counter()
        for page in [2, 3]:
            path = working / f"{stem}{page}.bmp"
            if not path.is_file():
                continue
            im = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
            if im is None:
                continue
            stats["views"] += 1
            if stem in {"child", "wmprint"}:
                stats["list_has_contrast"] += int(np.ptp(im) >= 55)
                stats["list_dark_pixels"] += int(np.count_nonzero(im[:, :, 1] < 145))
            else:
                x, y = facts[page][4:6]
                bounds = working / f"child{page}.bmp"
                if bounds.is_file():
                    child = cv2.imdecode(
                        np.fromfile(bounds, dtype=np.uint8), cv2.IMREAD_COLOR
                    )
                    if child is not None:
                        crop = im[y : y + child.shape[0], x : x + child.shape[1]]
                        if crop.size:
                            stats["list_has_contrast"] += int(np.ptp(crop) >= 55)
                            stats["list_dark_pixels"] += int(
                                np.count_nonzero(crop[:, :, 1] < 145)
                            )
            dx, dy = facts[page][4:6] if stem in {"child", "wmprint"} else (0, 0)
            rows = [t for t in tasks[page] if t.kind == "file"]
            labels = diagnostic._edits(im, lambda: False)
            for item in rows:
                l, t, r, b = item.box
                l, r = l - dx, r - dx
                t, b = t - dy, b - dy
                stats["labels"] += 1
                if not (0 <= l < r <= im.shape[1] and 0 <= t < b <= im.shape[0]):
                    continue
                patch = cv2.cvtColor(im[t:b, l:r], cv2.COLOR_BGR2GRAY)
                stats["inside"] += 1
                stats["contrast"] += int(np.ptp(patch) >= 55)
                stats["ink"] += int(np.count_nonzero(patch < 145) >= 20)
                words = [
                    word
                    for (word, _), (x, y) in zip(labels.words, labels.points)
                    if l <= x < r and t <= y < b
                ]
                expected = Word.parse(name(ru, item.key))
                stats["ocr"] += int(bool(words))
                stats["digits"] += int(any(w.digit == expected.digit for w in words))
                stats["full_name"] += int(any(w.look == expected.look for w in words))
                stats["stem"] += int(any(w.look == expected.look[:-3] for w in words))
        visible[stem] = dict(stats)
    diagnostic.clear()
    return {
        "shell_names_with_extension": sum(f[3] for f in facts),
        "file_observations": visible,
        "list_ready": {
            "views": len(facts[2:]),
            "probes": [row[6] for row in facts[2:]],
            "visible": sum(row[7] for row in facts[2:]),
            "initialization_ms": [row[8] for row in facts[2:]],
        },
    }


CAPTIONS = (
    "Образец",
    "Что",
    "Найти",
    "Что найти",
    "Поиск",
    "Искать",
    "Заменить на",
    "Чем",
    "Замена",
    "Заменить",
    "На",
    "Find what",
    "Replace with",
)


def label_diagnostics(working, tasks, facts, ru):
    """After scoring, run a fixed matrix of explicit role descriptions.

    No label is inferred from the expected coordinates. Never select the best
    variant for primary scoring. Distinguish wrong-field from non-field errors.
    """
    engine = WindowControl(MODELS)
    summary = {}
    for page in (0, 1):
        entries = [item for item in tasks[page] if item.kind == "entry"]
        image = load_image(working, page)
        for task in entries:
            desc = "replace" if task.key else "find"
            if ru:
                labels = CAPTIONS[6:11] if task.key else CAPTIONS[:6]
            else:
                labels = (CAPTIONS[11 + task.key],)
            results = summary.setdefault(desc, {})
            for label in labels:
                row = results.setdefault(label, Counter())
                row["visible_forms"] += int(
                    bool(facts[page][9] & (1 << CAPTIONS.index(label)))
                )
                for scale in SCALES:
                    frame = rescale(image, scale)
                    query = (
                        f"Покажи поле «{label}»" if ru else f'Click the "{label}" field'
                    )
                    suggestion = engine.suggest(frame, query, threshold=0)
                    point = (
                        source_point(suggestion.point, image, frame)
                        if suggestion
                        else None
                    )
                    hit = task.inside(point)
                    offered = bool(
                        suggestion
                        and suggestion.confidence >= engine.base.scorer.threshold
                    )
                    row["n"] += 1
                    row["inside"] += int(hit)
                    row["offered"] += int(offered)
                    row["correct"] += int(offered and hit)
                    row["wrong_field"] += int(
                        offered and not hit and any(t.inside(point) for t in entries)
                    )
                    row["outside_fields"] += int(
                        offered
                        and not hit
                        and not any(t.inside(point) for t in entries)
                    )
    engine.clear()
    return summary


def translation_probe(working, tasks):
    """Read-only alternate descriptions. No extra mouse input is dispatched."""
    result = {}
    for label, engine in (
        ("before", WindowSelect(MODELS)),
        ("after", WindowLocale(MODELS)),
    ):
        positive = Counter()
        negatives = Counter()
        for page in (0, 1):
            source = load_image(working, page)
            for scale in SCALES:
                image = rescale(source, scale)
                for requested, queries in (
                    (
                        0,
                        (
                            "Покажи поле «Что»",
                            "Покажи поле поиска",
                            'Click the "Find what" field',
                        ),
                    ),
                    (
                        1,
                        (
                            "Покажи поле «Чем»",
                            "Покажи поле замены",
                            'Click the "Replace with" field',
                        ),
                    ),
                ):
                    expected = next(
                        (
                            v
                            for v in tasks[page]
                            if v.kind == "entry" and v.key == requested
                        ),
                        None,
                    )
                    for query in queries:
                        hint = engine.suggest(image, query)
                        if expected is None:
                            negatives["n"] += 1
                            negatives["offered"] += int(hint is not None)
                        else:
                            pt = (
                                source_point(hint.point, source, image)
                                if hint
                                else None
                            )
                            positive["n"] += 1
                            positive["offered"] += int(hint is not None)
                            positive["correct"] += int(expected.inside(pt))
        result[label] = {"known": dict(positive), "missing_replace": dict(negatives)}
    return result


def tree_hint(request, entries, complete):
    """Exact Unicode comparison only. Refuse clipped, hidden or ambiguous names.

    Under no circumstances does this preview supply a click or strip an
    extension. A stem is an independent explicit request in this experiment.
    """
    if not complete or not request or len(entries) > 128:
        return None
    matching = [row for row in entries if row[0] == request]
    if len(matching) != 1:
        return None
    _, visible, (l, t, r, b) = matching[0]
    if not visible or l < 0 or t < 0 or r - l < 8 or b - t < 5:
        return None
    return ((l + r) // 2, (t + b) // 2)


def tree_trials(working, tasks, ru):
    """MSAA list-item names and bounds, scored once per original dialog.

    Entries are strictly private and transient. The model and replay code
    never receive their text or suggested points.
    """
    result = Counter()
    for page in (2, 3):
        rows = (working / f"tree{page}.tsv").read_text(encoding="utf-8").splitlines()
        status, n, total = rows.pop().split("\t")
        complete = status == "COMPLETE" and int(n) == int(total)
        entries = []
        for line in rows:
            p, visible, l, t, r, b, label = line.split("\t")
            if int(p) != page or visible not in {"0", "1"}:
                raise ValueError("Unexpected MSAA entry")
            entries.append((label, visible == "1", tuple(map(int, (l, t, r, b)))))
        result["views"] += 1
        result["complete_views"] += int(complete)
        result["child_count"] += max(0, int(n))
        result["obtained"] += max(0, int(total))
        result["entries"] += len(entries)
        result["visible_entries"] += sum(int(visible) for _, visible, _ in entries)
        for task in tasks[page]:
            if task.kind != "file":
                continue
            full = name(ru, task.key)
            for kind, request in (("full", full), ("stem", full[:-4])):
                point = tree_hint(request, entries, complete)
                result[kind + "_n"] += 1
                result[kind + "_offered"] += int(point is not None)
                result[kind + "_inside"] += int(task.inside(point))
        for absent in ("Pivot 285", "Лотос 285", "Pivot 82.txt", "Лотос 82.txt"):
            result["absent"] += 1
            result["false_accept"] += int(
                tree_hint(absent, entries, complete) is not None
            )
    return dict(result)


def screen_trials(working, page, items, ru, engine, attempts):
    """Separate, unobscured own-client capture. Never backfill primary scores.

    Try both the full file name and the stem, even when extensions are visible.
    Use the same model for both. Only client pixels and queries reach it.
    """
    if page < 2:
        return []
    path = working / f"surface{page}.bmp"
    if not path.is_file():
        return []
    im = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if im is None or im.std() < 3:
        return []
    rows = []
    for scale in SCALES:
        frame = rescale(im, scale)
        engine.clear()
        for t in items:
            if t.kind != "file":
                continue
            for label in ("stem", "full"):
                query = t.query(ru, ru)
                if label == "stem":
                    query = query.replace(".txt", "")
                hint = engine.suggest(frame, query, threshold=0.0)
                pt = source_point(hint.point, im, frame) if hint else None
                row = {
                    "kind": t.kind,
                    "label": label,
                    "lang": "ru" if ru else "en",
                    "inside": t.inside(pt),
                    "offered": bool(
                        hint and hint.confidence >= engine.base.scorer.threshold
                    ),
                    "action": False,
                }
                rows.append(row)
                if row["inside"]:
                    attempts.append((t, pt, row))
    return rows


def measure(exe, working, ru, engines):
    tasks, facts = prepare(exe, working, ru)
    rows = []
    attempts = []
    negatives = Counter()
    local = []
    for page, items in sorted(tasks.items()):
        system_ru = bool(facts[page][1])
        original = load_image(working, page)
        height, width = original.shape[:2]
        for task in items:
            l, t, r, b = task.box
            if not 0 <= l < r <= width or not 0 <= t < b <= height:
                raise RuntimeError(f"Invalid bounds of {task.kind} on page {page}")
            if task.kind in ACTIVE:
                attempts.append((task, ((l + r) // 2, (t + b) // 2), None))
        for scale in SCALES:
            frame = rescale(original, scale)
            for model, engine in engines.items():
                engine.clear()
                for j, task in enumerate(items):
                    query = task.query(ru, system_ru)
                    stamp = time.perf_counter_ns()
                    hint = engine.suggest(frame, query, threshold=0)
                    ms = (time.perf_counter_ns() - stamp) * 1e-6
                    threshold = getattr(engine, "base", engine).scorer.threshold
                    point = source_point(hint.point, original, frame) if hint else None
                    record = {
                        "model": model,
                        "scale": scale,
                        "lang": "ru" if ru else "en",
                        "dialog": DIALOGS[page],
                        "kind": task.kind,
                        "inside": task.inside(point),
                        "offered": bool(hint and hint.confidence >= threshold),
                        "action": False,
                        "ms": ms,
                        "first": j == 0,
                    }
                    rows.append(record)
                    if record["inside"] and task.kind in ACTIVE:
                        attempts.append((task, point, record))
                missing = (
                    "Покажи поле «Закладка»" if ru else 'Click the "Bookmark" field'
                )
                if page >= 2:
                    missing = (
                        "Выбери файл «Лотос 882.txt»"
                        if ru
                        else 'Select the file "Pivot 882.txt"'
                    )
                negatives[model] += int(engine.suggest(frame, missing) is not None)
        local.extend(
            screen_trials(working, page, items, ru, engines["control"], attempts)
        )
    replay_points(exe, working, ru, attempts)
    return (
        rows,
        negatives,
        {
            "visibility": visibility(working, ru, tasks, facts),
            "own_client_file_trials": group(local, "label"),
            "msaa_preview_no_input": tree_trials(working, tasks, ru),
            "entry_variants_no_input": label_diagnostics(working, tasks, facts, ru),
            "alias_preview_no_input": translation_probe(working, tasks),
            "system_locale": ["ru" if row[1] else "en_or_other" for row in facts],
            "dpi": [row[2] for row in facts],
            "targets": dict(Counter(t.kind for row in tasks.values() for t in row)),
        },
    )


def evaluate(out):
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("Output directory must be empty")
    cv2.setNumThreads(1)
    report = {
        "case": "fresh permutations, adaptive list visibility v1",
        "platform": platform.system(),
        "version": platform.version(),
        "renderer": "Windows" if os.name == "nt" else "Wine",
        "control_freeze": locked(),
        "select_freeze": require_freeze(),
        "threshold": 0.8,
        "locale_code": hashlib.sha256(
            (ROOT / "shira/window_locale.py").read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest(),
        "capture": "primary PrintWindow, separate visible own-client DC trials",
        "system_files": {
            "fixture": hashlib.sha256(
                (ROOT / "bench/window_system.c").read_bytes().replace(b"\r\n", b"\n")
            ).hexdigest(),
            "measurement": hashlib.sha256(
                Path(__file__).read_bytes().replace(b"\r\n", b"\n")
            ).hexdigest(),
        },
        "roles_checked_by_event": sorted(ACTIVE),
        "roles_point_only": ["cancel", "primary"],
        "stream_scales_percent": list(SCALES),
        "forms": {},
    }
    rows = []
    negatives = Counter()
    engines = {
        "base": WindowPoint(MODELS),
        "control": WindowControl(MODELS),
        "select": WindowSelect(MODELS),
        "locale": WindowLocale(MODELS),
    }
    with tempfile.TemporaryDirectory(
        dir=temporary_parent(), prefix="ShiroFixture-"
    ) as tmp:
        workspace = Path(tmp)
        exe = build(workspace)
        for ru in [False, True]:
            lang = "ru" if ru else "en"
            items, neg, info = measure(exe, workspace / lang, ru, engines)
            rows.extend(items)
            negatives.update(neg)
            report["forms"][lang] = info
    for name in engines:
        subset = [r for r in rows if r["model"] == name]
        report[name] = {
            "all": aggregate(subset),
            "by_dialog": group(subset, "dialog"),
            "by_role": group(subset, "kind"),
            "by_stream_scale": group(subset, "scale"),
            "by_instruction": group(subset, "lang"),
            "absent": {"n": 8 * len(SCALES), "offered": negatives[name]},
            "latency_ms": {
                k: round(
                    float(np.median([r["ms"] for r in subset if r["first"] == first])),
                    3,
                )
                for k, first in (("first", True), ("other", False))
            },
        }
        print(name, report[name]["all"])
    report["search_forms"] = search_evaluate()
    print(
        "Search panels",
        report["search_forms"]["locale"]["all"],
        report["search_forms"]["locale"]["absent"],
    )
    (out / "report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    if set(report["control"]["by_role"]) != set(ROLES):
        raise SystemExit("Common dialogs did not expose all expected control roles")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    evaluate(p.parse_args().out)
