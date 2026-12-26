"""One-thread OCR comparison on synthetic local Chromium traces only."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import tempfile
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from bench.office_web import Teacher
from shira.printnet import PrintReader
from shira.quick_ocr import QuickIndex, QuickReader
from shira.watch import Index

ROOT = Path("/dev/shm/office-web")
MODELS = {
    "display": Path("models/display.onnx"),
    "print": Path("models/glyph_check.onnx"),
}
TRAIN = ("train0", "train2", "train5")
DEV = ("probe1", "probe2")
TOKEN = re.compile("[а-яёa-z0-9]+", re.IGNORECASE)
DATE = re.compile(r"(?<!\d)(\d{1,2})\s+([а-яё]{3,12}),?\s+(\d{2})[:\s]?(\d{2})(?!\d)")


def dynamic(path):
    """Convert only the one-channel PixelUnshuffle(2) of this CTC architecture."""
    import onnx

    model = onnx.load(path)
    g = model.graph
    first = g.node[:5]
    if (
        len(g.input) != 1
        or len(g.output) != 1
        or g.input[0].name != "ink"
        or [d.dim_value for d in g.input[0].type.tensor_type.shape.dim[1:]]
        != [1, 32, 192]
        or [n.op_type for n in first]
        != ["Constant", "Reshape", "Transpose", "Constant", "Reshape"]
        or list(first[2].attribute[0].ints) != [0, 1, 3, 5, 2, 4]
        or onnx.numpy_helper.to_array(first[0].attribute[0].t).tolist()
        != [-1, 1, 16, 2, 96, 2]
        or onnx.numpy_helper.to_array(first[3].attribute[0].t).tolist()
        != [-1, 4, 16, 96]
    ):
        raise ValueError("Unexpected layout of the fixed-width reader.")
    op = onnx.helper.make_node(
        "SpaceToDepth", ["ink"], [first[-1].output[0]], blocksize=2
    )
    del g.node[:5]
    g.node.insert(0, op)
    g.input[0].type.tensor_type.shape.dim[3].dim_param = "width"
    g.output[0].type.tensor_type.shape.dim[1].dim_param = "steps"
    model.producer_name = "Shiro"
    model.doc_string = (
        "Shiro convolutional screen reader. Dynamic widths divisible by four."
    )
    onnx.checker.check_model(model)
    return model.SerializeToString()


# Offline evaluation only. No DOM text, goals or labels go to either reader.
VISIBLE = r"""() => {
    function visible(node,r) {
        if(!r || r.width<1 || r.height<5 || r.left<0 || r.top<0 || r.right>innerWidth || r.bottom>innerHeight)return false;
        const hit=document.elementFromPoint((r.left+r.right)/2,(r.top+r.bottom)/2);
        if(!hit || !(node===hit||node.contains(hit)||node.closest("label")?.contains(hit)))return false;
        for(let p=node.parentElement;p;p=p.parentElement){
            const cs=getComputedStyle(p);
            if(cs.visibility==='hidden'||Number(cs.opacity)===0)return false;
            if(cs.overflowX==="visible"&&cs.overflowY==="visible")continue;
            const f=p.getBoundingClientRect();
            if((cs.overflowX!=="visible"&&(r.left<f.left-1||r.right>f.right+1))
               ||(cs.overflowY!=="visible"&&(r.top<f.top-1||r.bottom>f.bottom+1)))return false;
        }
        return true;
    }
    const scope=document.querySelector("dialog[open]")||document.body;
    const tree=document.createTreeWalker(scope,NodeFilter.SHOW_TEXT);
    const range=document.createRange(),words=[],dates=[],fields=[];
    const rec=(r,t)=>[r.left,r.top,r.right,r.bottom,t];
    while(tree.nextNode()) {
        const n=tree.currentNode;
        const item=n.parentElement;
        if(!item||item.closest("script,style,textarea,svg")||!item.getClientRects().length)continue;
        for(const m of n.nodeValue.matchAll(/[а-яёa-z0-9]+/gi)){
            range.setStart(n,m.index);range.setEnd(n,m.index+m[0].length);
            const r=range.getBoundingClientRect();
            if(visible(item,r))words.push(rec(r,m[0].toLowerCase()));
        }
    }
    for(const t of scope.querySelectorAll("time,.stamp")){
        range.selectNodeContents(t);
        const r=range.getBoundingClientRect();
        if(visible(t,r))dates.push(rec(r,t.innerText.trim().toLowerCase()));
    }
    for(const node of scope.querySelectorAll("textarea,input[type=text],input[type=search]")) {
        const r=node.getBoundingClientRect();
        if(!node.value && visible(node,r))fields.push(rec(r,Boolean(node.placeholder)));
    }
    return {words,dates,fields};
}"""


def decode(data):
    frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Unreadable recording")
    return frame


def annotations(folder, shots):
    """Replay only the known local exercise to annotate byte-identical pixels."""
    from bench.office_web.actions import Actions
    from bench.office_web.isolated import isolated
    from bench.office_web.pilot import demonstrate
    from bench.office_web.session import Session
    from bench.office_web.teacher import Recorder

    info = json.loads(folder.with_suffix(".json").read_text(encoding="utf-8"))
    labels = []
    with tempfile.TemporaryDirectory(prefix="quick-ocr-") as here:
        session = Session(here, info["seed"])
        with isolated(session, info["width"], info["height"], None) as client:

            def label(step):
                old = shots[len(labels)]
                if old.image != step.image or old.goal != step.goal:
                    raise ValueError("Demonstration order mismatch.")
                png = step.png()
                if png != old.png() and not np.array_equal(
                    decode(png), decode(old.png())
                ):
                    labels.append(None)
                    return
                labels.append(client.page.evaluate(VISIBLE))

            actions = Actions(
                client.page,
                client.url,
                Recorder(callback=label),
                None,
                False,
                client.issues,
            )
            client.page.goto(client.url + "/mail", wait_until="load")
            demonstrate(actions, info["keyboard"])
            if len(labels) != len(shots) or client.issues:
                raise RuntimeError("Incomplete annotation replay.")
    return labels


def fold(s):
    return s.replace("ё", "е")


def overlaps(a, b):
    x, y, r, t = a[:4]
    u, v, q, k = b[:4]
    return (
        x - 3 <= (u + q) * 0.5 <= r + 3
        and y - 3 <= (v + k) * 0.5 <= t + 3
        and min(r, q) - max(x, u) > 0.48 * (q - u)
    )


def quantify(screen, parts, truth):
    """Measure localized exact-word recall. Not a precision or system-task score."""
    h, w = screen.shape[:2]
    boxes = [
        (x * w, y * h, r * w, b * h, text.casefold()) for x, y, r, b, text, _ in parts
    ]
    stats = Counter()
    rows = defaultdict(list)
    matches = set()
    for box in boxes:
        tokens = set(TOKEN.findall(box[-1]))
        for band in range(int((box[1] - 3) // 12), int((box[3] + 3) // 12) + 1):
            rows[band].append((box, tokens))

    def tally(key, i, passed):
        stats[key + "_n"] += 1
        stats[key + "_ok"] += int(passed)
        if passed:
            matches.add((key, i))

    for i, word in enumerate(truth["words"]):
        token = word[-1]
        candidates = rows[int((word[1] + word[3]) // 24)]
        got = {t for box, words in candidates if overlaps(box, word) for t in words}
        same = token in got
        tally("word", i, same)
        if token.isdigit():
            tally("number", i, same)
        elif re.fullmatch("[а-яё]+", token):
            tally("russian", i, same)
            tally("ru_e", i, fold(token) in {fold(x) for x in got})

    for i, stamp in enumerate(truth["dates"]):
        target = DATE.fullmatch(stamp[-1])
        if not target:
            continue
        candidates = [b[-1] for b in boxes if overlaps(b, stamp)]
        tally(
            "date",
            i,
            any(m[0] == stamp[-1] for s in candidates if (m := DATE.search(s))),
        )
        tally(
            "date_fields",
            i,
            any(
                m.groups() == target.groups()
                for s in candidates
                if (m := DATE.search(s))
            ),
        )
    if truth["fields"]:
        from shira.sight import marks

        nodes = marks(screen, parts)
        for i, (x, y, r, b, placeholder) in enumerate(truth["fields"]):
            passed = any(
                x <= node.point[0] < r and y <= node.point[1] < b for node in nodes
            )
            tally("empty", i, passed)
            if not placeholder:
                tally("empty_plain", i, passed)
    return stats, matches


class Timed:
    def __init__(self, path, mode):
        self.stats = Counter()
        t = time.process_time_ns()
        if mode == "index":
            self.reader = PrintReader(path, threads=1)
            self.index = Index(self)
        else:
            source = dynamic(path) if mode.startswith(("width", "split")) else path
            settings = [int(n) for n in mode.split("_")[1:]]
            opts = dict(zip(("margin", "height", "span"), settings, strict=False))
            self.reader = QuickReader(source, **opts)
            self.index = QuickIndex(
                self.reader,
                history={"one": 1, "long": 8}.get(mode, 3),
                split=mode.startswith(("split", "detail")),
            )
            self.reader.profile = self.stats
            self.index.profile = self.stats
        self.setup_ms = round((time.process_time_ns() - t) / 1e6, 3)

    def read(self, gray, boxes):
        start = time.process_time_ns()
        items = self.reader.read(gray, boxes)
        self.stats["read_ns"] += time.process_time_ns() - start
        self.stats["items"] += len(items)
        self.stats["pixels"] += len(items) * 32 * 192
        self.stats["batches"] += 1
        return items


@dataclass
class Run:
    timer: Timed
    accuracy: Counter
    delta: Counter
    work: Counter
    samples: dict

    @classmethod
    def new(cls, path, mode):
        return cls(
            Timed(path, mode), Counter(), Counter(), Counter(), defaultdict(list)
        )

    def evaluate(self, frame, kind):
        idx = self.timer.index
        start = time.perf_counter_ns()
        cpu = time.process_time_ns()
        out = idx(frame)
        self.samples[kind + "_cpu_ms"].append((time.process_time_ns() - cpu) / 1e6)
        self.samples[kind + "_wall_ms"].append((time.perf_counter_ns() - start) / 1e6)
        self.work[kind + "_new"] += idx.read_count
        self.work[kind + "_parts"] += len(out)
        self.work[kind + "_complete"] += int(idx.complete)
        return out

    def summary(self):
        rates = {}
        for key, n in sorted(self.accuracy.items()):
            if key.endswith("_n"):
                name = key[:-2]
                count = self.accuracy[name + "_ok"]
                rates[name] = {
                    "exact": count,
                    "n": n,
                    "fraction": round(count / n, 5),
                    "gained": self.delta[name + "_gain"],
                    "lost": self.delta[name + "_lost"],
                }
        times = {}
        for key, vals in sorted(self.samples.items()):
            times[key] = {
                "n": len(vals),
                "mean": round(float(np.mean(vals)), 4),
                "p50": round(float(np.median(vals)), 4),
                "p95": round(float(np.percentile(vals, 95)), 4),
            }
        profile = self.timer.stats
        return {
            "setup_cpu_ms": self.timer.setup_ms,
            "timing": times,
            "recall": rates,
            "work": dict(self.work),
            "profile_total_cpu_ms": {
                k[:-3]: round(v / 1e6, 3)
                for k, v in profile.items()
                if k.endswith("_ns")
            },
            "mean_width": round(profile["pixels"] / max(1, 32 * profile["items"]), 2),
            "inference_calls": profile["batches"],
        }


def measure(data, modes=("index", "static", "width_16"), models=MODELS, cold=True):
    runs = {
        f"{name}.{mode}": Run.new(path, mode)
        for name, path in models.items()
        for mode in modes
    }
    for name, frames in data.items():
        print(f"Measuring {name} on {len(frames)} frames", flush=True)
        before = {key: trial.timer.stats.copy() for key, trial in runs.items()}
        if cold:
            for step in sorted(
                {
                    0,
                    1,
                    len(frames) // 3,
                    round(len(frames) * 0.56),
                    round(len(frames) * 0.8),
                }
            ):
                for trial in runs.values():
                    trial.timer.index.clear()
                    trial.evaluate(frames[step][0], "cold")
        for key, trial in runs.items():
            trial.timer.index.clear()
            trial.timer.stats.clear()
            trial.timer.stats.update(before[key])
        for i, (frame, truth) in enumerate(frames):
            keys = list(runs)
            offset = i % len(keys)
            match = {}
            for key in keys[offset:] + keys[:offset]:
                trial = runs[key]
                parts = trial.evaluate(frame, "stream")
                if trial.evaluate(frame, "same") != parts:
                    raise ValueError("An unchanged screen changed readings.")
                if truth:
                    stats, items = quantify(frame, parts, truth)
                    trial.accuracy += stats
                    match[key] = items
            for key, found in match.items():
                ref = match[key.split(".")[0] + ".index"]
                count = runs[key].delta
                count.update(category + "_lost" for category, _ in ref - found)
                count.update(category + "_gain" for category, _ in found - ref)
    return {key: run.summary() for key, run in runs.items()}


def print_summary(results):
    for key, v in results.items():
        print(
            key,
            " ".join(
                f"{field}={v['timing'][field + '_cpu_ms']['mean']:.2f}"
                for field in ("cold", "stream", "same")
                if field + "_cpu_ms" in v["timing"]
            ),
            " ".join(
                f"{n} {m['exact']}/{m['n']} +{m['gained']}-{m['lost']}"
                for n, m in v["recall"].items()
            ),
        )


def synthetic_dates():
    """Small visual stress test, drawn locally from an installed open font."""
    from PIL import Image, ImageDraw, ImageFont

    stamps = (
        "12 марта 10:45",
        "1 мая, 01:09",
        "22 декабря, 23:10",
        "4 августа 17:38",
        "9 июня, 00:00",
    )
    rows = []
    for face in ("LiberationSans-Regular.ttf", "DejaVuSans.ttf"):
        for size in (12, 14, 18, 22):
            try:
                font = ImageFont.truetype(face, size)
            except OSError:
                continue
            for text in stamps:
                for ink, bg in ((26, 247), (235, 45)):
                    left, top, r, b = font.getbbox(text)
                    image = Image.new("L", (r - left + 8, b - top + 6), bg)
                    ImageDraw.Draw(image).text(
                        (4 - left, 3 - top), text, font=font, fill=ink
                    )
                    rows.append((np.array(image), text))
    return rows


def date_trial(path, mode, rows):
    actor = Timed(path, mode).reader
    if not rows:
        return {"n": 0}
    width = max(a.shape[1] for a, _ in rows)
    height = max(a.shape[0] for a, _ in rows)
    gray = np.zeros((height * len(rows), width), dtype=np.uint8)
    boxes = []
    for i, (a, _) in enumerate(rows):
        h, w = a.shape
        y = i * height
        gray[y : y + h, :w] = a
        boxes.append((0, y, w, y + h))
    hits = Counter()
    result = actor.read(gray, boxes)
    for (source, text), (guess, confidence) in zip(rows, result, strict=True):
        if confidence < 0.53:
            guess = ""
        exact = guess == text
        parsed = DATE.fullmatch(guess)
        fields = parsed is not None and parsed.groups() == DATE.fullmatch(text).groups()
        hits["n"] += 1
        hits["exact"] += int(exact)
        hits["fields"] += int(fields)
        if text == "12 марта 10:45":
            hits["example_n"] += 1
            hits["example_exact"] += int(exact)
            hits["example_fields"] += int(fields)
    return dict(hits)


def recordings(root, names, labelled):
    frames = {}
    provenance = {}
    for name in names:
        folder = root / name
        shots = list(Teacher(folder))
        print("Loading", name, len(shots), flush=True)
        labels = annotations(folder, shots) if labelled else [None] * len(shots)
        frames[name] = [
            (decode(step.png()), truth)
            for step, truth in zip(shots, labels, strict=True)
        ]
        provenance[name] = {
            "frames": len(shots),
            "pixel_matched": sum(t is not None for t in labels),
            "excluded": [i for i, t in enumerate(labels, 1) if t is None],
            "width": shots[0].width,
            "height": shots[0].height,
            "actions_sha256": hashlib.sha256(
                (folder / "steps.jsonl").read_bytes()
            ).hexdigest(),
        }
        if labelled and provenance[name]["pixel_matched"] == 0:
            raise RuntimeError(
                "No pixel matches with the current Chromium installation."
            )
    return frames, provenance


def comparison(root, names, modes, labelled=True):
    frames, source = recordings(root, names, labelled)
    results = measure(frames, modes)
    print_summary(results)
    return {"recordings": source, "results": results}


def main():
    import onnx
    import onnxruntime as ort

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--out", type=Path)
    p.add_argument("--speed-only", action="store_true")
    p.add_argument(
        "--dev", action="store_true", help="Include the two public UI debug scenes"
    )
    args = p.parse_args()
    cv2.setNumThreads(1)
    hardware = platform.processor()
    proc = Path("/proc/cpuinfo")
    if proc.exists():
        hardware = next(
            (
                s.split(":", 1)[1].strip()
                for s in proc.read_text().splitlines()
                if s.startswith("model name")
            ),
            hardware,
        )
    report = {
        "scope": "Synthetic local Chromium screenshots only. No model fitting. This measures OCR and proposal coverage, not agent success or desktop input.",
        "hardware": {
            "os": platform.system(),
            "cpu": hardware,
            "python": platform.python_version(),
            "onnxruntime": ort.__version__,
            "onnx": onnx.__version__,
            "numpy": np.__version__,
            "opencv": cv2.__version__,
            "threads": 1,
        },
        "models": {
            k: {"file": p.name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
            for k, p in MODELS.items()
        },
        "timing": "CPU and wall milliseconds per call. PNG decoding, browser replay and annotation excluded. The cold group clears caches on five frames per session. Each ordered stream frame is immediately repeated once. The variant order rotates at each frame. Profile totals include stream and repeats only, excluding cold reads.",
        "labels": "A separate loopback replay supplies rectangles of visible DOM text tokens, date spans and empty fields. Quality counts exclude every frame whose pixels changed. Timing includes every recorded frame.",
        "quality": "Lowercase localized token recall. A token center must fall inside a prediction with 3 px tolerance and more than 48% horizontal overlap. Extra proposals are not penalized. ru_e folds ё to е, russian does not. date includes comma and colon. date_fields compares day, month, hour, minute. empty counts a sight.marks point anywhere in each empty input, empty_plain excludes placeholder text. Gains and losses reference the same model's Index.",
        "modes": {
            "index": "shira.watch.Index with PrintReader, original weights",
            "one": "QuickIndex, one prior distinct frame",
            "static": "QuickIndex, three prior distinct frames, original weights",
            "long": "QuickIndex, eight prior distinct frames",
            "detail": "QuickIndex(split=True), three prior frames, original weights",
            "width_12_22_180": "Dynamic width, 12 pixel target right margin, 22 high, 180 wide maximum ink",
            "split_12_22_180": "Dynamic with long-line segmentation",
            "split_16_24_292": "Dynamic with segmentation, 16 pixel margin, 24 high, 292 wide maximum ink",
        },
        "development_policy": "train0, train2 and train5 are development traces. probe1 and probe2 are optional additional public diagnostics. These data are not held out from product development.",
    }
    modes = tuple(report["modes"])
    report["training"] = comparison(args.root, TRAIN, modes, not args.speed_only)
    if args.dev:
        report["debug"] = comparison(
            args.root,
            DEV,
            ("index", "static", "detail", "split_12_22_180"),
            not args.speed_only,
        )
    if not args.speed_only:
        samples = synthetic_dates()
        report["date_crops"] = {
            "setup": "Five timestamps in Liberation Sans and DejaVu Sans, four sizes, two polarities. Known boxes, no detector. Example is 12 марта 10:45. This checks typography, not transfer to unknown fonts.",
            "results": {
                f"{name}.{mode}": date_trial(path, mode, samples)
                for name, path in MODELS.items()
                for mode in ("index", "static", "split_12_22_180", "split_16_24_292")
            },
        }
    if args.out is not None:
        args.out.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
