"""Local synthetic evaluation of explicit profiles. No microphone or camera use."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import platform
import subprocess
import tempfile
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from shira.people import MODEL_SHA, People

FACES_URL = (
    "https://huggingface.co/datasets/willalexm/synthetic-identity-faces/resolve/"
    "ee3af7a4c93987f58db492149715ed6236c10729/data/test-00002-of-00003.parquet"
)
FACES_SHA = "f7d85d24abf200ce04fd266e2286db22b97f073d4a6d78d3dddf5a2156e09c4a"
FACES_BYTES = 111030832
LINES = (
    "The little red house stood near the winding road.",
    "It is a quiet morning and we are ready to start.",
    "Please put the fresh apples into the wooden basket.",
    "I will wait here until the rest of the group arrives.",
    "Can you tell me when the next train will leave?",
    "Turn left at the library and walk down to the river.",
    "The garden looks different after rain in the evening.",
    "Tomorrow we can meet outside the main station.",
    "Did you get a chance to read all of the letters?",
    "I have to look at my notes before we go home.",
)


def _verify(path):
    with path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != FACES_SHA:
            raise ValueError("Unexpected synthetic fixture digest")


def _fetch_faces(path):
    import requests

    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temp = Path(file.name)
    try:
        with (
            requests.get(FACES_URL, stream=True, timeout=90) as reply,
            temp.open("wb") as file,
        ):
            reply.raise_for_status()
            for chunk in reply.iter_content(1024 * 1024):
                if file.tell() + len(chunk) > FACES_BYTES:
                    raise ValueError("Oversized fixture")
                file.write(chunk)
        _verify(temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def _jpeg(img):
    ok, data = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return data.tobytes()


def _pixels(raw):
    return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)


def _faces(path, fetch):
    """Credit: willalexm, Synthetic Identity Faces v2, CC BY 4.0. Re-encoded as JPEG."""
    import pyarrow.parquet as pq

    if fetch and not path.is_file():
        _fetch_faces(path)
    _verify(path)
    groups = {}
    has_base = set()
    for batch in pq.ParquetFile(path).iter_batches(
        batch_size=8, columns=["identity", "image", "is_base"], use_threads=False
    ):
        for row in batch.to_pylist():
            label = row["identity"]
            if row["is_base"]:
                has_base.add(label)
            groups.setdefault(label, []).append(_jpeg(_pixels(row["image"]["bytes"])))
    known = [g for label, g in groups.items() if label in has_base]
    extra = [raw for label, g in groups.items() if label not in has_base for raw in g]
    if len(groups) != 6 or len(known) != 5 or sum(map(len, groups.values())) != 156:
        raise RuntimeError("Unexpected identity split")
    return known, extra


def _speech(voice, line):
    return subprocess.check_output(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-threads",
            "1",
            "-filter_threads",
            "1",
            "-filter_complex_threads",
            "1",
            "-f",
            "lavfi",
            "-i",
            f"flite=text={line}:voice={voice}",
            "-ar",
            "16000",
            "-ac",
            "1",
            "-f",
            "s16le",
            "pipe:1",
        ]
    )


def _voices():
    return [
        [_speech(name, line) for line in LINES]
        for name in ("awb", "kal16", "rms", "slt")
    ]


def _check(response, *valid):
    if not response["ok"] or response["status"] not in valid:
        raise RuntimeError(response.get("error", "Unexpected result"))
    if response["status"] == "unknown" and {"id", "name", "profiles"} & response.keys():
        raise RuntimeError("Identity disclosed on an uncertain match")
    return response


def _times(elapsed):
    return {
        "n": len(elapsed),
        "p50": round(float(np.median(elapsed)), 2),
        "p95": round(float(np.percentile(elapsed, 95)), 2),
    }


def _encoded(raw):
    return base64.b64encode(raw).decode("ascii")


def _suite(models, mode, groups, other=()):
    service = People(models, None, threads=1)
    _check(service.handle({"op": "enable"}), "enabled")
    timings = []
    enroll = []
    reasons = Counter()

    def add(i):
        req = {
            "op": "enroll",
            "name": f"Фигура {i}",
            "mode": mode,
            "consent": True,
            "samples": [_encoded(x) for x in groups[i][:3]],
        }
        start = time.perf_counter()
        response = _check(service.handle(req), "enrolled")
        enroll.append(1000 * (time.perf_counter() - start))
        return response["id"]

    def verify(raw, expected=None, *, measure=False):
        req = {"op": "recognize", "mode": mode, "samples": [_encoded(raw)]}
        start = time.perf_counter()
        response = _check(service.handle(req), "match", "unknown")
        if measure:
            timings.append(1000 * (time.perf_counter() - start))
            if "reason" in response:
                reasons[response["reason"]] += 1
        if response["status"] == "unknown":
            return "abstained"
        return "correct" if response["id"] == expected else "incorrect"

    ids = [add(i) for i in range(len(groups))]
    known = Counter(
        verify(raw, ids[i], measure=True)
        for i, group in enumerate(groups)
        for raw in group[3:]
    )
    stats = {
        "registered": len(groups),
        "enrollment_samples": 3 * len(groups),
        "known": {
            "n": sum(known.values()),
            "correct": known["correct"],
            "abstained": known["abstained"],
            "wrong_identity": known["incorrect"],
            "quality_abstentions": dict(reasons),
        },
        "recognize_ms": _times(timings),
        "cold_enroll_ms": round(enroll[0], 2),
        "warm_enroll_ms": _times(enroll[1:]),
    }

    def unknown_control(items):
        results = Counter(verify(raw) for raw in items)
        return {"n": sum(results.values()), "false_accepts": results["incorrect"]}

    if mode == "face":

        def pair(g, h):
            left, right = [cv2.resize(_pixels(k[0]), (512, 512)) for k in (g, h)]
            return _jpeg(np.hstack((left, right)))

        stats["two_faces"] = unknown_control(
            pair(g, h) for i, g in enumerate(groups) for h in groups[i + 1 :]
        )
        stats["blank"] = unknown_control(
            _jpeg(np.full((480, 640, 3), c, np.uint8)) for c in (0, 120, 255)
        )
    else:
        stats["speaker_change"] = unknown_control(
            g[i] + h[i + 1]
            for g in groups
            for h in groups
            if g is not h
            for i in range(3, 9)
        )
        same = Counter(
            verify(g[i] + g[i + 1], ids[n])
            for n, g in enumerate(groups)
            for i in range(3, 9)
        )
        stats["long_same_speaker"] = {
            "n": sum(same.values()),
            "correct": same["correct"],
            "wrong_identity": same["incorrect"],
        }
        axis = np.arange(48000) / 16000
        noise = np.random.default_rng(45).normal(0, 1300, len(axis))
        envelope = (np.sin(2 * np.pi * 2 * axis) + 1) * 0.5
        tone = 3000 * np.sin(2 * np.pi * 440 * axis)
        stats["silence_noise_tones"] = unknown_control(
            data.astype("<i2").tobytes()
            for data in (noise * 0, noise, noise * envelope, tone, tone * envelope)
        )

    # Remove one whole identity before questioning the system about it.
    # Every sample is tested exactly once with its owner absent from the gallery.
    open_set = Counter(verify(x) for x in other)
    for i, group in enumerate(groups):
        _check(service.handle({"op": "delete", "id": ids[i]}), "deleted")
        open_set.update(verify(x) for x in group)
        ids[i] = add(i)
    stats["unknown"] = {
        "n": sum(open_set.values()),
        "false_accepts": open_set["incorrect"],
        "always_absent": len(other),
    }
    _check(service.handle({"op": "clear"}), "cleared")
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("runs/people/models"))
    parser.add_argument("--faces", type=Path, default=Path("runs/people/faces.parquet"))
    parser.add_argument(
        "--fetch-fixture",
        action="store_true",
        help="Explicitly download the public CC BY 4.0 synthetic test shard if missing",
    )
    parser.add_argument("--out", type=Path, default=Path("reports/people.json"))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    results = {
        "synthetic_only": True,
        "mode": "ephemeral",
        "threads": 1,
        "scope": "Small development fixture used in threshold selection. Not an independent accuracy estimate.",
        "runtime": {
            "platform": platform.system(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "cv2": cv2.__version__,
            "ort": ort.__version__,
        },
        "model_sha256": MODEL_SHA,
        "face_fixture": {
            "source": FACES_URL,
            "sha256": FACES_SHA,
            "credit": "willalexm, CC BY 4.0, JPEG quality 90",
        },
        "voice_fixture": "Four Flite voices, ten English prompts rendered in RAM with FFmpeg",
    }
    groups, extra = _faces(args.faces, args.fetch_fixture)
    results["face"] = _suite(args.models, "face", groups, extra)
    del groups, extra
    results["voice"] = _suite(args.models, "voice", _voices())
    output = json.dumps(results, ensure_ascii=False, indent=2) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(output, encoding="utf-8")
    print(output, end="")


if __name__ == "__main__":
    main()
