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


RUSSIAN_URL = (
    "https://huggingface.co/datasets/ivkond/synthetic-speech-diarization-ru/resolve/"
    "3fa8404cfde61d2e3a3369000ce771747821e844/train-00001-of-00030.parquet"
)
OTHER_FACES_URL = (
    "https://huggingface.co/datasets/stanisaur/synthetic-people-faces/resolve/"
    "2d4bf612f1ca6a60110dff49c5ff0cb7948a2b3f/preview.parquet"
)
EXTRA = {
    "ru": {
        "source": RUSSIAN_URL.replace("train-00001-", "train-00000-"),
        "sha256": "9b6bba30e9d02d875bf645f6cae997f7de6ebac32b326396066a676cc887abee",
        "size": 76790500,
        "credit": "ivkond, synthetic-speech-diarization-ru, MIT. Development split.",
    },
    "russian": {
        "source": RUSSIAN_URL,
        "sha256": "4f8de28978533b225743649c82880ef112c69a0c75242d5a58a9e83a58f4b12a",
        "size": 77858237,
        "credit": "ivkond, synthetic-speech-diarization-ru, MIT",
    },
    "other_faces": {
        "source": OTHER_FACES_URL,
        "sha256": "bc7453ca6f624b4aad5d0f658df4a10bee1804e0a4ceb0383e4cae1fc6854cfb",
        "size": 180042359,
        "credit": "stanisaur, Synthetic people: faces, Apache 2.0. Downscaled and re-encoded as JPEG. Credits in the source dataset.",
    },
}


def _extra_data(folder, name, fetch):
    """Use a verified local file, or an explicit build-time download to memory."""
    import io

    info = EXTRA[name]
    path = folder / (name + ".parquet")
    if path.is_file():
        with path.open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != info["sha256"]:
                raise ValueError("Wrong fixture digest")
        return path
    if not fetch:
        raise FileNotFoundError(path)
    import requests

    data = io.BytesIO()
    digest = hashlib.sha256()
    with requests.get(info["source"], stream=True, timeout=90) as reply:
        reply.raise_for_status()
        for block in reply.iter_content(1024 * 1024):
            if data.tell() + len(block) > info["size"]:
                raise ValueError("Oversized fixture")
            digest.update(block)
            data.write(block)
    if digest.hexdigest() != info["sha256"]:
        raise ValueError("Unexpected fixture digest")
    data.seek(0)
    return data


def _other_faces(path, known, models):
    import pyarrow.parquet as pq

    engine = People(models, None)
    _check(engine.handle({"op": "enable"}), "enabled")
    for i, group in enumerate(known):
        req = {
            "op": "enroll",
            "mode": "face",
            "name": str(i),
            "samples": [_encoded(v) for v in group[:3]],
            "consent": True,
        }
        _check(engine.handle(req), "enrolled")
    outcomes = Counter()
    for batch in pq.ParquetFile(path).iter_batches(
        batch_size=4, columns=["image"], use_threads=False
    ):
        for row in batch.to_pylist():
            image = _pixels(row["image"]["bytes"])
            scale = min(1.0, 960 / max(image.shape[:2]))
            if scale < 1.0:
                image = cv2.resize(
                    image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
                )
            req = {
                "op": "recognize",
                "mode": "face",
                "samples": [_encoded(_jpeg(image))],
            }
            result = _check(engine.handle(req), "match", "unknown")
            outcomes[
                "false_accept"
                if result["status"] == "match"
                else result.get("reason", "score")
            ] += 1
    _check(engine.handle({"op": "clear"}), "cleared")
    return {
        "n": sum(outcomes.values()),
        "false_accepts": outcomes["false_accept"],
        "quality_abstentions": sum(outcomes.values())
        - outcomes["score"]
        - outcomes["false_accept"],
        "similarity_abstentions": outcomes["score"],
    }


def _tracks(path):
    """Each track is a distinct local gallery. Speaker indices never cross tracks."""
    import pyarrow.parquet as pq

    for batch in pq.ParquetFile(path).iter_batches(batch_size=2, use_threads=False):
        for i in range(batch.num_rows):
            rate = batch.column("sampling_rate")[i].as_py()
            if rate != 16000:
                raise ValueError("Expected 16 kHz")
            wave = batch.column("audio")[i]["array"].values.to_numpy(
                zero_copy_only=False
            )
            speakers = batch.column("speakers")[i].as_py()
            groups = {}
            for j, segment in enumerate(speakers):
                if any(
                    k != j
                    and segment["end"] > other["start"]
                    and segment["start"] < other["end"]
                    for k, other in enumerate(speakers)
                ):
                    continue
                first = round(rate * segment["start"])
                last = min(first + 8 * rate, round(rate * segment["end"]), len(wave))
                if last - first < rate * 2:
                    continue
                data = (
                    np.rint(wave[first:last] * 32768).clip(-32768, 32767).astype("<i2")
                )
                groups.setdefault(segment["speaker_id"], []).append(
                    _encoded(data.tobytes())
                )
            yield batch.column("has_noise")[i].as_py(), groups


def _track_keys(groups):
    # Synthetic fixture checks only. Fingerprints never enter the runtime or reports.
    return [
        hashlib.sha256(s.encode("ascii")).digest()
        for group in groups.values()
        for s in group
    ]


def _russian(models, path, *, exclude=None):
    from shira.people import _Voice

    # Reuse one CPU session without sharing or storing any profiles across tracks.
    voice = _Voice(models / "people", 1)
    keys = (
        "tracks",
        "segments",
        "enroll_attempts",
        "enrolled",
        "known",
        "known_correct",
        "known_wrong",
        "known_abstained",
        "unknown",
        "false_accept",
    )
    totals = {key: Counter(dict.fromkeys(keys, 0)) for key in ("all", "clean", "noisy")}

    def record(bucket, metric, n=1):
        totals["all"][metric] += n
        totals[bucket][metric] += n

    def probe(service, sample):
        query = {"op": "recognize", "mode": "voice", "samples": [sample]}
        return _check(service.handle(query), "match", "unknown")

    for noisy, groups in _tracks(path):
        bucket = "noisy" if noisy else "clean"
        if exclude is not None:
            current = _track_keys(groups)
            duplicate = len(set(current)) != len(current) or not exclude.isdisjoint(
                current
            )
            exclude.update(current)
            if duplicate:
                record(bucket, "excluded_duplicate_tracks")
                continue
        record(bucket, "tracks")
        service = People(models, None)
        _check(service.handle({"op": "enable"}), "enabled")
        service._engines["voice"] = voice
        ids = {}
        for n, (key, items) in enumerate(groups.items()):
            record(bucket, "segments", len(items))
            if len(items) < 3:
                continue
            record(bucket, "enroll_attempts")
            response = service.handle(
                {
                    "op": "enroll",
                    "mode": "voice",
                    "name": str(n),
                    "samples": items[:3],
                    "consent": True,
                }
            )
            if response["ok"]:
                ids[key] = response["id"]
                record(bucket, "enrolled")
            else:
                record(bucket, "enroll_failed_" + response["error"])
        for key, identity in ids.items():
            for x in groups[key][3:]:
                result = probe(service, x)
                record(bucket, "known")
                if result["status"] == "unknown":
                    record(bucket, "known_abstained")
                elif result["id"] == identity:
                    record(bucket, "known_correct")
                else:
                    record(bucket, "known_wrong")
        # Only score an unknown probe when at least one other profile remains.
        gallery = service._store.load()[1]
        for key, items in groups.items():
            others = {k: v for k, v in gallery.items() if k != ids.get(key)}
            if not others:
                continue
            service._store.save(True, others)
            for sample in items:
                result = probe(service, sample)
                record(bucket, "unknown")
                if result["status"] == "match":
                    record(bucket, "false_accept")
        _check(service.handle({"op": "clear"}), "cleared")
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("runs/people/models"))
    parser.add_argument("--faces", type=Path, default=Path("runs/people/faces.parquet"))
    parser.add_argument(
        "--fetch-fixture",
        action="store_true",
        help="Explicitly download missing public synthetic test fixtures",
    )
    parser.add_argument(
        "--holdout",
        action="store_true",
        help="Russian synthetic speech and separately generated Blender faces",
    )
    parser.add_argument("--out", type=Path)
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
    if args.holdout:
        args.out = args.out or Path("reports/people-independent.json")
        del results["voice_fixture"]
        results["scope"] = (
            "Fixed thresholds. Synthetic Russian track roles and unrelated Blender faces only. No real-world accuracy claim."
        )
        results["additional_fixtures"] = EXTRA
        results["unfamiliar_faces"] = _other_faces(
            _extra_data(args.faces.parent, "other_faces", args.fetch_fixture),
            groups,
            args.models,
        )
        development = _extra_data(args.faces.parent, "ru", args.fetch_fixture)
        previous = [
            key for _, batch in _tracks(development) for key in _track_keys(batch)
        ]
        results["ru_first_shard"] = {
            "segments": len(previous),
            "unique": len(set(previous)),
            "used_for": "threshold selection and overlap exclusion",
            "development_metrics": _russian(args.models, development),
        }
        results["russian"] = _russian(
            args.models,
            _extra_data(args.faces.parent, "russian", args.fetch_fixture),
            exclude=set(previous),
        )
    else:
        args.out = args.out or Path("reports/people.json")
        results["face"] = _suite(args.models, "face", groups, extra)
        del groups, extra
        results["voice"] = _suite(args.models, "voice", _voices())
    output = json.dumps(results, ensure_ascii=False, indent=2) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(output, encoding="utf-8")
    print(output, end="")


if __name__ == "__main__":
    main()
