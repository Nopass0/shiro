"""Explicit local face and voice profiles. No capture, network or authorization."""

from __future__ import annotations

import base64
import binascii
import ctypes
import hashlib
import json
import os
import re
import secrets
import struct
import sys
import threading
import time
import unicodedata
from contextlib import contextmanager
from pathlib import Path

import numpy as np

MODEL_SHA = {
    "yunet.onnx": "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    "sface.onnx": "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
    "camp.onnx": "dd1740aa1e1ffa3895f96aef2166b8af2bb2ad09c00769dd275ee36aef6a2a7f",
}
DIMENSIONS = {"face": 128, "voice": 192}
MAX_PROFILES = 16
MAX_IMAGE = 1024 * 1024
MAX_VOICE = 8 * 16000 * 2
MAX_STORE = 64 * 1024

_MESSAGES = {
    "request": "Проверьте команду профиля и формат данных.",
    "disabled": "Распознавание людей выключено.",
    "consent": "Для добавления образцов нужно согласие участника.",
    "name": "Введите короткое имя или псевдоним без управляющих символов.",
    "duplicate_name": "Такое имя уже занято. Выберите профиль или другое имя.",
    "missing": "Профиль не найден.",
    "limit": "Достигнут предел в 16 локальных профилей.",
    "existing": "Этот тип образца уже есть в профиле.",
    "duplicate_profile": "Похожий образец уже сохранён. Проверьте список профилей.",
    "samples": "Для добавления нужны три разных образца. Для проверки достаточно одного.",
    "image": "Нужен один кадр JPEG или PNG до 1 МиБ, не более 1280 × 960.",
    "face_missing": "Не вижу одного чёткого лица. Посмотрите прямо в камеру.",
    "multiple_faces": "В кадре несколько лиц. Оставьте в кадре только участника.",
    "audio": "Нужен монофонический PCM16, 16 кГц, от 2 до 8 секунд.",
    "speech": "Запишите разборчивую речь одного человека без музыки и сильного шума.",
    "inconsistent": "Образцы заметно различаются. Повторите запись с одним участником.",
    "model": "Модель распознавания отсутствует или повреждена.",
    "busy": "Профили заняты другим процессом. Повторите через несколько секунд.",
    "storage": "Не удалось открыть защищённые профили. Исходные данные не изменены.",
    "protection": "Защита профилей этого пользователя Windows недоступна.",
}


class _Reject(Exception):
    def __init__(self, code):
        self.code = code
        super().__init__(_MESSAGES[code])


def _dpapi(data, *, protect):
    """Use only the current Windows account, with UI and machine-wide scope off."""
    if sys.platform != "win32":
        raise _Reject("protection")

    class Blob(ctypes.Structure):
        _fields_ = [
            ("size", ctypes.c_uint32),
            ("data", ctypes.POINTER(ctypes.c_ubyte)),
        ]

    crypt = ctypes.WinDLL("crypt32", use_last_error=True)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    fn = crypt.CryptProtectData if protect else crypt.CryptUnprotectData
    fn.argtypes = [
        ctypes.POINTER(Blob),
        ctypes.c_void_p,
        ctypes.POINTER(Blob),
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(Blob),
    ]
    fn.restype = ctypes.c_int
    kernel.LocalFree.argtypes = [ctypes.c_void_p]
    kernel.LocalFree.restype = ctypes.c_void_p
    buf = (ctypes.c_ubyte * len(data)).from_buffer_copy(data)
    source = Blob(len(data), buf)
    target = Blob()
    try:
        if not fn(
            ctypes.byref(source), None, None, None, None, 1, ctypes.byref(target)
        ):
            raise _Reject("protection")
        if not target.data or not 0 < target.size <= MAX_STORE:
            raise _Reject("storage")
        return ctypes.string_at(target.data, target.size)
    finally:
        ctypes.memset(buf, 0, len(data))
        if target.data:
            ctypes.memset(target.data, 0, target.size)
            kernel.LocalFree(target.data)


def _name(value):
    if (
        not isinstance(value, str)
        or len(value) > 96
        or any(unicodedata.category(c).startswith("C") for c in value)
    ):
        raise _Reject("name")
    text = unicodedata.normalize("NFC", value).strip()
    if not 1 <= len(text) <= 48 or not any(c.isalnum() for c in text):
        raise _Reject("name")
    if any(not c.isalnum() and c not in " ._-'’" for c in text):
        raise _Reject("name")
    return text


def _identifier(value):
    if not isinstance(value, str) or not re.fullmatch("[a-f0-9]{32}", value):
        raise _Reject("missing")
    return value


def _unit(x, dimension):
    x = np.asarray(x, np.float32).reshape(-1)
    if x.size != dimension or not np.isfinite(x).all():
        raise _Reject("model")
    magnitude = float(np.linalg.norm(x))
    if not np.isfinite(magnitude) or magnitude < 1e-7:
        raise _Reject("model")
    return x / magnitude


def _pack(enabled, profiles):
    # One normalized centroid per modality. No sample, path, history or log.
    rows = {}
    for key, profile in profiles.items():
        vectors = {
            mode: base64.b64encode(vector.astype("<f4", copy=False).tobytes()).decode(
                "ascii"
            )
            for mode, vector in profile["vectors"].items()
        }
        rows[key] = {"name": profile["name"], "vectors": vectors}
    payload = {"version": 1, "enabled": enabled, "profiles": rows}
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf8")


def _unpack(data):
    try:
        doc = json.loads(data)
        rows = doc["profiles"]
        if (
            doc["version"] != 1
            or not isinstance(doc["enabled"], bool)
            or not isinstance(rows, dict)
            or len(rows) > MAX_PROFILES
        ):
            raise ValueError
        profiles = {}
        for key, row in rows.items():
            if not row["vectors"] or not set(row["vectors"]) <= DIMENSIONS.keys():
                raise ValueError
            vectors = {}
            for mode, value in row["vectors"].items():
                raw = base64.b64decode(value, validate=True)
                vector = np.frombuffer(raw, dtype="<f4")
                if vector.size != DIMENSIONS[mode] or not np.isclose(
                    np.linalg.norm(vector), 1, atol=1e-4
                ):
                    raise ValueError
                vectors[mode] = vector
            profiles[_identifier(key)] = {
                "name": _name(row["name"]),
                "vectors": vectors,
            }
        return doc["enabled"], profiles
    except (
        TypeError,
        ValueError,
        KeyError,
        AttributeError,
        RecursionError,
        _Reject,
    ) as exc:
        raise _Reject("storage") from exc


@contextmanager
def _exclusive(path):
    """A byte lock is released automatically when a process exits or crashes."""
    if os.name == "nt":
        import msvcrt

        def acquire(handle):
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        def acquire(handle):
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)

    with path.open("a+b") as handle:
        if handle.tell() == 0:
            handle.write(b"\0")
            handle.flush()
        deadline = time.monotonic() + 5.0
        while True:
            try:
                acquire(handle)
                break
            except OSError as exc:
                if time.monotonic() >= deadline:
                    raise _Reject("busy") from exc
                time.sleep(0.02)
        yield


class _Store:
    """Re-read under lock on every command, including reads and comparisons."""

    def __init__(self, folder):
        self.folder = Path(folder) if folder is not None else None
        self.memory = (False, {})
        if self.folder is not None:
            self.path = self.folder / "people.dpapi"
            self.staging = self.folder / "people.dpapi.new"

    @contextmanager
    def locked(self, create):
        if self.folder is None:
            yield True
            return
        # No files before explicit enable. Serialize with an existing writer.
        if (
            not create
            and not self.path.exists()
            and not self.staging.exists()
            and not (self.folder / "people.lock").exists()
        ):
            yield False
            return
        self.folder.mkdir(exist_ok=True, parents=True, mode=0o700)
        with _exclusive(self.folder / "people.lock"):
            # An interrupted replace can only leave an encrypted staging blob.
            self.staging.unlink(missing_ok=True)
            yield True

    def load(self):
        if self.folder is None:
            return self.memory
        if not self.path.is_file():
            return False, {}
        with self.path.open("rb") as file:
            payload = file.read(MAX_STORE + 1)
        if not 0 < len(payload) <= MAX_STORE:
            raise _Reject("storage")
        return _unpack(_dpapi(payload, protect=False))

    def save(self, enabled, profiles):
        if self.folder is None:
            self.memory = (enabled, profiles)
            return
        if not profiles and not enabled:
            self.clear()
            return
        plain = _pack(enabled, profiles)
        wrapped = _dpapi(plain, protect=True)
        if not wrapped or len(wrapped) > MAX_STORE or wrapped == plain:
            raise _Reject("protection")
        try:
            with self.staging.open("xb") as file:
                file.write(wrapped)
                file.flush()
                os.fsync(file.fileno())
            os.replace(self.staging, self.path)
        finally:
            self.staging.unlink(missing_ok=True)

    def clear(self):
        if self.folder is None:
            self.memory = (False, {})
            return
        self.staging.unlink(missing_ok=True)
        self.path.unlink(missing_ok=True)


def _model(folder, name):
    path = folder / name
    try:
        with path.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
    except OSError as exc:
        raise _Reject("model") from exc
    if digest != MODEL_SHA[name]:
        raise _Reject("model")
    return str(path)


def _decode(encoded, mode):
    limit = MAX_IMAGE if mode == "face" else MAX_VOICE
    error = "image" if mode == "face" else "audio"
    if not isinstance(encoded, str) or not 0 < len(encoded) <= ((limit + 2) // 3) * 4:
        raise _Reject(error)
    try:
        data = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise _Reject(error) from exc
    if not 0 < len(data) <= limit:
        raise _Reject(error)
    return data


def _dimensions(data):
    """Check the JPEG/PNG dimensions before asking a native decoder to allocate."""
    if len(data) >= 33 and data.startswith(b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR"):
        width, height = struct.unpack_from(">II", data, 16)
    elif data.startswith(b"\xff\xd8"):
        offset = 2
        while offset + 9 <= len(data) and data[offset] == 255:
            while offset < len(data) and data[offset] == 255:
                offset += 1
            if offset + 8 > len(data):
                raise _Reject("image")
            marker = data[offset]
            offset += 1
            size = int.from_bytes(data[offset : offset + 2], "big")
            if size < 2 or offset + size > len(data):
                raise _Reject("image")
            if marker in (0xC0, 0xC1, 0xC2) and size >= 8:
                height, width = struct.unpack_from(">HH", data, offset + 3)
                break
            if marker in (0xD9, 0xDA):
                raise _Reject("image")
            offset += size
        else:
            raise _Reject("image")
    else:
        raise _Reject("image")
    if max(width, height) > 1280 or not 96 <= min(width, height) <= 960:
        raise _Reject("image")
    return width, height


class _Face:
    def __init__(self, folder, threads):
        import cv2

        cv2.setNumThreads(threads)
        self.cv = cv2
        self.detector = cv2.FaceDetectorYN.create(
            _model(folder, "yunet.onnx"), "", (640, 640), 0.70, 0.3, 100
        )
        self.recognizer = cv2.FaceRecognizerSF.create(_model(folder, "sface.onnx"), "")

    def __call__(self, data):
        cv = self.cv
        width, height = _dimensions(data)
        try:
            img = cv.imdecode(
                np.frombuffer(data, np.uint8),
                cv.IMREAD_COLOR | cv.IMREAD_IGNORE_ORIENTATION,
            )
        except cv.error as exc:
            raise _Reject("image") from exc
        if img is None or img.shape != (height, width, 3):
            raise _Reject("image")
        scale = 640 / max(width, height)
        w, h = round(width * scale), round(height * scale)
        x, y = (640 - w) // 2, (640 - h) // 2
        canvas = np.zeros((640, 640, 3), np.uint8)
        canvas[y : y + h, x : x + w] = cv.resize(img, (w, h))
        _, found = self.detector.detect(canvas)
        if found is None or len(found) == 0:
            raise _Reject("face_missing")
        if len(found) != 1:
            raise _Reject("multiple_faces")
        face = found[0]
        if (
            not np.isfinite(face).all()
            or face[-1] < 0.86
            or min(face[2], face[3]) / scale < 80
            or np.linalg.norm(face[4:6] - face[6:8]) / scale < 25
        ):
            raise _Reject("face_missing")
        # Align on the original pixels with YuNet's five landmarks.
        face = face.copy()
        face[:2] -= (x, y)
        face[4:14].reshape(-1, 2)[:] -= (x, y)
        face[:14] /= scale
        crop = self.recognizer.alignCrop(img, face)
        gray = cv.cvtColor(crop, cv.COLOR_BGR2GRAY)
        if (
            not 25 <= gray.mean() <= 230
            or gray.std() < 16
            or cv.Laplacian(gray, cv.CV_32F).var() < 35
        ):
            raise _Reject("face_missing")
        return _unit(self.recognizer.feature(crop), 128)


def _mel_filters():
    axis = 1127 * np.log1p(np.linspace(0, 8000, 257) / 700)
    anchors = np.linspace(1127 * np.log1p(20 / 700), axis[-1], 82)
    slopes = abs(axis[:, None] - anchors[None, 1:-1]) / (anchors[1] - anchors[0])
    return np.maximum(1 - slopes, 0).astype(np.float32)


def _speech_features(data):
    """16 kHz int16 mono, 25 ms Povey windows and 10 ms stride."""
    if not 64000 <= len(data) <= MAX_VOICE or len(data) % 2:
        raise _Reject("audio")
    x = np.frombuffer(data, dtype="<i2").astype(np.float32)
    if (abs(x) > 32600).mean() > 0.01:
        raise _Reject("speech")
    frames = np.lib.stride_tricks.sliding_window_view(x, 400)[::160].copy()
    frames -= frames.mean(axis=1, keepdims=True)
    rms = np.sqrt((frames * frames).mean(axis=1))
    low, high = np.percentile(rms, [10, 90])
    active = rms > max(65.0, high * 0.06)
    # Allow brief pauses in a two-second clip. At least one second must
    # still have usable energy and time-varying speech structure.
    if high < 200 or high < low * 1.6 or active.sum() < 100:
        raise _Reject("speech")
    frames = frames[active]
    window = np.hanning(400).astype(np.float32) ** 0.85
    # Reject near-static tones, broadband noise and very low-information audio.
    power = abs(np.fft.rfft(frames * window, n=512)) ** 2
    band = power[:, 3:230] + 1e-7
    flatness = np.exp(np.log(band).mean(axis=1)) / band.mean(axis=1)
    prob = band / band.sum(axis=1, keepdims=True)
    entropy = -(prob * np.log(prob)).sum(axis=1) / np.log(band.shape[1])
    if np.median(flatness) > 0.25 or not 0.21 <= np.median(entropy) <= 0.84:
        raise _Reject("speech")
    frames[:, 1:] -= 0.97 * frames[:, :-1]
    frames[:, 0] *= 0.03
    power = abs(np.fft.rfft(frames * window, n=512)) ** 2
    bank = np.einsum("ij,jk->ik", power, _mel_filters())
    return np.log(np.maximum(bank, np.finfo(np.float32).eps)).astype(np.float32)


class _Voice:
    def __init__(self, folder, threads):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(
            _model(folder, "camp.onnx"), opts, providers=["CPUExecutionProvider"]
        )
        self.input = self.session.get_inputs()[0].name

    def __call__(self, data, profiles=None):
        mel = _speech_features(data)
        # Short clips need some overlap for enough phonetic context. Longer
        # clips can use independent views to catch a change of speaker.
        n = min(round(0.60 * len(mel)), max(192, round(0.45 * len(mel))))
        x = np.stack((mel[:n], mel[-n:]))
        x -= x.mean(axis=1, keepdims=True)
        response = self.session.run(None, {self.input: x})[0]
        first, last = (_unit(v, 192) for v in response)
        separate = 2 * n <= len(mel)
        # A pair of short excerpts has higher phonetic variation. The two
        # independent checks against the winning reference below stay strict.
        if first @ last < (0.43 if separate else 0.28):
            raise _Reject("speech")
        vector = _unit(first + last, 192)
        if profiles:
            key = _candidate(profiles, "voice", vector)
            if key is not None:
                for view in (first, last):
                    score, best = _ranking(profiles, "voice", view)[0]
                    if key != best or score < (0.52 if separate else 0.45):
                        raise _Reject("speech")
        return vector


# Absolute similarity and separation from the runner up are both required.
# These are conservative engineering settings, not calibrated probabilities.
_MATCH = {"face": (0.65, 0.08), "voice": (0.62, 0.10)}
_REGISTRATION = {"face": (0.48, 0.55), "voice": (0.42, 0.50)}
_UNCERTAIN = {"face_missing", "multiple_faces", "speech"}
_OPS = {"status", "list", "enable", "disable", "enroll", "recognize", "delete", "clear"}


def _description(key, profile):
    return {
        "id": key,
        "name": profile["name"],
        "modes": sorted(profile["vectors"]),
    }


def _response(enabled, profiles, status, /, **extra):
    return {
        "ok": status != "error",
        "enabled": enabled,
        "count": len(profiles),
        "status": status,
        **extra,
    }


def _ranking(profiles, mode, vector):
    return sorted(
        (
            (float(vector @ row["vectors"][mode]), key)
            for key, row in profiles.items()
            if mode in row["vectors"]
        ),
        reverse=True,
    )


def _candidate(profiles, mode, vector):
    scores = _ranking(profiles, mode, vector)
    threshold, margin = _MATCH[mode]
    if not scores or scores[0][0] < threshold:
        return None
    if len(scores) > 1 and scores[0][0] - scores[1][0] < margin:
        return None
    return scores[0][1]


def _centroid(mode, vectors):
    matrix = np.stack(vectors)
    pairs = (matrix @ matrix.T)[np.triu_indices(3, k=1)]
    if pairs.max() > 0.999999:
        raise _Reject("samples")
    minimum, median = _REGISTRATION[mode]
    if pairs.min() < minimum or np.median(pairs) < median:
        raise _Reject("inconsistent")
    return _unit(matrix.mean(axis=0), DIMENSIONS[mode])


class People:
    """Process explicit requests in memory or in a user-scoped Windows folder.

    A storage path always requires Windows DPAPI. Passing None explicitly is
    an ephemeral mode for tests. No model, device or profile opens on import.
    """

    def __init__(self, models, storage, threads=1):
        self._folder = Path(models) / "people"
        self._store = _Store(storage)
        self._threads = max(1, min(4, int(threads)))
        self._guard = threading.RLock()
        self._engines = {}

    def _embed(self, mode, sample, profiles=None):
        try:
            if mode not in self._engines:
                model = _Face if mode == "face" else _Voice
                self._engines[mode] = model(self._folder, self._threads)
            if mode == "voice":
                return self._engines[mode](sample, profiles)
            return self._engines[mode](sample)
        except _Reject:
            raise
        except Exception as exc:
            # Native exception text can contain user-specific paths.
            self._engines.pop(mode, None)
            raise _Reject("model") from exc

    @staticmethod
    def _samples(req, n):
        mode = req.get("mode")
        if not isinstance(mode, str) or mode not in DIMENSIONS:
            raise _Reject("request")
        data = req.get("samples")
        if not isinstance(data, list) or len(data) != n:
            raise _Reject("samples")
        samples = [_decode(encoded, mode) for encoded in data]
        if len(set(samples)) != n:
            raise _Reject("samples")
        return mode, samples

    def _enroll(self, req, profiles):
        if req.get("consent") is not True:
            raise _Reject("consent")
        key = req.get("id")
        if key is None:
            if len(profiles) >= MAX_PROFILES:
                raise _Reject("limit")
            name = _name(req.get("name"))
            if any(p["name"].casefold() == name.casefold() for p in profiles.values()):
                raise _Reject("duplicate_name")
            key = secrets.token_hex(16)
            while key in profiles:
                key = secrets.token_hex(16)
            vectors = {}
        else:
            if _identifier(key) not in profiles:
                raise _Reject("missing")
            name = profiles[key]["name"]
            if req.get("name") not in (None, name):
                raise _Reject("name")
            vectors = profiles[key]["vectors"].copy()
        mode, samples = self._samples(req, 3)
        if mode in vectors:
            raise _Reject("existing")
        center = _centroid(mode, [self._embed(mode, s) for s in samples])
        scores = _ranking(profiles, mode, center)
        if scores and scores[0][0] >= _MATCH[mode][0]:
            raise _Reject("duplicate_profile")
        vectors[mode] = center
        profile = {"name": name, "vectors": vectors}
        changed = {**profiles, key: profile}
        self._store.save(True, changed)
        return _response(True, changed, "enrolled", **_description(key, profile))

    def _recognize(self, req, profiles):
        mode, samples = self._samples(req, 1)
        if not any(mode in p["vectors"] for p in profiles.values()):
            return _response(True, profiles, "unknown")
        try:
            vector = self._embed(mode, samples[0], profiles)
        except _Reject as exc:
            if exc.code not in _UNCERTAIN:
                raise
            return _response(
                True, profiles, "unknown", reason=exc.code, message=str(exc)
            )
        key = _candidate(profiles, mode, vector)
        if key is None:
            return _response(True, profiles, "unknown")
        return _response(True, profiles, "match", **_description(key, profiles[key]))

    def handle(self, request):
        """Return a bounded JSON result. An unknown comparison never carries an ID."""
        with self._guard:
            enabled, profiles = False, {}
            try:
                op = request.get("op") if isinstance(request, dict) else None
                if not isinstance(op, str) or op not in _OPS:
                    raise _Reject("request")
                with self._store.locked(op == "enable") as visible:
                    if op == "clear":
                        # A damaged or undecryptable store can still be erased.
                        self._engines.clear()
                        if visible:
                            self._store.clear()
                        return _response(False, {}, "cleared")
                    if visible:
                        enabled, profiles = self._store.load()
                    if not enabled or op in ("disable", "delete"):
                        self._engines.clear()
                    if op in ("enable", "disable"):
                        desired = op == "enable"
                        if desired != enabled:
                            self._store.save(desired, profiles)
                        return _response(
                            desired, profiles, "enabled" if desired else "disabled"
                        )
                    if op == "delete":
                        key = _identifier(request.get("id"))
                        if key not in profiles:
                            raise _Reject("missing")
                        changed = profiles.copy()
                        del changed[key]
                        self._store.save(enabled, changed)
                        return _response(enabled, changed, "deleted")
                    if op in ("status", "list"):
                        additional = {}
                        if op == "list":
                            additional["profiles"] = [
                                _description(k, p) for k, p in profiles.items()
                            ]
                        return _response(
                            enabled,
                            profiles,
                            "ready" if enabled else "disabled",
                            **additional,
                        )
                    if not enabled:
                        raise _Reject("disabled")
                    if op == "enroll":
                        return self._enroll(request, profiles)
                    return self._recognize(request, profiles)
            except _Reject as exc:
                code = exc.code
            except OSError:
                code = "storage"
            return _response(
                enabled, profiles, "error", error=code, message=_MESSAGES[code]
            )
