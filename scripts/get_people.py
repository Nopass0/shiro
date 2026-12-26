"""Build-time acquisition of three pinned ONNX files and their license texts."""

from __future__ import annotations

import argparse
import hashlib
import tempfile
from pathlib import Path

from shira.people import MODEL_SHA

YUNET = "https://huggingface.co/opencv/face_detection_yunet/resolve/3cc26e7f1014a5ee5d74a42acee58bafc9d0a310/"
SFACE = "https://huggingface.co/opencv/face_recognition_sface/resolve/3d7082438a6e4551e840c9b2bb60b71e8da4b524/"
CAMP = "https://huggingface.co/welcomyou/campplus-3dspeaker-200k-onnx/resolve/6265ff7af2a104d745b4389026ed9815c6c1c6ff/"
FILES = {
    "yunet.onnx": (
        YUNET + "face_detection_yunet_2023mar.onnx",
        MODEL_SHA["yunet.onnx"],
    ),
    "sface.onnx": (
        SFACE + "face_recognition_sface_2021dec.onnx",
        MODEL_SHA["sface.onnx"],
    ),
    "camp.onnx": (CAMP + "campplus_cn_en_common_200k.onnx", MODEL_SHA["camp.onnx"]),
    "YuNet-MIT.txt": (
        YUNET + "LICENSE",
        "c83b8120c50ccbd4c4f96edf53141bdd566ebb8f8e9227e415326aa1b1aba958",
    ),
    "Apache-2.0.txt": (
        SFACE + "LICENSE",
        "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30",
    ),
}
NOTICE = """Shiro local profiles

The following models are distributed unmodified under their original licenses.

YuNet face detection, OpenCV Zoo
Copyright (c) 2020 Shiqi Yu. MIT License, see YuNet-MIT.txt.
https://huggingface.co/opencv/face_detection_yunet/tree/3cc26e7f1014a5ee5d74a42acee58bafc9d0a310

SFace face recognition, OpenCV Zoo
Yaoyao Zhong and contributors. ONNX conversion by Chengrui Wang.
Apache License 2.0, see Apache-2.0.txt.
https://huggingface.co/opencv/face_recognition_sface/tree/3d7082438a6e4551e840c9b2bb60b71e8da4b524

CAM++ speaker representation, Alibaba DAMO Academy, 3D-Speaker
ONNX export by welcomyou. Apache License 2.0, see Apache-2.0.txt.
https://github.com/modelscope/3D-Speaker
https://huggingface.co/welcomyou/campplus-3dspeaker-200k-onnx/tree/6265ff7af2a104d745b4389026ed9815c6c1c6ff
"""


def _valid(path, digest):
    if not path.is_file():
        return False
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest() == digest


def acquire(dest=Path(".local/models/people"), *, offline=False):
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for name, (url, digest) in FILES.items():
        path = dest / name
        if _valid(path, digest):
            continue
        original = Path("data/raw") / name
        with tempfile.NamedTemporaryFile(
            dir=dest, delete=False, suffix=".part"
        ) as handle:
            tmp = Path(handle.name)
        try:
            if name == "camp.onnx" and _valid(original, digest):
                tmp.write_bytes(original.read_bytes())
            elif offline:
                raise ValueError(f"Missing or invalid local file: {name}")
            else:
                import requests

                with (
                    requests.get(url, stream=True, timeout=90) as response,
                    tmp.open("wb") as file,
                ):
                    response.raise_for_status()
                    for chunk in response.iter_content(1024 * 1024):
                        if file.tell() + len(chunk) > 40 * 1024 * 1024:
                            raise ValueError(f"Oversized asset: {name}")
                        file.write(chunk)
            if not _valid(tmp, digest):
                raise ValueError(f"Checksum mismatch: {name}")
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    (dest / "NOTICE.txt").write_bytes(NOTICE.encode("utf-8"))
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=Path(".local/models/people"))
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    print(acquire(args.dest, offline=args.offline))
