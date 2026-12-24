"""Pinned multilingual OCR and real screen evaluation data."""

import argparse
import hashlib
import os
from pathlib import Path

import requests

from .get_data import RAW, fetch

VISION = {
    "det.onnx": (
        "detection/v3/det.onnx",
        "ee40e80071ba3a320d4efda75f3e22047a7d049e9bf7bcaaf9daea23fc21b935",
    ),
    "rec.onnx": (
        "languages/eslav/rec.onnx",
        "dc6bf0e855247decce214ba6dae5bc135fa0ad725a5918a7fcfb59fad6c9cdee",
    ),
    "dict.txt": (
        "languages/eslav/dict.txt",
        "3e95f1581557162870cacdba5af91a4c6be2890710d395b0c3c7578e7ee5e6eb",
    ),
}
OCR_URL = "https://huggingface.co/monkt/paddleocr-onnx/resolve/7b02d0a30a07ba2b92ad1ff5a8941ae2c633de65/"


def download(url, dest, sha):
    if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() == sha:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    r = requests.get(url, timeout=90)
    r.raise_for_status()
    if hashlib.sha256(r.content).hexdigest() != sha:
        raise ValueError(dest.name)
    part = dest.with_suffix(dest.suffix + ".part")
    part.write_bytes(r.content)
    os.replace(part, dest)


def ocr(dest):
    for name, (path, sha) in VISION.items():
        download(OCR_URL + path, dest / name, sha)


def fluent():
    download(
        "https://registry.npmjs.org/@fluentui/svg-icons/-/svg-icons-1.1.348.tgz",
        RAW / "fluent.tgz",
        "480f00b88a01e901091be5fe3dfa2aeece46d3ad31da68414327a7e6161b0183",
    )


def screens():
    return fetch(
        (
            "OS-Copilot/ScreenSpot-v2",
            "5efbb1f1b5463a575f2eb7bc30fe29e49c15f93c",
            "screenspotv2_image.zip",
            "screenspot.zip",
            "750555b8b06e3898634c610cd904600feb7ec7ca530e625a00c1416a73d829ee",
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--test", action="store_true")
    p.add_argument("--fluent", action="store_true")
    p.add_argument("--dest", type=Path, default=Path(".local/models"))
    a = p.parse_args()
    ocr(a.dest)
    if a.test:
        screens()
    if a.fluent:
        fluent()
