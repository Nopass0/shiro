"""Pinned public GGUFs for a lab comparison. No login, model code or persistent cache."""

from __future__ import annotations

import hashlib
import shutil
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


@dataclass(frozen=True)
class Source:
    repository: str
    revision: str
    filename: str
    size: int
    sha256: str
    template: str

    @property
    def url(self):
        return f"https://huggingface.co/{self.repository}/resolve/{self.revision}/{self.filename}?download=true"


SOURCES = {
    "shiro2": Source(
        "unsloth/Qwen3.5-2B-GGUF",
        "f6d5376be1edb4d416d56da11e5397a961aca8ae",
        "Qwen3.5-2B-Q4_K_M.gguf",
        1280835840,
        "aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223",
        "no-think",
    ),
    "vikhr17": Source(
        "Vikhrmodels/QVikhr-3-1.7B-Instruction-noreasoning-GGUF",
        "f110f16bba76d25148374ca017e659343defe583",
        "QVikhr-3-1.7B-Instruction-noreasoning-Q5_K_M.gguf",
        1257879264,
        "f0b36883f449d3919963e08365c62a72bd48868f68cf4e45a2e7ecbe3df53253",
        "no-think",
    ),
    "vikhr4": Source(
        "Vikhrmodels/QVikhr-3-4B-Instruction-GGUF",
        "ab5a2e9090cd1643ea48f3eb86d7b8fde8df8db6",
        "QVikhr-3-4B-Instruction-Q4_K_M.gguf",
        2497281088,
        "9d131e93d5c4841346a6965610daebb698218a1cec83c36f6b1d4829c25d6425",
        "no-think",
    ),
    "qwen35": Source(
        "unsloth/Qwen3.5-4B-GGUF",
        "e87f176479d0855a907a41277aca2f8ee7a09523",
        "Qwen3.5-4B-Q4_K_S.gguf",
        2590430368,
        "27caeb0e4b999d92ce0a9fdbdd1a7ba5112908d9de125645883732274be2ea77",
        "no-think",
    ),
    "qwen3": Source(
        "unsloth/Qwen3-4B-Instruct-2507-GGUF",
        "a06e946bb6b655725eafa393f4a9745d460374c9",
        "Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
        2497281120,
        "3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597",
        "chatml",
    ),
    "ministral3": Source(
        "mistralai/Ministral-3-3B-Instruct-2512-GGUF",
        "eb599d408350ea2bb60452cb86be7c7b2fc28227",
        "Ministral-3-3B-Instruct-2512-Q4_K_M.gguf",
        2147023008,
        "9ed150d4367e68df0ac8e1540f6ddc65b42d0ee26378329d1ecbca60f93fc5f8",
        "mistral",
    ),
    "vikhr15": Source(
        "Vikhrmodels/QVikhr-2.5-1.5B-Instruct-SMPO_GGUF",
        "01da8f5c0121a04a7f5c5258ea93c7e9b0ed6965",
        "QVikhr-2.5-1.5B-Instruct-SMPO-Q6_K.gguf",
        1272392096,
        "f9acf2f8f43ac466eacf7bcb943dfe9f9154d718347c6ded3467bcb648cdbf04",
        "chatml",
    ),
}


class PublicRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        link = urlsplit(newurl)
        if link.scheme != "https" or not (
            link.hostname == "huggingface.co"
            or (link.hostname or "").endswith((".hf.co", ".huggingface.co"))
        ):
            raise ValueError("Unexpected location for public model data")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def verify(path, source):
    if path.stat().st_size != source.size:
        raise ValueError("GGUF size mismatch")
    with path.open("rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError("GGUF header mismatch")
        f.seek(0)
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != source.sha256:
        raise ValueError("GGUF digest mismatch")


def fetch(path, source):
    if shutil.disk_usage(path.parent).free < source.size + 128 * 2**20:
        raise ValueError("Insufficient scratch space")
    client = build_opener(PublicRedirects())
    block = 64 * 2**20
    with path.open("xb") as target:
        start = 0
        failures = 0
        while start < source.size:
            end = min(start + block, source.size) - 1
            req = Request(
                source.url,
                headers={
                    "Range": f"bytes={start}-{end}",
                    "Accept-Encoding": "identity",
                },
            )
            try:
                with client.open(req, timeout=80) as reply:
                    if (
                        reply.status != 206
                        or reply.headers.get("Content-Range")
                        != f"bytes {start}-{end}/{source.size}"
                    ):
                        raise ValueError("Unexpected download range")
                    while target.tell() <= end:
                        b = reply.read(min(1 << 20, end + 1 - target.tell()))
                        if not b:
                            raise OSError("Short download")
                        target.write(b)
            except OSError:
                failures += 1
                if failures >= 3:
                    raise
                target.seek(start)
                block = max(4 * 2**20, block // 2)
                continue
            failures = 0
            start = end + 1


@contextmanager
def weights(source, base, *, temporary=None):
    local = base / source.filename
    if local.is_file():
        verify(local, source)
        yield local
        return
    if temporary is None:
        raise FileNotFoundError(source.filename)
    with tempfile.TemporaryDirectory(prefix="gguf-", dir=temporary) as folder:
        path = Path(folder) / source.filename
        fetch(path, source)
        verify(path, source)
        yield path
