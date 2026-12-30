"""Pinned, optional local Russian dialogue engine. Run at packaging time only."""

import argparse
import hashlib
import re
import tarfile
import time
import zipfile
from pathlib import Path

import requests

SOURCES = [
    (
        "https://github.com/ggml-org/llama.cpp/releases/download/b13702/llama-b13702-bin-ubuntu-x64.tar.gz",
        "57dbed1529cf369dc0bf1f5a6b8158cb95977028bb6b916f8d9e390e457f025c",
    ),
    (
        "https://github.com/ggml-org/llama.cpp/releases/download/b13702/llama-b13702-bin-win-vulkan-x64.zip",
        "72be151f754b5e830e946413c37798925c815341a566a3f306ecc0cec10325ba",
    ),
    (
        "https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/f6d5376be1edb4d416d56da11e5397a961aca8ae/Qwen3.5-2B-Q4_K_M.gguf",
        "aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223",
    ),
    (
        "https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/resolve/6ab461498e2023f6e3c1baea90a8f0fe38ab64d0/Qwen3.5-0.8B-Q4_K_M.gguf",
        "bd258782e35f7f458f8aced1adc053e6e92e89bc735ba3be89d38a06121dc517",
    ),
]


def fetch(out, index):
    url, digest = SOURCES[index]
    out.mkdir(parents=True, exist_ok=True)
    dest = out / url.split("/")[-1]
    if dest.is_file():
        with dest.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() == digest:
                return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    for trial in range(4):
        h = hashlib.sha256()
        try:
            with requests.get(url, stream=True, timeout=(12, 120)) as response:
                response.raise_for_status()
                with tmp.open("wb") as f:
                    for b in response.iter_content(1 << 20):
                        if f.tell() + len(b) > 1_300_000_000:
                            raise ValueError("unexpected file size")
                        h.update(b)
                        f.write(b)
            if h.hexdigest() != digest:
                raise ValueError("wrong digest for " + dest.name)
            tmp.replace(dest)
            return dest
        except (OSError, ValueError, requests.RequestException):
            if trial == 3:
                raise
            time.sleep(1 + trial)


def download(out, linux=False, small=False):
    engine = out / "llama"
    engine.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(fetch(out, 1)) as bundle:
        for name in bundle.namelist():
            # b13702 AMX has incompatible Windows allocation/free calls.
            if name == "ggml-cpu-sapphirerapids.dll":
                continue
            if re.fullmatch(
                r"((ggml(-cpu-[a-z0-9]+|-base|-vulkan)?|llama|libomp)\.dll|LICENSE-LLVM-OpenMP)",
                name,
            ):
                (engine / name).write_bytes(bundle.read(name))
    with tarfile.open(fetch(out, 0), "r:gz") as bundle:
        for item in bundle.getmembers():
            name = Path(item.name).name
            if name == "LICENSE" and item.isfile():
                (engine / name).write_bytes(bundle.extractfile(item).read())
            if linux and re.fullmatch(
                r"lib(ggml(-cpu-[a-z0-9]+|-base)?|llama)\.so(\.[0-9]+)*", name
            ):
                bundle.extract(item, out, filter="data")
    for name in [
        "llama.dll",
        "ggml.dll",
        "ggml-vulkan.dll",
        "ggml-cpu-x64.dll",
        "LICENSE",
    ]:
        if not (engine / name).exists():
            raise ValueError("incomplete library " + name)
    return fetch(out, 3 if small else 2)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path(".local/gguf"))
    p.add_argument("--linux-test", action="store_true")
    p.add_argument("--small", action="store_true")
    a = p.parse_args()
    print(download(a.out, a.linux_test, a.small))
