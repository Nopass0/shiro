"""Frozen contextual encoder for the optional verified denoiser."""

import hashlib
from pathlib import Path
import time
import requests

REV = "15852e8c16360a2fea060d615a32b45270f8a8fc"
SHA = "aa33250c4fc64891ddfaba3a314fd9542ea371843c387178b425fbcc5ed680b1"
TOKENIZER = "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"


def download(root=Path("data/raw/teacher"), vocab=False):
    root.mkdir(parents=True, exist_ok=True)
    for remote, local, checksum in [
        ("tokenizer.json", "tokenizer.json", TOKENIZER),
        (
            "config.json",
            "config.json",
            "ed1c1723241f23f7f4e23430759cbd7dcfb4103cbdfe052bfe7626b57c2615b4",
        ),
        ("model.safetensors-00001-of-00001.safetensors", "model.safetensors", SHA),
    ]:
        if vocab and checksum == SHA:
            continue
        file = root / local
        if file.is_file() and checksum:
            with file.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() == checksum:
                    continue
        url = f"https://huggingface.co/Qwen/Qwen3.5-2B/resolve/{REV}/{remote}"
        for n in range(5):
            part = file.with_suffix(".part")
            try:
                h = hashlib.sha256()
                with requests.get(url, stream=True, timeout=(15, 100)) as res:
                    res.raise_for_status()
                    with part.open("wb") as f:
                        for b in res.iter_content(1 << 20):
                            if f.tell() + len(b) > 4_548_221_488:
                                raise ValueError("oversize")
                            f.write(b)
                            h.update(b)
                if checksum and h.hexdigest() != checksum:
                    raise ValueError("wrong checksum")
                part.replace(file)
                print("verified", local, h.hexdigest(), flush=True)
                break
            except (OSError, ValueError, requests.RequestException):
                if n == 4:
                    raise
                time.sleep(n + 1)


if __name__ == "__main__":
    download()
