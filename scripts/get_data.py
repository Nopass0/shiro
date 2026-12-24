"""Fetch versioned public data as files, never execute dataset code."""

import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import time
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
LIMIT = 20_000_000_000
CORPORA = {
    "dialog": (
        "IlyaGusev/ru_turbo_saiga",
        "4f92f393386e9e623f39832411aeee3064b0890c",
        "ru_turbo_saiga.jsonl.zst",
        "dialogue.jsonl.zst",
        "b2ebca5acdd991e7216cd08b76630b6229df02d1cb1d4d529c226e70be77220f",
    ),
    "qa": (
        "Den4ikAI/russian_instructions_2",
        "ffd33ae715bbdbcbdb0ff469e0fe7b2a25c329ac",
        "dataset.jsonl",
        "qa.jsonl",
        "e70126804df63e2b1aa14160c2f599eedae4ce060def7328e155ac95ce2293ad",
    ),
    "windows": (
        "OS-Copilot/OS-Atlas-data",
        "e3a4c90c5f6129c25efdaa0671b08a11f7cb8f3f",
        "desktop_domain/windows_splited.json",
        "windows.json",
        "abf4275b9e9b9b78b818ae23bc372190f6cf44fefa6da2e2c5cec9608edc8038",
    ),
    "text": (
        "IlyaGusev/ru_turbo_alpaca",
        "460b1f3312aa21ef774e916e532a9576f7938a0d",
        "ru_turbo_alpaca.jsonl.zst",
        "ru.jsonl.zst",
        "5b7ceb2bd34a025d4618222d273f36a129910dfcb148e75d366cb992a74eb9e7",
    ),
    "screenspot": (
        "OS-Copilot/ScreenSpot-v2",
        "5efbb1f1b5463a575f2eb7bc30fe29e49c15f93c",
        "screenspot_desktop_v2.json",
        "screenspot.json",
        "96f494e0b28eead9187c67794b02bde63350b9cb753acc5fc0384fa77c7182a4",
    ),
}
WEB = "YashJain/UI-Elements-Detection-Dataset"
REV = "0adda54cdc45cb8960b4e75580f78aad40fbcc3c"


def digest(path, expected):
    if not path.is_file():
        return False
    if len(expected) == 40:
        h = hashlib.sha1(b"blob " + str(path.stat().st_size).encode() + b"\x00")
        h.update(path.read_bytes())
        return h.hexdigest() == expected
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == expected


def fetch(spec):
    repo, rev, remote, local, expected = spec
    path = RAW / local
    if not path.resolve().is_relative_to(RAW.resolve()):
        raise ValueError("unsafe path")
    if digest(path, expected):
        return path
    path.parent.mkdir(exist_ok=True, parents=True)
    part = path.with_suffix(path.suffix + ".part")
    for i in range(6):
        try:
            with requests.get(
                f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{remote}",
                stream=True,
                timeout=(12, 90),
            ) as res:
                if res.status_code == 429:
                    time.sleep(int(res.headers.get("Retry-After", "30")))
                    continue
                res.raise_for_status()
                with part.open("wb") as f:
                    for buf in res.iter_content(1024 * 256):
                        if f.tell() + len(buf) > LIMIT:
                            raise ValueError("shard exceeds budget")
                        f.write(buf)
            if not digest(part, expected):
                raise ValueError("bad digest " + remote)
            os.replace(part, path)
            return path
        except (requests.RequestException, OSError, ValueError):
            if i == 5:
                raise
            time.sleep(2**i)
    raise RuntimeError(remote)


def web_manifest():
    resp = requests.get(
        f"https://huggingface.co/api/datasets/{WEB}/revision/{REV}?blobs=true",
        timeout=60,
    )
    resp.raise_for_status()
    spec = resp.json()
    assert spec["sha"] == REV
    files = {x["rfilename"]: x for x in spec["siblings"]}
    seen = set()
    out = []
    for name, x in sorted(files.items()):
        if not name.startswith(
            ("train/images/", "test/images/", "val/images/")
        ) or not name.endswith(".png"):
            continue
        label = name.replace("/images/", "/labels/").replace(".png", ".txt")
        sha = x["lfs"]["sha256"]
        if sha in seen or label not in files:
            continue
        seen.add(sha)
        out.append((WEB, REV, name, "web/" + sha + ".png", sha))
        out.append(
            (
                WEB,
                REV,
                label,
                "web/" + sha + ".txt",
                files[label].get("lfs", {}).get("sha256", files[label]["blobId"]),
            )
        )
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("sets", nargs="*", default=["windows", "text", "screenspot"])
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    todo = []
    for s in a.sets:
        if s == "web":
            specs = web_manifest()
            (RAW / "web.json").write_text(json.dumps(specs, indent=1))
            todo.extend(specs)
        else:
            todo.append(CORPORA[s])
    print(f"{len(todo)} files", flush=True)
    with concurrent.futures.ThreadPoolExecutor(a.workers) as pool:
        for i, path in enumerate(pool.map(fetch, todo)):
            if i % 50 == 0:
                print(i, path.name, flush=True)
    print("Verified", len(todo))


if __name__ == "__main__":
    main()
