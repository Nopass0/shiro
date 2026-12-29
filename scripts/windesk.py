"""Download pinned public Windows frames. Never return precomputed predictions.

Keep source images only in an ignored local working directory. The table shown
in the model card and the present revision refer to different sample counts.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import re
import threading
import time
from pathlib import Path
from urllib.parse import quote

import requests

REV = "06f0991d1be2fca852d1be6e390a8688ac7d176d"
SLUG = "Zbao/WinDeskGround_windows"
HOST = "https://huggingface.co"
URL = f"{HOST}/datasets/{SLUG}/resolve/{REV}/"
INDEX = f"{HOST}/api/datasets/{SLUG}/revision/{REV}?blobs=true"
MANIFEST = "02b7e7b7a384d76b5a8926a133d863f9793d9a3793ea781277c199fac7ed7a88"
LABELS = "3e948034f00c69e1ce7b9aef594c0bc06a6c49438af7bbca6a18bb10951d1655"
ROOT = Path("data/raw/windesk")
NAME = re.compile(r"[A-Za-z_&]+/original/client_original_\d{8}_\d{6}\.png")
LOCAL = threading.local()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _rows(raw, domains):
    """Decode only requested domain rows from the pinned flat record file.

    Each packet starts with its image path. Skip excluded packets before
    decoding targets or instructions. Ignore publisher predictions throughout.
    """
    if domains is not None and (
        not isinstance(domains, (set, frozenset)) or not domains
    ):
        raise ValueError("specify one or more application domains")
    packets = list(re.finditer(rb'\{\s*"image_path"\s*:\s*"([^"]+)"', raw))
    if (
        not packets
        or len(packets) != raw.count(b"{")
        or len(packets) != raw.count(b"}")
    ):
        raise ValueError("expected flat pinned image records")
    for packet in packets:
        name = packet[1].decode("utf-8")
        if not NAME.fullmatch(name):
            raise ValueError("invalid frame name")
        if domains is not None and name.split("/", 1)[0] not in domains:
            continue
        # Decode exactly the selected request and target. The publisher's
        # separate predicted_point field is never deserialized, even on test.
        stop = raw.index(b"}", packet.end())
        body = raw[packet.end() : stop]
        query = re.search(rb',\s*"content"\s*:\s*("(?:[^"\\]|\\.)*")', body)
        target = re.search(rb',\s*"gt_bbox"\s*:\s*(\[[^\]]+\])', body)
        if not query or not target:
            raise ValueError("incomplete frame record")
        yield {
            "image_path": name,
            "content": json.loads(query[1]),
            "gt_bbox": json.loads(target[1]),
        }


def validate(raw, domains=None):
    rows = _rows(raw, domains)
    out = {}
    for item in rows:
        name, query, xy = item["image_path"], item["content"], item["gt_bbox"]
        if (
            not NAME.fullmatch(name)
            or not isinstance(query, str)
            or not query.strip()
            or len(query) > 1024
        ):
            raise ValueError("invalid window or request")
        l, t, r, b = xy
        if not (0 <= l < r <= 1 and 0 <= t < b <= 1):
            raise ValueError("invalid frame coordinates")
        out.setdefault(name, []).append((query.strip(), tuple(xy)))
    return out


def queries(root=ROOT, *, domains=None):
    raw = (root / "annotation.json").read_bytes()
    if sha(raw) != LABELS:
        raise ValueError("wrong WinDeskGround revision")
    return validate(raw, domains)


def fetch(url, path, expected, limit):
    if path.is_file() and sha(path.read_bytes()) == expected:
        return
    if not hasattr(LOCAL, "session"):
        LOCAL.session = requests.Session()
    for attempt in range(4):
        try:
            with LOCAL.session.get(url, timeout=(10, 40), stream=True) as r:
                r.raise_for_status()
                buf = bytearray()
                for chunk in r.iter_content(65536):
                    buf.extend(chunk)
                    if len(buf) > limit:
                        raise ValueError("asset size")
            if sha(buf) != expected:
                raise ValueError("asset checksum")
            path.parent.mkdir(parents=True, exist_ok=True)
            part = path.with_suffix(".part")
            part.write_bytes(buf)
            part.replace(path)
            return
        except (requests.RequestException, ValueError):
            if attempt == 3:
                raise RuntimeError(f"Download failed for {path.name}") from None
            time.sleep(1 << attempt)


def run(root=ROOT, jobs=4):
    fetch(URL + "annotation.json", root / "annotation.json", LABELS, 600000)
    raw = (root / "annotation.json").read_bytes()
    if sha(raw) != LABELS:
        raise ValueError("wrong WinDeskGround revision")
    # Validate the public asset inventory without opening the target fields.
    paths = [
        m[1].decode("utf8")
        for m in re.finditer(rb'\{\s*"image_path"\s*:\s*"([^"]+)"', raw)
    ]
    if not paths or not all(NAME.fullmatch(name) for name in paths):
        raise ValueError("unexpected frame inventory")
    groups = set(paths)
    info = requests.get(INDEX, timeout=30)
    info.raise_for_status()
    files = {
        x["rfilename"][7:]: (x["size"], x["lfs"]["sha256"])
        for x in info.json()["siblings"]
        if x["rfilename"].startswith("images/")
    }
    found = sha(json.dumps(files, sort_keys=True, separators=(",", ":")).encode())
    if found != MANIFEST or set(files) != set(groups):
        raise ValueError("changed window inventory")
    print("Windows", len(files), "tasks", len(paths), flush=True)

    def one(name):
        n, digest = files[name]
        fetch(URL + "images/" + quote(name), root / name, digest, n)

    errors = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        jobs = {pool.submit(one, name): name for name in sorted(files)}
        for k, task in enumerate(concurrent.futures.as_completed(jobs), 1):
            if task.exception():
                errors.append(jobs[task])
            if k % 64 == 0:
                print(k, len(errors), flush=True)
    if errors:
        raise RuntimeError(
            f"{len(errors)} missing frame(s). Retry. First frame {errors[0]}."
        )
    print(f"Validated {sum(v[0] for v in files.values()):,} bytes of PNGs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--jobs", type=int, choices=range(1, 9), default=4)
    options = parser.parse_args()
    run(options.root, options.jobs)
