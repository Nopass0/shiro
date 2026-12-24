from pathlib import Path
import argparse, hashlib, os, time, requests
from shira.text_codec import BASE, REV, CHECKSUM


def fetch(root):
    root.mkdir(parents=True, exist_ok=True)

    def valid(p, sha):
        if not p.is_file():
            return False
        with p.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest() == sha

    for name, sha in CHECKSUM.items():
        dst = root / name
        if valid(dst, sha):
            continue
        part = root / (name + ".part")
        for attempt in range(4):
            try:
                url = f"https://huggingface.co/{BASE}/resolve/{REV}/{name}"
                with requests.get(url, stream=True, timeout=(10, 120)) as r:
                    r.raise_for_status()
                    with part.open("wb") as f:
                        for chunk in r.iter_content(1024 * 1024):
                            if f.tell() + len(chunk) > 1_600_000_000:
                                raise ValueError("oversize file")
                            f.write(chunk)
                if not valid(part, sha):
                    raise ValueError(f"wrong checksum for {name}")
                os.replace(part, dst)
                break
            except (requests.RequestException, ValueError):
                if attempt == 3:
                    raise
                time.sleep(2**attempt)
        print("verified", name, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("data/raw/dllm"))
    fetch(p.parse_args().root)
