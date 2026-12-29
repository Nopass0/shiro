"""Download the two pinned public GoldP files. Data is not included in packages."""

import hashlib
from pathlib import Path

REV = "da78f23f9119363459acbaf46bf89426ff26c259"
FILES = {
    "train": (
        26918058,
        "8139944554bcd89f6c4b167b93c9a63ec44a6d97b8caebe049061f78fcc0e786",
    ),
    "validation": (
        2484180,
        "38760fbfc8fa4d0765026d56cfbb65a39231ad8cf5afef40f9c962a26bd3f94d",
    ),
}
FOLDER = Path("data/raw/tydiqa")


def download(split):
    import requests

    size, expected = FILES[split]
    name = f"{split}-00000-of-00001.parquet"
    folder = FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / name
    url = f"https://huggingface.co/datasets/google-research-datasets/tydiqa/resolve/{REV}/secondary_task/{name}"
    if not dest.exists():
        with requests.get(url, stream=True, timeout=(10, 40)) as r:
            if r.status_code != 200:
                raise RuntimeError(f"GoldP {split}: HTTP {r.status_code}")
            with dest.with_suffix(".part").open("wb") as f:
                for chunk in r.iter_content(65536):
                    if f.write(chunk) and f.tell() > size:
                        raise ValueError("extra bytes")
        part = dest.with_suffix(".part")
        if (
            part.stat().st_size != size
            or hashlib.sha256(part.read_bytes()).hexdigest() != expected
        ):
            raise ValueError("corrupt download")
        part.replace(dest)
    if (
        dest.stat().st_size != size
        or hashlib.sha256(dest.read_bytes()).hexdigest() != expected
    ):
        raise ValueError(f"checksum error {name}")
    return dest


if __name__ == "__main__":
    for split in FILES:
        print(download(split))
