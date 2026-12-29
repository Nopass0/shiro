"""Download only the two annotated splits for the local reply matcher."""

from pathlib import Path

from .get_vision import download

REPO = "merionum/ru_paraphraser"
REV = "43265056790b8f7c59e0139acb4be0a8dad2c8f4"
PINS = {
    "train": "c5b486526eb6eefe3d723e31ea80114cf1f7a60529024af610c3628ee5271c18",
    "test": "3358a2efd2a3a6bcc7d60a47ccd5c397d976d73569cbdee9b2e32891c0cf2f6f",
}


if __name__ == "__main__":
    folder = Path("data/raw/pairs")
    folder.mkdir(parents=True, exist_ok=True)
    for name, sha in PINS.items():
        url = f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/{name}.jsonl"
        download(url, folder / (name + ".jsonl"), sha)
