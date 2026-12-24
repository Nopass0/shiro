"""Fixed GUIAct web-multi split. Only action ids are passed to the planner."""

from pathlib import Path

from scripts.get_vision import download

BASE = "https://huggingface.co/datasets/yiye2023/GUIAct/resolve/9f3341d4670624aa6bf4a6eb71544d1b09961c0e/"


def acquire(folder=Path("data/raw")):
    for split, digest in [
        ("train", "5070409f4eac4dc77df392c0c12819974de39ff6c592c6d8a9a733768f21d9f5"),
        ("test", "d43185e0633bc9688c89c3f539ca46abf2c407d2ea46584a6b9317fc918f13a5"),
    ]:
        path = f"web-multi_{split}_data.json"
        download(BASE + path, folder / path, digest)


if __name__ == "__main__":
    acquire()
