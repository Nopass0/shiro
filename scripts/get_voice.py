"""Fetch the safetensors base and a stress dictionary by immutable revision."""

from pathlib import Path

from .get_vision import download

VITS = "https://huggingface.co/utrobinmv/tts_ru_free_hf_vits_low_multispeaker/resolve/0e9a39581aac24f21487004f7e4f6c4c8c441de2/"
ACCENTS = "https://huggingface.co/ruaccent/accentuator/resolve/b78ae5ea1e62beaf138bed1865cd8c3b0b5ca855/dictionary/"


def acquire(dest=Path("data/raw/tts")):
    for name, sha in {
        "config.json": "eb454624d290c9c55b607bdc510eff8bfc7a5801eac6c7ac3a96e780ffdd5946",
        "model.safetensors": "76c5bff701c1cc5a9032874e1b160fd086ab6e275c46b53e47157a503cc7bdd4",
        "vocab.json": "e7c43de47250ee869c9a37523af5ad29152c8250bf6a2658b59bfbac5b05e2d8",
    }.items():
        download(VITS + name, dest / name, sha)
    download(
        ACCENTS + "accents.json.gz",
        dest / "accents.json.gz",
        "aa460ebba90de00fbbf3d41d121961f605b98667e45efb7920f127473b15515e",
    )


if __name__ == "__main__":
    acquire()


def speaker(path=Path("data/raw/wespeaker.onnx")):
    download(
        "https://huggingface.co/onnx-community/wespeaker-voxceleb-resnet34-LM/resolve/6a61a1833ff2583aabeba044f5c8221f00b67ceb/onnx/model.onnx",
        path,
        "3955447b0499dc9e0a4541a895df08b03c69098eba4e56c02b5603e9f7f4fcbb",
    )
