from pathlib import Path

from .get_vision import download

TONE = "https://huggingface.co/t-tech/T-one/resolve/106f3b0b32a9e107eb613312e4ebc61ff3d53926/"
EVENTS = "https://huggingface.co/zeropointnine/yamnet-onnx/resolve/ac2ca3bd45d12ec1f19f1144205ea529b4e9dedf/"


def acquire(dest):
    download(
        "https://huggingface.co/onnx-community/silero-vad/resolve/e71cae966052b992a7eca6b17738916ce0eca4ec/onnx/model.onnx",
        dest / "vad.onnx",
        "a4a068cd6cf1ea8355b84327595838ca748ec29a25bc91fc82e6c299ccdc5808",
    )
    download(
        TONE + "model.onnx",
        dest / "tone.onnx",
        "707e4a282d5036304a0b8603ad83945840c3075f53c49911ef88c19bcc5a7d52",
    )
    download(
        TONE + "vocab.json",
        dest / "asr_vocab.json",
        "9b5c1255eb3d2e2bcd3021fd9edb606fef735c3a3fc9841e56f3014829ea25a6",
    )
    download(
        EVENTS + "yamnet.onnx",
        dest / "yamnet.onnx",
        "1510041dce24a2e9e84ec546807ac408ae496da6d1ed41bc3ccba649623f8e19",
    )
    download(
        EVENTS + "yamnet_class_map.csv",
        dest / "events.csv",
        "cdf24d193e196d9e95912a2667051ae203e92a2ba09449218ccb40ef787c6df2",
    )


if __name__ == "__main__":
    acquire(Path(".local/models"))
