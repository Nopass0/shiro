"""Package the opt-in Fresh JAR, read-only Windows checker and local guide."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from integrations.motion.check.ShiroMotionCheck import metadata
from scripts.motion_check_zip import NAME
from scripts.motion_fresh import ENTRY, JAR, ROOT, TIMING, sha, write_zip

KNOWN = "e50a3322f4b535987f3bb0d57a48d7acecf0aaa2b035bcf83e165fa705af7261"
DIRECTORY = "Shiro-Motion-v2"
PIN = ROOT.parents[1] / "reports/motion-fresh-freeze.json"
INTRO = """Ши́ро • Shiro Motion v2 • Fresh для Minecraft Java Edition 1.21.1

Отдельный тестовый режим. Обычная сборка Timing не требуется. Перед заменой скопируй прежний JAR за пределы папки mods. Оставь в mods ровно один Shiro Motion.

При совпадении всех пикселей двух кадров Ши́ро отпускает клавиши и не двигает камеру. На четвёртом повторе или если изображение не изменилось за 200 мс, проба завершится. На неподвижной сцене это может случиться сразу после старта. Если захват прервался, проба завершится сразу. Для новой попытки проверь окно игры и снова нажми J. После остановки движение само не возобновляется.

Модель Timing и режим обучения на показе сохранились. Кадры обрабатываются локально. Для сравнения используется только последний снимок 128 × 72 в оперативной памяти. Он стирается в конце пробы. Установка и прохождение мира в настоящей игре не проверялись.

"""


def checker():
    """Build the same reviewed checker, pinning Fresh in place of Timing."""
    raw = (ROOT / "check" / "ShiroMotionCheck.py").read_text("utf-8")
    if (
        sha(raw.encode())
        != "3595420b3147cdad8a43a11b80283bf66f77df9a8fdb173d657d148ac8064aa4"
    ):
        raise ValueError("review updated checker first")
    pairs = [
        (f'TIMING = "{TIMING}"', f'TIMING = "{KNOWN}"'),
        (
            '    TIMING: "Timing",',
            f'    TIMING: "Fresh v2 · тест",\n    "{TIMING}": "Timing",',
        ),
        ("if sha not in (TIMING, ALTERNATE):", "if sha != TIMING:"),
        (
            "Для совместного обучения на показе возьми сборку Timing.",
            "В этом профиле нет режима Fresh. Для v2 нужен отдельный JAR из архива Shiro-Motion-v2.",
        ),
    ]
    for before, after in pairs:
        if raw.count(before) != 1:
            raise ValueError("checker signature")
        raw = raw.replace(before, after)
    compile(raw, "ShiroMotionCheck.py", "exec")
    return raw


def package(path):
    jar = path.read_bytes()
    if sha(jar) != KNOWN or json.loads(PIN.read_bytes())["fresh"] != KNOWN:
        raise ValueError("only the frozen Fresh build is eligible")
    if metadata(jar)["entrypoints"] != {"client": [ENTRY]}:
        raise ValueError("entry point")
    guide = (ROOT / "check" / "START.txt").read_text("utf-8")
    text = INTRO + guide[guide.index("1. Подготовь") :].replace(NAME, JAR).replace(
        TIMING, KNOWN
    )
    text = text.replace("Shiro-Motion", "Shiro-Motion-v2").replace(
        "Подробности модели и ограничений",
        "Для возврата к штатной версии закрой игру и верни исходный JAR Timing вместо Fresh.\n\nПодробности модели и ограничений",
    )
    text += "https://github.com/Nopass0/shiro/blob/main/docs/motion-fresh.md\n"
    content = {
        JAR: jar,
        "ShiroMotionCheck.py": checker().replace("\n", "\r\n").encode(),
        "ShiroMotionCheck.cmd": (ROOT / "check" / "ShiroMotionCheck.cmd")
        .read_text("ascii")
        .replace("\n", "\r\n")
        .encode("ascii"),
        "START.txt": text.replace("\n", "\r\n").encode("utf-8-sig"),
    }
    content["SHA256SUMS"] = "".join(
        f"{sha(data)}  {name}\r\n" for name, data in sorted(content.items())
    ).encode("ascii")
    return write_zip(content, DIRECTORY + "/")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("jar", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    if a.out.suffix != ".zip":
        p.error("output must be a ZIP")
    side = a.out.with_suffix(".zip.sha256")
    if a.out.exists() or side.exists():
        p.error("choose a new output")
    raw = package(a.jar)
    lines = f"{sha(raw)}  {a.out.name}\n"
    with a.out.open("xb") as f:
        f.write(raw)
    with side.open("x", encoding="ascii", newline="\n") as f:
        f.write(lines)
    print(lines, end="")


if __name__ == "__main__":
    main()
