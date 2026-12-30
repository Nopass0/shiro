"""Self-contained Drift research artifact and a read-only profile checker."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from integrations.motion.check.ShiroMotionCheck import metadata
from scripts import motion_fresh_zip as v2
from scripts.motion_drift import ENTRY, JAR, ROOT
from scripts.motion_fresh import TIMING, sha, write_zip

KNOWN = "457590e111084fed5788296fee148c7a390021c45bd677da7dcfb86ca40a3bd5"
PIN = "8434b3eecab0493d78c3e35ba1e1f1b04c44f64943acc43b5ef8951ea0a1003b"
DIRECTORY = "Shiro-Motion-v3"
INTRO = """Ши́ро • Shiro Motion v3 • Drift для Minecraft Java Edition 1.21.1

Отдельная пробная версия для пустого одиночного творческого мира. Новая сеть уменьшает лишние повороты, сохраняя направление по горизонтали. Восемь секунд показа позволяют подстроить клавиши под твой стиль перед одной пробой. Этот показ не обучает камеру.

При одинаковых кадрах движение прекращается. После четырёх повторов подряд или через 200 мс без изменения изображения Ши́ро останавливает пробу. Для новой пробы нужно снова нажать J. На неподвижной сцене остановка бывает сразу после запуска. Плавность и точность не гарантированы.

Мод проверен на записанных изображениях и в отдельном тесте ввода. Запуска игры и проверки прохождения мира не было. В архиве нет игры, Fabric и других модов.

Перед заменой сохрани прежний JAR за пределами папки mods. Используй ровно одну версию Shiro Motion. Для возврата закрой игру и замени JAR Drift на прежний.

"""


def checker():
    raw = v2.checker()
    changes = (
        (f'TIMING = "{v2.KNOWN}"', f'TIMING = "{KNOWN}"'),
        (
            '    TIMING: "Fresh v2 · тест",',
            f'    TIMING: "Drift v3 · тест",\n    "{v2.KNOWN}": "Fresh v2 · тест",',
        ),
        (
            "В этом профиле нет режима Fresh. Для v2 нужен отдельный JAR из архива Shiro-Motion-v2.",
            "В этом профиле нет Drift. Для v3 используй один JAR из папки Shiro-Motion-v3.",
        ),
    )
    for before, after in changes:
        if raw.count(before) != 1:
            raise ValueError("Recheck checker source")
        raw = raw.replace(before, after)
    compile(raw, "ShiroMotionCheck.py", "exec")
    return raw


def verified():
    reports = ROOT.parents[1] / "reports"
    freeze = (reports / "motion-drift-freeze.json").read_text("utf-8")
    check = json.loads((reports / "motion-drift-held.json").read_bytes())
    if (
        sha(freeze.encode()) != PIN
        or check["freeze"] != PIN
        or json.loads(freeze)["jar"] != KNOWN
        or check["passed"] is not True
        or len(check["criteria"]) != 13
        or not all(check["criteria"].values())
    ):
        raise ValueError("Drift verification incomplete")


def package(path):
    jar = path.read_bytes()
    if sha(jar) != KNOWN or metadata(jar)["entrypoints"] != {"client": [ENTRY]}:
        raise ValueError("Expected the tested Drift JAR")
    verified()
    guide = (ROOT / "check" / "START.txt").read_text("utf-8")
    if (
        sha(guide.encode())
        != "6dacc5f9fc24e2c175493af45ac0d41562c4b3e252e7cef7491dbab6f78ec107"
    ):
        raise ValueError("Review new instructions")
    text = INTRO + guide[guide.index("1. Подготовь") :].replace(v2.NAME, JAR).replace(
        TIMING, KNOWN
    ).replace("Shiro-Motion", DIRECTORY)
    text += "https://github.com/Nopass0/shiro/blob/main/docs/motion-drift.md\n"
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jar", type=Path)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    side = a.out.with_suffix(".zip.sha256")
    if a.out.suffix != ".zip" or a.out.exists() or side.exists():
        parser.error("Choose a new ZIP path")
    raw = package(a.jar)
    lines = f"{sha(raw)}  {a.out.name}\n"
    with a.out.open("xb") as f:
        f.write(raw)
    with side.open("x", encoding="ascii", newline="\n") as f:
        f.write(lines)
    print(lines, end="")


if __name__ == "__main__":
    main()
