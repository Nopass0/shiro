"""Read-only offline verification of one Shiro Motion instance, Python 3.10+."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import stat
import struct
import zipfile
import zlib
from pathlib import Path

TIMING = "20d31079874a2beae46bd46571abfbf41852692f2fa2c71865edfa45de2a39be"
ALTERNATE = "602f65431e88f9395f72e45b8be01513e37cdec4579ca285f2aa6510c28bbd46"
API = "cc531256ecce945b65b179bcedc45ca40b69d7364b95448d255270bb6fccaac8"
VARIANTS = {
    TIMING: "Timing",
    ALTERNATE: "Timing Alternate",
    "cccaaa2b088ecc4bd44f157ffa5f8ed22d5a6280b094914418d4f10d4629e815": "Quiet",
    "b5543e45c354bdfbdc88f4fc20d98118307fd841a40770b5f60adbab806bf4f3": "Control",
    "e3e5a2beb1a34e7ffa5ec838fb1573f7c07fd6f075378caa36bb5f0dc433b3e5": "Base",
}
PREVIOUS = {
    "ba059e67d21a75d52650a08e1c0586c68818b38577bca2377b057ea9ac7dfec4",
    "7b83e43d331d4347c4c11ceb01909b570eea481954312b8371bd85eaeca7f502",
}
MIB = 1 << 20
READ_ERRORS = (
    OSError,
    ValueError,
    TypeError,
    RuntimeError,
    EOFError,
    OverflowError,
    struct.error,
    zipfile.BadZipFile,
    zlib.error,
)


def local(item: Path) -> Path:
    """Reject links, UNC and device names before looking at contents."""
    if os.name == "nt":
        import ctypes

        if str(item).startswith("\\\\") or ":" in str(item)[2:]:
            raise ValueError
        item = item.absolute()
        if not re.fullmatch(
            r"[A-Za-z]:", item.drive
        ) or ctypes.windll.kernel32.GetDriveTypeW(item.anchor) not in (2, 3, 6):
            raise ValueError
    else:
        item = item.absolute()
    for parent in (*reversed(item.parents), item):
        if parent.name == ".." or (os.name == "nt" and parent.is_reserved()):
            raise ValueError
        mode = parent.lstat()
        if stat.S_ISLNK(mode.st_mode) or getattr(mode, "st_file_attributes", 0) & 1024:
            raise ValueError
    return item


def small(item: Path, limit: int) -> bytes:
    item = local(item)
    if not item.is_file() or item.stat().st_size > limit:
        raise ValueError
    with item.open("rb") as f:
        data = f.read(limit + 1)
    if len(data) > limit:
        raise ValueError
    return data


def json_object(raw: bytes) -> dict:
    def pairs(items):
        data = dict(items)
        if len(data) != len(items):
            raise ValueError
        return data

    obj = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=pairs)
    if not isinstance(obj, dict):
        raise TypeError
    return obj


def metadata(raw: bytes) -> dict:
    # Never extract, import or execute archive contents.
    # Small, single-disk JARs with ordinary central directories only. Keep
    # bounded even when supplied a crafted directory with tiny entries.
    pos = raw.rfind(b"PK\x05\x06", max(0, len(raw) - 65557))
    if pos < 0 or pos + 22 > len(raw):
        raise ValueError
    disk, base, here, count, size, offset, comment = struct.unpack_from(
        "<4H2IH", raw, pos + 4
    )
    if (
        disk
        or base
        or here != count
        or count > 8192
        or size > MIB
        or size + offset != pos
        or pos + 22 + comment != len(raw)
        or (pos >= 20 and raw[pos - 20 : pos - 16] == b"PK\x06\x07")
    ):
        raise ValueError
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        if len(archive.infolist()) != count:
            raise ValueError
        entries = [i for i in archive.infolist() if i.filename == "fabric.mod.json"]
        if len(entries) != 1 or entries[0].file_size > 96 * 1024:
            raise ValueError
        entry = entries[0]
        if (
            entry.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
            or entry.flag_bits & 1
            or entry.compress_size > 128 * 1024
            or entry.orig_filename != entry.filename
        ):
            raise ValueError
        meta = json_object(archive.read(entry))
        if not all(isinstance(meta.get(k), str) for k in ("id", "version")):
            raise ValueError
        return meta


def version(value: str) -> tuple[int, ...]:
    if not re.fullmatch(r"[0-9]{1,4}\.[0-9]{1,4}\.[0-9]{1,4}", value):
        raise ValueError
    return tuple(map(int, value.split(".")))


def check_mods(item, emit):
    item = local(Path(item))
    if item.is_dir() and item.name.casefold() != "mods":
        item = local(item / "mods")
    if not item.is_dir() or item.name.casefold() != "mods":
        emit(
            2, "Нужна папка mods выбранного экземпляра игры или её родительская папка."
        )
        return
    mods = {"shiro_motion": [], "fabric-api": []}
    total = count = extra = 0
    for f in item.iterdir():
        if f.suffix.lower() != ".jar" or f.name.startswith("."):
            continue
        count += 1
        if count > 64:
            emit(2, "Больше 64 JAR. Для проверки выбери отдельный профиль для пробы.")
            return
        if f.suffix != ".jar":
            emit(
                2,
                f"JAR №{count}. Для Fabric используй расширение .jar строчными буквами.",
            )
            return
        raw = small(f, 16 * MIB)
        total += len(raw)
        if total > 64 * MIB:
            emit(2, "Суммарно больше 64 МиБ. Выбери отдельный профиль для пробы.")
            return
        try:
            meta = metadata(raw)
        except READ_ERRORS:
            emit(
                2,
                f"JAR №{count} не читается как мод Fabric. Проверь целостность или убери посторонние JAR из тестового профиля.",
            )
            return
        if meta["id"] in mods:
            mods[meta["id"]].append((meta, hashlib.sha256(raw).hexdigest()))
        else:
            extra += 1
    if extra:
        emit(1, f"Других модов в папке — {extra}. Их совместимость не проверена.")
    for key, title in (("shiro_motion", "Shiro Motion"), ("fabric-api", "Fabric API")):
        entries = mods[key]
        if not entries:
            emit(2, f"Не найден {title}. Проверь папку mods и распаковку ZIP.")
            continue
        if len(entries) > 1:
            emit(
                2,
                f"Найдено версий {title} — {len(entries)}. Оставь в mods только одну.",
            )
            continue
        meta, sha = entries[0]
        if key == "shiro_motion":
            if sha in VARIANTS:
                name = VARIANTS[sha]
                emit(
                    0, f"Shiro Motion {name} для 1.21.1. SHA-256 совпадает с выпуском."
                )
                if sha not in (TIMING, ALTERNATE):
                    emit(1, "Для совместного обучения на показе возьми сборку Timing.")
            elif sha in PREVIOUS:
                emit(
                    1,
                    "Это прежняя версия Timing. Замени её новым JAR для обучения на показе.",
                )
            else:
                emit(
                    2,
                    "Неизвестная сборка Shiro Motion. SHA-256 отличается. Сверь с оригиналом.",
                )
        elif sha == API:
            emit(0, "Fabric API 0.116.6+1.21.1. SHA-256 совпадает с Maven Fabric.")
        else:
            release, _, game = meta["version"].partition("+")
            if game != "1.21.1" or version(release) < (0, 116, 6):
                emit(
                    2, "Нужен Fabric API 0.116.6 или новее именно для Minecraft 1.21.1."
                )
            elif version(release) == (0, 116, 6):
                emit(2, "SHA-256 Fabric API 0.116.6 отличается от официального JAR.")
            else:
                emit(
                    1,
                    "Найден более новый Fabric API для 1.21.1. Его SHA-256 не проверен.",
                )


def check_profile(item, emit):
    if not item:
        emit(
            1,
            "Профиль не выбран. Проверь в лаунчере Minecraft 1.21.1 и Fabric Loader от 0.16.14.",
        )
        return
    path = local(Path(item))
    if path.is_dir():
        path /= path.name + ".json"
    if path.suffix.casefold() != ".json" or path.name.casefold().startswith(
        "launcher_"
    ):
        raise ValueError
    meta = json_object(small(path, 512 * 1024))
    if meta.get("inheritsFrom") != "1.21.1":
        emit(2, "Профиль должен наследовать Minecraft Java Edition 1.21.1.")
        return
    libraries = meta.get("libraries")
    if not isinstance(libraries, list):
        raise TypeError
    prefix = "net.fabricmc:fabric-loader:"
    loader = [
        lib["name"][len(prefix) :]
        for lib in libraries
        if isinstance(lib, dict)
        and isinstance(lib.get("name"), str)
        and lib["name"].startswith(prefix)
    ]
    intermediary = [
        lib["name"]
        for lib in libraries
        if isinstance(lib, dict)
        and isinstance(lib.get("name"), str)
        and lib["name"].startswith("net.fabricmc:intermediary:")
    ]
    if intermediary != ["net.fabricmc:intermediary:1.21.1"]:
        emit(2, "В профиле должен быть один intermediary для 1.21.1.")
        return
    if (
        len(loader) != 1
        or version(loader[0]) < (0, 16, 14)
        or meta.get("mainClass") != "net.fabricmc.loader.impl.launch.knot.KnotClient"
    ):
        emit(2, "Нужен профиль Fabric Loader 0.16.14 или новее для Minecraft 1.21.1.")
        return
    emit(0, f"В файле профиля указаны Minecraft 1.21.1 и Fabric Loader {loader[0]}.")


def check_java(item, emit):
    if not item:
        emit(
            1,
            "Java не выбрана. Проверь в лаунчере, что игра использует Java 21 или новее.",
        )
        return
    path = local(Path(item))
    if (
        path.name.lower() in ("java.exe", "javaw.exe")
        and path.parent.name.lower() == "bin"
    ):
        path = path.parent.parent
    if path.is_dir():
        path /= "release"
    if path.name != "release":
        raise ValueError
    found = re.findall(
        rb'^JAVA_VERSION="(\d+)(?:[.][^"\r\n]+)?"\r?$',
        small(path, 128 * 1024),
        re.MULTILINE,
    )
    if len(found) != 1:
        raise ValueError
    major = int(found[0])
    if major < 21:
        emit(2, f"Выбрана Java {major}. Для игры укажи Java 21 или новее.")
        return
    emit(0, f"В release указана Java {major}.")


def inspect(mods, profile=None, java=None):
    messages = []

    def emit(level, text):
        messages.append((level, text))

    for check, item, label in (
        (check_mods, mods, "папку mods и её JAR"),
        (check_profile, profile, "файл версии Fabric в папке versions"),
        (check_java, java, "файл release в папке Java"),
    ):
        try:
            check(item, emit)
        except READ_ERRORS:
            emit(
                2,
                f"Не удалось проверить {label}. Нужны обычные локальные файлы без ссылок. См. START.txt.",
            )
    return max(code for code, _ in messages), messages


def main():
    p = argparse.ArgumentParser(description="Локальная проверка Shiro Motion")
    p.add_argument("mods", nargs="?")
    p.add_argument("--profile")
    p.add_argument("--java")
    a = p.parse_args()

    def ask(text):
        return input(text + "\n> ").strip().strip('"').strip()

    if a.mods is None:
        print(
            "Ши́ро · Проверка движения. Игра не запускается. Файлы останутся без изменений.\n"
        )
        a.mods = ask("Вставь путь к папке mods выбранной игры и нажми Enter.")
        if not a.mods:
            return 2
        a.profile = ask("Файл версии Fabric из папки versions. Enter для пропуска.")
        a.java = ask("Папка Java игры или путь к javaw.exe. Enter для пропуска.")
    code, messages = inspect(a.mods, a.profile, a.java)
    for severity, text in messages:
        print(("[OK]", "[?]", "[!]")[severity], text)
    print(
        (
            "\nФайлы проверены. Выбери этот же профиль и Java в лаунчере.",
            "\nПроверка неполная. Сверь пункты со знаком вопроса.",
            "\nЕсть ошибки. Исправь пункты с восклицательным знаком до запуска игры.",
        )[code]
    )
    return code


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (KeyboardInterrupt, EOFError):
        raise SystemExit(2)
