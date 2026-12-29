"""Извлечение только проверенного дистрибутива Calc без запуска MSI."""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import struct
import subprocess
from pathlib import Path, PureWindowsPath

DIGEST = "ee44cbdb322e78eb730ccc4f6a3363443f71918b8ac7970dd3297a44da4588db"
SIZE = 376_360_960
CAB_SIZE = 356_131_633
ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz._"
ROOT = "INSTALLLOCATION"


def require(ok):
    if not ok:
        raise ValueError("Неожиданная структура проверяемого пакета LibreOffice.")


def stream_name(raw):
    # В именах потоков таблиц MSI пары из 64 символов упакованы в один знак.
    out = []
    for char in raw:
        n = ord(char)
        if 0x3800 <= n < 0x4800:
            out.extend((ALPHABET[n % 64], ALPHABET[(n - 0x3800) // 64]))
        elif 0x4800 <= n < 0x4840:
            out.append(ALPHABET[n - 0x4800])
        else:
            out.append(char)
    return "".join(out)


def rows(data, widths):
    require(len(data) % sum(widths) == 0)
    count = len(data) // sum(widths)
    columns, pos = [], 0
    for width in widths:
        fmt = "<" + str(count) + ("H" if width == 2 else "I")
        columns.append(struct.unpack_from(fmt, data, pos))
        pos += width * count
    return zip(*columns, strict=True)


def part(raw):
    name = raw.split("|")[-1]
    require(
        re.fullmatch(r"[A-Za-z0-9_@.-]{1,90}", name)
        and not name.endswith(".")
        and not PureWindowsPath(name).is_reserved()
    )
    return name


def destinations(table):
    pool, data = table("_StringPool"), table("_StringData")
    require(pool[:4] == struct.pack("<I", 65001))
    strings, pos = [""], 0
    for length, _ in struct.iter_unpack("<HH", pool[4:]):
        strings.append(data[pos : pos + length].decode("utf8"))
        pos += length
    require(pos == len(data))
    dirs = {
        strings[k]: (strings[parent], strings[name])
        for k, parent, name in rows(table("Directory"), (2, 2, 2))
    }
    components = {
        strings[k]: strings[d]
        for k, _, d, *_ in rows(table("Component"), (2, 2, 2, 2, 2, 2))
    }
    targets = {}
    for k, c, n, size, *_ in rows(table("File"), (2, 2, 2, 4, 2, 2, 2, 4)):
        identifier = part(strings[k])
        require(identifier == strings[k])
        names = [part(strings[n])]
        directory = components[strings[c]]
        for _ in range(32):
            if directory in (ROOT, "TARGETDIR"):
                break
            directory, title = dirs[directory]
            name = title.split(":")[0]
            if name != ".":
                names.append(part(name))
        require(directory in (ROOT, "TARGETDIR"))
        # Не переносим системные файлы, шрифты, справку и службы установки.
        if directory == ROOT and names[-1] not in {"help", "readmes"}:
            targets[identifier] = (Path(*reversed(names)), size - 2**31)
    require(
        len(targets) == len({str(p).casefold() for p, _ in targets.values()}) == 13819
    )
    return targets


def read(msi):
    import olefile

    require(msi.is_file() and not msi.is_symlink() and msi.stat().st_size == SIZE)
    with msi.open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == DIGEST)
        f.seek(0)
        with olefile.OleFileIO(f) as src:
            names = {stream_name(n[0]): n for n in src.listdir() if len(n) == 1}

            def table(name):
                return src.openstream(names["\u4840" + name]).read()

            targets = destinations(table)
            key = names["libreoffice1.cab"]
            require(src.get_size(key) == CAB_SIZE)
            cab = src.openstream(key).read()
    # Команда expand получает ровно один CAB с простыми названиями файлов.
    size, offset, count = (
        struct.unpack_from(fmt, cab, n)[0]
        for fmt, n in (("<I", 8), ("<I", 16), ("<H", 28))
    )
    require(cab[:4] == b"MSCF" and size == CAB_SIZE and count == 19433)
    files = {}
    for _ in range(count):
        end = cab.index(0, offset + 16)
        name = cab[offset + 16 : end].decode("ascii")
        require(part(name) == name)
        files[name] = struct.unpack_from("<I", cab, offset)[0]
        offset = end + 1
    require(len({n.casefold() for n in files}) == count)
    require(all(files[k] == n for k, (_, n) in targets.items()))
    return targets, cab


def unpack(msi, folder):
    if os.name != "nt":
        raise RuntimeError("Распаковка предназначена для отдельного стенда Windows.")
    targets, cab = read(msi)
    folder.mkdir(exist_ok=False)
    raw = folder / "raw"
    raw.mkdir()
    package = folder / "libreoffice1.cab"
    package.write_bytes(cab)
    del cab
    exe = Path(os.environ["SystemRoot"]) / "System32" / "expand.exe"
    subprocess.run(
        [str(exe), str(package), "-F:*", str(raw)],
        stdout=subprocess.DEVNULL,
        check=True,
        timeout=420,
    )
    package.unlink()
    office = folder / "office"
    created = set()
    for key, (path, size) in targets.items():
        source = raw / key
        require(
            source.is_file()
            and source.stat().st_size == size
            and not source.is_symlink()
        )
        dest = office / path
        if dest.parent not in created:
            dest.parent.mkdir(exist_ok=True, parents=True)
            created.add(dest.parent)
        source.rename(dest)
    for required in ("scalc.exe", "mergedlo.dll", "bootstrap.ini", "services.rdb"):
        require((office / "program" / required).is_file())
    print(f"В отдельный каталог извлечено {len(targets)} файлов LibreOffice.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("msi", type=Path)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    unpack(args.msi.resolve(strict=True), args.folder.resolve())


if __name__ == "__main__":
    main()
