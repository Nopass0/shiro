"""Prepare and independently grade tiny, synthetic Notepad and Explorer examples.

No input, clipboard, application launch, cleanup, arbitrary paths or personal files.
Each invocation prints only a random case name, synthetic filenames and hashes.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import secrets
import stat
from email import policy
from email.parser import BytesParser
from pathlib import Path

ORIGINAL = "ROW-117 START\r\n".encode("utf-16")
CHANGED = "ROW-117 STARTРоза\r\n".encode("utf-16")
OTHER = "ROW-171 OTHER\r\n".encode("utf-16")
SENTINEL = b"KEEP THIS COPY\r\n"
MATCH = "Test-117.txt"
NEAR = "Test-171.txt"
CHILD = "Копии Shiro"
MARK = "fixture.id"
LETTER = "Письмо Shiro"
LETTER_PHASES = ("letter-copy", "letter-edited", "letter-draft")
PHASES = ("initial", "saved", "copied", "conflict", "preserved", *LETTER_PHASES)


def require(test):
    if not test:
        raise ValueError("fixture")


def ordinary(path: Path, folder: bool):
    info = path.lstat()
    attrs = getattr(info, "st_file_attributes", 0)
    require(not attrs & stat.FILE_ATTRIBUTE_REPARSE_POINT)
    if folder:
        require(stat.S_ISDIR(info.st_mode))
    else:
        require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1)
    return info


def directory(path: Path):
    # Walk lexically from the drive root. Do not resolve a redirect first.
    require(path.is_absolute() and ".." not in path.parts)
    if os.name == "nt":
        import ctypes

        require(re.fullmatch(r"[A-Za-z]:", path.drive))
        require(ctypes.windll.kernel32.GetDriveTypeW(path.anchor) in (3, 6))
    for component in (*reversed(path.parents), path):
        ordinary(component, True)


def temporary():
    # Avoid tempfile's fallback to an unrelated current directory.
    top = Path(os.environ["TEMP"] if os.name == "nt" else os.environ["TMPDIR"])
    directory(top)
    return top


def write_new(path: Path, data: bytes):
    directory(path.parent)
    with path.open("xb") as file:
        file.write(data)
    check_file(path, data)


def check_file(path: Path, expected: bytes):
    directory(path.parent)
    info = ordinary(path, False)
    require(info.st_size == len(expected))
    with path.open("rb") as file:
        opened = os.fstat(file.fileno())
        require(os.path.samestat(info, opened))
        data = file.read(len(expected) + 1)
    require(data == expected)
    return hashlib.sha256(data).hexdigest()


def create():
    name = "ShiroQA-" + secrets.token_hex(8)
    base = temporary() / name
    base.mkdir(mode=0o700)
    directory(base)
    write_new(base / MARK, name.encode("ascii"))
    source = base / "Source"
    source.mkdir(mode=0o700)
    write_new(source / MATCH, ORIGINAL)
    write_new(source / NEAR, OTHER)
    return name


def check_letter(source: Path, phase: str):
    folder = source / LETTER
    directory(folder)
    expected = ORIGINAL if phase == "letter-copy" else CHANGED
    digest = check_file(folder / MATCH, expected)
    names = {MATCH}
    eml = folder / (MATCH + ".eml")
    if phase == "letter-draft":
        names.add(eml.name)
        info = ordinary(eml, False)
        require(0 < info.st_size < 8192)
        with eml.open("rb") as file:
            require(os.path.samestat(info, os.fstat(file.fileno())))
            packet = file.read(8192)
        require(len(packet) == info.st_size)
        mail = BytesParser(policy=policy.default).parsebytes(packet)
        headers = [k.lower() for k in mail]
        require(
            sorted(headers) == ["content-type", "mime-version", "subject", "x-unsent"]
        )
        require(not mail.defects and mail["X-Unsent"] == "1")
        require(mail.get_content_type() == "multipart/mixed")
        parts = list(mail.iter_parts())
        require(
            len(parts) == 2
            and all(not p.is_multipart() and not p.defects for p in parts)
        )
        body, attachment = parts
        require(mail["Subject"] == f"Документ «{MATCH}»")
        require(body.get_content_type() == "text/plain")
        require(
            body.get_content().replace("\r\n", "\n")
            == "Добрый день!\n\nПрилагаю документ для проверки."
        )
        require(list(mail.iter_attachments()) == [attachment])
        require(attachment.get_filename() == MATCH and attachment.is_attachment())
        require(attachment.get_payload(decode=True) == expected)
    require({p.name for p in folder.iterdir()} == names)
    print("working-copy", digest)


def check(name: str, phase: str):
    require(re.fullmatch(r"ShiroQA-[0-9a-f]{16}", name))
    require(phase in PHASES)
    root = temporary() / name
    check_file(root / MARK, name.encode("ascii"))
    source = root / "Source"
    unchanged = phase == "initial" or phase in LETTER_PHASES
    first = check_file(source / MATCH, ORIGINAL if unchanged else CHANGED)
    other = check_file(source / NEAR, OTHER)
    destination = source / CHILD
    if phase in LETTER_PHASES:
        require(not os.path.lexists(destination))
        check_letter(source, phase)
    elif phase in ("initial", "saved"):
        require(not os.path.lexists(destination))
    else:
        require(check_file(destination / MATCH, CHANGED) == first)
        if phase == "conflict":
            write_new(destination / NEAR, SENTINEL)
        if phase in ("conflict", "preserved"):
            check_file(destination / NEAR, SENTINEL)
        else:
            require(not os.path.lexists(destination / NEAR))
    print(name, phase, "OK")
    print(MATCH, first)
    print(NEAR, other)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("new", *PHASES))
    parser.add_argument("case", nargs="?")
    args = parser.parse_args()
    try:
        if args.phase == "new":
            require(args.case is None)
            check(create(), "initial")
        else:
            require(args.case is not None)
            check(args.case, args.phase)
    except (OSError, KeyError, ValueError, TypeError):
        parser.exit(1, "No match or unsafe fixture. No existing files were changed.\n")


if __name__ == "__main__":
    main()
