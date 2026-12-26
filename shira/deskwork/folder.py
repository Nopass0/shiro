"""A private workspace. Only predefined files, no recursion through user data."""

from __future__ import annotations

import hashlib
import os
import re
import stat
import tempfile
from contextlib import contextmanager
from pathlib import Path

STATE = ".deskwork.json"
LOCK = ".deskwork.lock"
SIZE_LIMIT = 8 * 1024 * 1024
ROOT_NAME = re.compile(r"ShiroDesk-[A-Z]{3}-\d{4}-[a-z0-9_]{8}")


class WorkspaceError(ValueError):
    pass


def digest(data):
    return hashlib.sha256(data).hexdigest()


def _plain(info, directory):
    ok = (
        stat.S_ISDIR(info.st_mode)
        if directory
        else stat.S_ISREG(info.st_mode) and info.st_nlink == 1
    )
    return ok and not (
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def _directory(path):
    raw = os.fsdecode(os.fspath(path))
    if not raw or raw.startswith(("//", "\\\\")) or ".." in Path(raw).parts:
        raise WorkspaceError("Выберите обычную локальную папку.")
    p = Path(raw).absolute()
    if os.name == "nt":
        if not re.fullmatch(r"[a-zA-Z]:", p.drive):
            raise WorkspaceError("Сетевые каталоги не поддерживаются.")
        import ctypes

        if ctypes.windll.kernel32.GetDriveTypeW(p.anchor) == 4:
            raise WorkspaceError("Используйте локальный диск.")
    for d in (*reversed(p.parents), p):
        if not _plain(d.lstat(), True):
            raise WorkspaceError("Ссылки в пути к папке не разрешены.")
    return p


class Folder:
    """Generated file names form a strict allowlist. No user-controlled paths."""

    def __init__(self, path):
        self.path = _directory(path)
        if not ROOT_NAME.fullmatch(self.path.name):
            raise WorkspaceError("Это не папка учебного сеанса.")
        self.root_stat = self.path.lstat()
        self.names = {STATE, LOCK}
        self.directories = {}

    @classmethod
    def new(cls, root, code):
        base = _directory(root)
        path = tempfile.mkdtemp(prefix=f"ShiroDesk-{code}-", dir=base)
        return cls(path)

    def configure(self, names, *, new=False):
        self.names.update(names)
        dirs = set()
        for name in names:
            parts = name.split("/")
            if len(parts) > 2 or any(
                not re.fullmatch(r"[\w .-]+", s) or s in (".", "..") for s in parts
            ):
                raise WorkspaceError("Недопустимое имя файла задания.")
            if len(parts) == 2:
                dirs.add(parts[0])
        for name in sorted(dirs):
            p = self.path / name
            if new:
                p.mkdir(mode=0o700)
            info = p.lstat()
            if not _plain(info, True):
                raise WorkspaceError("Папка задания подменена.")
            self.directories[name] = info

    def location(self, name):
        if not isinstance(name, str) or name not in self.names:
            raise WorkspaceError("Этот файл не относится к практике.")
        if not os.path.samestat(_directory(self.path).lstat(), self.root_stat):
            raise WorkspaceError("Корневая папка была заменена.")
        p = self.path / name
        if p.parent != self.path:
            meta = p.parent.lstat()
            if not _plain(meta, True) or not os.path.samestat(
                self.directories[p.parent.name], meta
            ):
                raise WorkspaceError("Рабочая папка была заменена.")
        return p

    def _handle(self, name, write=False):
        path = self.location(name)
        before = path.lstat()
        if not _plain(before, False) or before.st_size > SIZE_LIMIT:
            raise WorkspaceError("Файл должен быть обычным и небольшим, без ссылок.")
        flags = os.O_RDWR if write else os.O_RDONLY
        flags |= (
            getattr(os, "O_BINARY", 0)
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_NONBLOCK", 0)
        )
        fd = os.open(path, flags)
        try:
            now = os.fstat(fd)
            if not _plain(now, False) or not os.path.samestat(now, before):
                raise WorkspaceError("Во время чтения файл был заменён.")
            return os.fdopen(fd, "r+b" if write else "rb")
        except BaseException:
            os.close(fd)
            raise

    def read(self, name, checksum=None):
        with self._handle(name) as f:
            data = f.read(SIZE_LIMIT + 1)
        if len(data) > SIZE_LIMIT or (
            checksum is not None and digest(data) != checksum
        ):
            raise WorkspaceError(
                "Файл изменён вне сеанса. Исходные материалы должны оставаться неизменными."
            )
        return data

    def size(self, name):
        p = self.location(name)
        info = p.lstat()
        if not _plain(info, False) or info.st_size > SIZE_LIMIT:
            raise WorkspaceError("Неожиданный тип файла.")
        return info.st_size

    @contextmanager
    def lock(self):
        with self._handle(LOCK, True) as f:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            # Closing this descriptor releases the advisory lock on both platforms.
            yield

    def write(self, name, payload, previous=None):
        """Install a single file. Never replace an unrecognized file."""
        if len(payload) > SIZE_LIMIT:
            raise WorkspaceError("Слишком большой результат.")
        target = self.location(name)
        fd, temp = tempfile.mkstemp(prefix=".part-", dir=target.parent)
        staged = Path(temp)
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(payload)
            self.location(name)
            if previous is None:
                # No replacement semantics even if another file appeared meanwhile.
                if os.name == "nt":
                    os.rename(staged, target)
                else:
                    os.link(staged, target, follow_symlinks=False)
            else:
                self.read(name, previous)
                os.replace(staged, target)
        finally:
            staged.unlink(missing_ok=True)

    def commit(self, state, stamp, change=None):
        """One user step publishes at most one output and the updated cursor."""
        if change is None:
            self.write(STATE, state, stamp)
            return
        name, payload, old = change
        try:
            if old is None:
                self.size(name)
                raise WorkspaceError("Файл с таким именем уже существует вне практики.")
            before = self.read(name, old)
        except FileNotFoundError:
            before = None
            old = None
        self.write(name, payload, old)
        try:
            self.write(STATE, state, stamp)
        except BaseException:
            if before is None:
                self.read(name, digest(payload))
                self.location(name).unlink()
            else:
                self.write(name, before, digest(payload))
            raise
