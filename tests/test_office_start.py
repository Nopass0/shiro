"""Учебные входные копии и инструкция распаковываются без привязки к машине."""

from email import policy
from email.parser import BytesParser
from pathlib import Path
from zipfile import ZipFile

import pytest

from bench.office_start import build, check_all, materials


def test_archive(tmp_path):
    path = tmp_path / "Первая проверка.zip"
    assert build(path) == 13
    first = path.read_bytes()
    with pytest.raises(FileExistsError):
        build(path)
    assert path.read_bytes() == first
    with ZipFile(path) as z:
        assert len(z.namelist()) == 20
        assert z.testzip() is None
        assert all(
            ".." not in Path(p).parts and not Path(p).is_absolute()
            for p in z.namelist()
        )
        z.extractall(tmp_path / "Учебные копии")
    d = tmp_path / "Учебные копии"
    files = {
        p.relative_to(d).as_posix(): p.read_bytes() for p in d.rglob("*") if p.is_file()
    }
    assert files == materials()
    assert check_all(files) == 13
    assert len([k for k in files if k.endswith(".xlsx")]) == 7
    assert len([k for k in files if k.endswith(".csv")]) == 10
    assert "Выбрать по окну" in files["00 Начни здесь.txt"].decode("utf-8-sig")


def test_unsent_input():
    samples = [raw for name, raw in materials().items() if name.endswith(".eml")]
    letter, bill = samples
    mail = BytesParser(policy=policy.default).parsebytes(letter)
    assert set(mail) == {"X-Unsent", "Subject", "MIME-Version", "Content-Type"}
    assert mail["X-Unsent"] == "1"
    assert [item.get_content_type() for item in mail.iter_attachments()] == ["text/csv"]
    mail = BytesParser(policy=policy.default).parsebytes(bill)
    assert set(mail) == {"X-Unsent", "Subject", "MIME-Version", "Content-Type"}
    assert mail["X-Unsent"] == "1"
    assert [item.get_content_type() for item in mail.iter_attachments()] == [
        "text/csv",
        "image/png",
    ]
