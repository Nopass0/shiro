"""Проверка синтетического письма, приоритета выбора и ветвления без внешних файлов."""

from base64 import b64decode, b64encode
from decimal import Decimal

import pytest

from bench.office_conditional import (
    FOLDERS,
    GOAL,
    contents,
    examples,
    prepare,
    recording,
)
from integrations.office.totals import inspect
from shira.deskwork.office import read_book


def test_local_pcm_identity_and_goal():
    clip = recording()
    assert clip["expected"] == GOAL
    assert clip["wav"] == "review-04.wav"
    assert clip["seconds"] == pytest.approx(3.9146875)
    assert 4 in set(clip["verbatim_cl15"]) & set(clip["verbatim_q7"])


def request(i, ids):
    raw = examples(i)["Восток.eml"]
    return inspect(
        {
            "kind": "eml",
            "sheet": 0,
            "encoding": "auto",
            "selected": ids,
            "data": b64encode(raw).decode("ascii"),
            "audit": True,
            "differences": True,
        }
    )


@pytest.mark.parametrize("row", [0, 1])
def test_same_attachment_layout_different_outcome(row):
    data = request(row, [1])
    other = request(row, [3])
    assert other["audit_columns"] == [3]
    assert data["audit_columns"] == ([1] if row == 0 else [])
    saved = read_book(b64decode(data["output"], validate=True))
    mail = read_book(b64decode(data["audit"], validate=True))
    assert saved["Сверка"][1][3:5] == [Decimal(945), Decimal(-5 if row == 0 else 0)]
    assert len(mail["Сверка"]) == (2 if row == 0 else 1)


def test_condition_rejects_changed_source_extra_file_and_wrong_cell(tmp_path):
    base = tmp_path / "condition"
    prepare(base)
    with pytest.raises(FileExistsError):
        prepare(base)
    folder = base / FOLDERS[1] / "Сверка Shiro 01"
    folder.mkdir()
    saved = folder / "Сверка.xlsx"
    saved.write_bytes(b64decode(request(1, [1])["output"]))
    assert contents(base, 1)["saved_files"] == ["Сверка.xlsx"]
    extra = folder / "Черновик сверки 01.eml"
    extra.write_bytes(b"injected")
    with pytest.raises(ValueError, match="ветка вывода"):
        contents(base, 1)
    extra.unlink()
    saved.write_bytes(b64decode(request(1, [3])["output"]))
    with pytest.raises(ValueError, match="неверное поле"):
        contents(base, 1)
    (folder.parent / "Восток.eml").write_bytes(b"replace")
    with pytest.raises(ValueError, match="Исходник изменён"):
        contents(base, 1)
