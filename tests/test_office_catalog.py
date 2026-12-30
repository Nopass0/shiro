"""Проба подготовки материалов без устройств, личных папок и приложений."""

import json
import struct
from pathlib import Path

import pytest

from bench.office_catalog import TAG, TARGETS, examples, prepare, products, records
from bench.office_folder_verify import SECOND
from shira.deskwork.office import workbook


def test_catalog_samples_are_small_pure_pcm_from_the_named_attempts():
    samples = records()
    data = json.loads(Path("reports/office-folder-cl15.json").read_bytes())
    assert len(samples) == 4 and len(data["attempts"]) == data["population"] == 20
    length = 0
    for s, (i, _) in zip(samples, TARGETS, strict=True):
        assert i in data["verbatim"]
        assert data["attempts"][i - 1] == {
            k: s[k] for k in ("wav", "transcript", "sha256_pcm")
        }
        path = Path("bench/fixtures/office", s["wav"])
        raw = path.read_bytes()
        frames = struct.unpack_from("<I", raw, 40)[0] // 2
        assert len(raw) == 44 + frames * 2
        length += len(raw)
    assert length <= 400000


def test_catalog_will_not_mix_existing_outputs_or_names(tmp_path):
    base = tmp_path / "Каталоги"
    prepare(base)
    assert (base / "fixture").read_bytes() == TAG
    assert all(
        (base / m / "Смена.csv").is_file() and (base / m / "Смена.eml").is_file()
        for m in ("Май", "Июнь", "Июль")
    )
    (base / "Май" / "Смена.csv").write_bytes(b"other")
    with pytest.raises(FileExistsError):
        prepare(base)
    assert (base / "Май" / "Смена.csv").read_bytes() == b"other"


@pytest.mark.parametrize(
    "tamper", ["source", "account", "extra", "formula", "unselected"]
)
def test_catalog_refuses_different_results(tmp_path, tamper):
    prepare(tmp_path / "base")
    folder = tmp_path / "base" / "Июнь"
    dest = folder / "Сверка Shiro 01"
    dest.mkdir()
    grid = [row.copy() for row in SECOND]
    grid[-1][1] = sum(row[1] for row in grid[1:-1])
    rows = [
        [
            "Показатель",
            "Статус",
            "Было",
            "Стало",
            "Разница",
            "Строк",
            "Без значения",
            "Проблема",
        ],
        ["Доход, ₽", "Расхождение", 750, grid[-1][1], grid[-1][1] - 750, 2, 0, None],
    ]

    def write():
        blob = workbook({"Данные": grid, "Сверка": rows})
        (dest / "Сверка.xlsx").write_bytes(blob)

    def check():
        return products(folder, 2, "Склад.xlsx", 1, SECOND)

    write()
    assert check()["input_unchanged"]
    if tamper == "source":
        (folder / "Смена.csv").write_bytes(examples()["Смена.csv"] + b"x")
    elif tamper == "account":
        (dest / "Черновик.eml").write_text("To: placeholder")
    elif tamper == "extra":
        (folder / "Вложено" / "extra.csv").write_bytes(b"x")
    elif tamper == "formula":
        rows[1][3] = "=SUM(A2:A3)"
    else:
        grid[1][3] = 123456
    write()
    with pytest.raises(ValueError):
        check()
