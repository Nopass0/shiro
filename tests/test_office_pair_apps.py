"""Изолированное открытие только канонической пары из проверяемой сводки."""

from __future__ import annotations

import base64
import io
import os
import zipfile
from xml.etree import ElementTree

import numpy as np
import pytest

from bench.office_pair_apps import capture, generated
from integrations.office.pair_win import (
    PROFILE,
    Failure,
    Session,
    arguments,
    environment,
    installed,
    painted,
    validate,
)
from shira.deskwork.office import read_book


def test_synthetic_pair_excludes_source_records_and_retains_signed_cents():
    total = set()
    for i in range(20):
        packet, truth = generated(73914620 + i, 2 + i % 4)
        checked, content = validate(packet)
        assert list(read_book(content["Calc"])) == ["Сверка"]
        assert checked["count"] >= 6
        assert len(checked["rows"]) == len(truth) == 2 + i % 4
        for row in truth:
            total.update(row[1:])
        for data in content.values():
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                for name in z.namelist():
                    assert "Учебная группа" not in z.read(name).decode()
    assert min(total) < 0 < max(total) and 0 in total and (1 in total or -1 in total)


def test_tampered_office_file_is_rejected_before_starting_even_one_instance(tmp_path):
    p = generated(3775298, 2)[0]
    other = generated(3775299, 2)[0]
    data = io.BytesIO(base64.b64decode(p["report"]))
    with zipfile.ZipFile(data, "a") as z:
        z.writestr("notes.txt", "unrelated")
    for edit in [
        {"report": other["report"]},
        {"summary": other["summary"]},
        {"report": base64.b64encode(data.getvalue()).decode()},
        {"target": "folder"},
    ]:
        with pytest.raises(ValueError):
            Session({**p, **edit}, tmp_path, tmp_path)
        assert list(tmp_path.iterdir()) == []


def test_fixed_command_excludes_local_profile_and_environment(tmp_path, monkeypatch):
    profile = tmp_path / "рабочее место" / "private"
    destination = tmp_path / "Shiro-abcdef012345.xlsx"
    args = arguments(tmp_path, profile, destination)
    assert args[-1] == str(destination) and args[-2] == "--view"
    assert not any(
        x.startswith(("--accept", "--invisible", "--headless")) for x in args
    )
    assert args[1] == "-env:UserInstallation=" + profile.as_uri()
    monkeypatch.setenv("SystemRoot", str(tmp_path))
    monkeypatch.setenv("IGNORED", "no")
    env = environment(tmp_path, tmp_path)
    assert "IGNORED" not in env and env["USERPROFILE"] == str(tmp_path)
    assert env["TEMP"] == env["TMP"] == str(tmp_path)
    cfg = ElementTree.fromstring(PROFILE.format(zoom=113))
    assert not cfg.findall(".//node")
    assert [f.text for f in cfg.findall(".//value")].count("113") == 2
    with pytest.raises(Failure):
        arguments(tmp_path, profile, destination.with_suffix(".eml"))


def test_missing_header_or_unpainted_body_rejects():
    image = np.full((545, 890, 3), 250, np.uint8)
    assert not painted(image)
    image[240:265, 60:748] = (93, 72, 23)
    assert not painted(image)
    image[278:288, 115:134] = 0
    assert painted(image)
    assert not painted(image[:290])


@pytest.mark.skipif(os.name == "nt", reason="Отдельный ручной стенд для Windows")
def test_no_opening_on_other_platforms(tmp_path):
    with pytest.raises(Failure, match="os"):
        installed()
    with pytest.raises(ValueError):
        capture(36382518, 1, tmp_path)
