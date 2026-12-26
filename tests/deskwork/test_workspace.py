from __future__ import annotations

import json
import os
import socket
import subprocess
import sys

import pytest

from bench.deskwork import choose
from shira.deskwork import Deskwork
from shira.deskwork.folder import STATE, Folder, WorkspaceError
from shira.deskwork.spec import LEDGER_CSV, OUT


def test_existing_unrelated_files_are_never_listed_changed_or_quoted(tmp_path, advance):
    unrelated = tmp_path / "other.txt"
    unrelated.write_bytes(b"outside")
    a = Deskwork.create(tmp_path, 0, 1, 24)
    b = Deskwork.create(tmp_path, 0, 1, 24)
    assert a.path != b.path
    hidden = a.path / "readme-private.txt"
    hidden.write_bytes(b"unknown")
    assert not a.preview(hidden.name)["ok"]
    assert not a.preview(STATE)["ok"]
    assert not a.preview("../other.txt")["ok"]
    assert not a.preview(str(b.path / LEDGER_CSV))["ok"]
    assert not a.preview("file:///etc/hosts")["ok"]
    assert not a.preview("Сайт/../Почта/Письмо-1.eml")["ok"]
    assert advance(a)["status"] == "done"
    assert unrelated.read_bytes() == b"outside" and hidden.read_bytes() == b"unknown"
    assert not list((b.path / "Черновики").iterdir())


@pytest.mark.parametrize("mode", ["file", "link", "hardlink", "directory"])
def test_never_replace_existing_unowned_destination(tmp_path, advance, case, mode):
    state = advance(case, "register")
    destination = case.path / OUT["book"]
    external = tmp_path / "Сверка.xlsx"
    external.write_bytes(b"unrelated")
    if mode == "link":
        destination.symlink_to(external)
    elif mode == "hardlink":
        os.link(external, destination)
    elif mode == "directory":
        destination.parent.rmdir()
        destination.parent.symlink_to(tmp_path, target_is_directory=True)
    else:
        destination.write_bytes(b"unrelated")
    refused = case.step(choose(state))
    assert not refused["ok"]
    assert refused["steps"] == state["steps"]
    assert (
        external.read_bytes() == b"unrelated"
        and destination.read_bytes() == b"unrelated"
    )
    assert not case.preview(OUT["book"])["ok"]


def test_source_or_parent_substitution_blocks_managed_reads(case, tmp_path):
    private = tmp_path / "private"
    private.write_text("Условно личное значение", encoding="utf-8")
    file = case.path / LEDGER_CSV
    file.unlink()
    file.symlink_to(private)
    obs = case.step("files.scan")
    assert not next(x["available"] for x in obs["files"] if x["path"] == LEDGER_CSV)
    assert "личное" not in str(case.preview(LEDGER_CSV))
    assert not case.step("sheet.csv")["ok"]
    assert not case.check()["ok"]
    with pytest.raises(WorkspaceError):
        Deskwork.open(case.path)


def test_symlink_or_renamed_parent_is_not_accepted(tmp_path):
    actual = tmp_path / "actual"
    alias = tmp_path / "alias"
    actual.mkdir()
    alias.symlink_to(actual, target_is_directory=True)
    with pytest.raises(WorkspaceError):
        Deskwork.create(alias, seed=0, rows=24)
    assert not list(actual.iterdir())
    with pytest.raises(WorkspaceError):
        Deskwork.open(actual)
    with pytest.raises(WorkspaceError):
        Deskwork.create(r"\\unrelated\folder", rows=24)


def test_cursor_rejects_generated_name_outside_workspace(case):
    path = case.path / STATE
    state = json.loads(path.read_bytes())
    state["owned"]["../arbitrary"] = "d" * 64
    path.write_text(
        json.dumps(state, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
        encoding="utf-8",
    )
    with pytest.raises(WorkspaceError):
        Deskwork.open(case.path)
    assert not case.step("files.scan")["ok"]


def test_output_rollback_if_cursor_write_fails(case, advance, monkeypatch):
    state = advance(case, "package")
    draft = case.path / OUT["draft"]
    original = draft.read_bytes()
    prior = Folder.write

    def fail_state(self, name, payload, previous=None):
        if name == STATE:
            raise OSError("injected write error")
        return prior(self, name, payload, previous)

    with monkeypatch.context() as m:
        m.setattr(Folder, "write", fail_state)
        refused = case.step(choose(state))
    assert not refused["ok"] and refused["revision"] == state["revision"]
    assert draft.read_bytes() == original
    assert advance(Deskwork.open(case.path))["status"] == "done"


def test_duplicate_process_session_needs_refresh_and_explicit_commands(case):
    copy = Deskwork.open(case.path)
    assert copy.step("files.scan")["ok"]
    assert not case.step("files.scan")["ok"]
    assert not case.pause()["ok"]
    assert not copy.step("mail.send")["ok"]
    assert not copy.step("browser.open.https://example.invalid")["ok"]


def test_no_shell_network_or_external_processes(tmp_path, advance, monkeypatch):
    def unavailable(*args, **kwargs):
        pytest.fail("unexpected network or process call")

    for module, name in (
        (socket, "socket"),
        (socket, "getaddrinfo"),
        (os, "system"),
        (subprocess, "Popen"),
    ):
        monkeypatch.setattr(module, name, unavailable)
    assert advance(Deskwork.create(tmp_path, rows=27))["status"] == "done"


def test_runtime_has_no_third_party_import_requirement(tmp_path):
    cmd = """
from shira.deskwork import Deskwork
from bench.deskwork import choose
import sys
d=Deskwork.create(sys.argv[1],rows=24)
s=d.observe()
while s["status"]=="active":
    s=d.step(choose(s))
    assert s["ok"]
assert s["status"]=="done" and d.check()["ok"]
"""
    subprocess.run(
        [sys.executable, "-S", "-B", "-c", cmd, str(tmp_path)], check=True, timeout=30
    )
