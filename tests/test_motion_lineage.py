import json
import tarfile

import pytest

from bench import motion_lineage as line


def test_reused_tar_allowed_only_from_other_evaluations():
    names = line.entries()
    rows = line.reference()
    assert len({r["episode"] for r in rows + names}) == 453
    pub = {r["episode"]: r["fold"] for r in rows + names}
    line.verify_names(pub)
    pub[names[-1]["episode"]] = "train"
    with pytest.raises(ValueError):
        line.verify_names(pub)


def test_wrong_version_or_raw_session_not_exported(monkeypatch):
    def fetch(row):
        if row["episode"] == line.CANDIDATES[0][0]:
            return "secret-session"
        if row["episode"] in {line.CANDIDATES[i][0] for i in (1, 2)}:
            return "other-session"
        return "secret-session" if row["fold"] == "train" else row["episode"]

    data = line.identities(fetch)
    assert "secret-session" not in str(data) and "other-session" not in str(data)
    assert data["reference_sessions"] == 1
    first, second, third = data["candidates"][:3]
    assert first["same_session_as_training"] and not first["eligible"]
    assert second["eligible"]
    assert third["same_test_session"] and not third["eligible"]


def test_tar_info_read_is_bounded(monkeypatch):
    row = line.entries()[0]
    raw = json.dumps(
        {"session_id": "scratch-session", "contractor_alias": "private"}
    ).encode()
    info = tarfile.TarInfo(row["episode"] + "/info.json")
    info.size = len(raw)

    def fake(_path, _pos, n):
        assert n < 10000
        return (info.tobuf() + raw).ljust(n, b"\0")

    monkeypatch.setattr(line.stream, "piece", fake)
    assert line.session(row) == line.stream.digest(b"scratch-session")
    info.name = "../info.json"
    with pytest.raises(ValueError):
        line.session(row)


def test_same_content_even_when_episode_changes(tmp_path):
    p = tmp_path / "seen.json"
    p.write_text(json.dumps({"episode": "c10/09999", "value": "1" * 64}))
    ids, checks = line.protected_files([p])
    good = {"episode": "c08/09996", "sha256": "2" * 64, "actions_sha256": "3" * 64}
    line.guard(good, ids, checks)
    fail = {"episode": "c08/09997", "sha256": "4" * 64, "actions_sha256": "5" * 64}
    for key, v in (("sha256", "1" * 64), ("episode", "c10/09999"), *good.items()):
        with pytest.raises(ValueError):
            line.guard({**fail, key: v}, ids, checks)
