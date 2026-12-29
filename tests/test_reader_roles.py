"""Validate the disjoint templates, model identity and deployed Rust ranking."""

from pathlib import Path
import hashlib
import json
import shutil
import subprocess

import numpy as np
import pytest

from bench.reader_office import generate, FACTS


def test_office_templates_do_not_overlap():
    assert len(FACTS) == 16

    def templates(i):
        return {x for group in FACTS.values() for x in group[i]}

    for offset in (0, 3):
        values = [templates(i + offset) for i in range(3)]
        for j, a in enumerate(values):
            for b in values[j + 1 :]:
                assert not a & b
    controls = []
    for split in ["train", "dev", "test"]:
        rows = list(generate(split, 150))
        assert list(generate(split, 150)) == rows
        for query, source, gold, role in rows:
            assert len(gold) == 1 and source.count(gold[0]) == 1 and role in FACTS
            assert "\t" not in query + source and "\n" not in query + source
            assert " в вторник" not in source.lower()
        controls.append({x[0] for x in rows})
    assert (
        not controls[0] & (controls[1] | controls[2]) and not controls[1] & controls[2]
    )


def test_shipped_role_asset():
    result = json.loads(Path("reports/reader_roles.json").read_bytes())
    raw = Path("models/reader-roles.bin").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == result["role_sha256"]
    assert len(raw) == 4 * result["n"] == 2212
    assert np.isfinite(np.frombuffer(raw, "<f4")).all()
    assert (
        hashlib.sha256(Path("models/reader-focus.bin").read_bytes()).hexdigest()
        == result["init"]
    )


@pytest.mark.skipif(shutil.which("rustc") is None, reason="No Rust compiler")
def test_published_score_from_actual_source_spans(tmp_path):
    # Send all held groups through Rust via the original sentence selection
    # function. Compare whole spans, not Python softmax probabilities.
    src = tmp_path / "cases.tsv"
    rows = list(generate("test"))
    src.write_text("".join(f"{q}\t{row}\n" for q, row, _, _ in rows), encoding="utf8")
    exe = tmp_path / "reader-check.exe"
    subprocess.run(
        ["rustc", "--edition=2021", "-O", "bench/reader_roles.rs", "-o", exe],
        check=True,
    )
    offsets = tmp_path / "result.tsv"
    subprocess.run([exe, src, offsets, "--choose"], check=True)
    lines = offsets.read_text("ascii").splitlines()
    assert len(lines) == len(rows)
    hits = 0
    for row, record in zip(rows, lines, strict=True):
        first, last = map(int, record.split("\t"))
        assert last > first
        hits += row[1].encode("utf8")[first:last].decode("utf8") == row[2][0]
    reference = json.loads(Path("reports/reader_roles.json").read_bytes())
    assert hits == reference["test"]["office"]["residual"]
