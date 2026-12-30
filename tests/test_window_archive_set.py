"""Privacy and sampling invariants. No downloads or third-party inputs."""

import zlib

import numpy as np
import pytest

from bench.window_archive_set import candidates, earlier_ranges, image_bytes, key, stats


def test_vertical_labels_with_ambiguous_anchor_use_complete_annotations():
    labels = [
        ("Review", (0.12, 0.12, 0.22, 0.16)),
        ("Review", (0.13, 0.13, 0.23, 0.16)),
        ("Other Record", (0.12, 0.18, 0.32, 0.22)),
        ("Other Record", (0.65, 0.75, 0.90, 0.79)),
        ("Item-56", (0.12, 0.26, 0.23, 0.30)),
        ("Separate", (0.40, 0.28, 0.58, 0.31)),
    ]
    found = list(candidates(labels))
    assert found == [
        ("review", (0.13, 0.13, 0.22, 0.16), "word", 2),
        ("other record", None, "two", 2),
        ("item-56", (0.12, 0.26, 0.23, 0.30), "number", 2),
    ]
    summary = stats([("fixture.png", (0, 1000, 0), found, labels)])
    assert (
        summary["frames"] == 1 and summary["targets"] == 2 and summary["ambiguous"] == 1
    )
    assert (
        "review" not in str(summary).lower() and "fixture" not in str(summary).lower()
    )


def test_earlier_ranges_are_stable_and_an_invalid_cache_fails_closed(
    tmp_path, monkeypatch
):
    before = list(earlier_ranges())
    assert before == list(earlier_ranges()) and len(before) == 140
    assert all(b - a == 16 * 2**20 and a >= 0 for a, b in before)

    def no_net(*args):
        pytest.fail("local evaluation must never make a network request")

    monkeypatch.setattr("bench.window_archive_set.fetch", no_net)
    name = "fixture.png"
    info = (0, 540, zlib.crc32(bytes(540)))
    with pytest.raises(ValueError, match="Missing"):
        image_bytes(tmp_path, "test", name, info)
    f = tmp_path / "test" / (key(name) + ".png")
    f.parent.mkdir()
    f.write_bytes(np.ones(540, np.uint8).tobytes())
    with pytest.raises(ValueError, match="checksum"):
        image_bytes(tmp_path, "test", name, info)


def test_archive_negative_examples_and_balanced_counts_are_private():
    from bench.window_archive import grade, paired, probes, summary

    text = "example"
    target = (0.05, 0.09, 0.22, 0.21)
    labels = [(text, target), ("Exmaple", target), ("Duplicate", target)]
    positive = (text, target, "word", 3)
    repeat = ("duplicate", None, "word", 3)
    tested = list(probes([positive, repeat], labels))
    assert len(tested) == 3
    assert tested[0] == (text, target, "target", "word")
    assert tested[1][0] not in {s.lower() for s, _ in labels}
    assert tested[1][1:] == (None, "edit", "word")
    assert tested[2] == ("duplicate", None, "repeat", "word")
    assert tested == list(probes([positive, repeat], labels))
    shape = (100, 400, 3)
    assert grade(None, target, shape) == "skip"
    assert grade(target, target, shape) == "hit"
    assert grade((0.22, 0.1, 0.3, 0.13), target, shape) == "wrong"
    assert grade(target, None, shape) == "proposed"
    with pytest.raises(ValueError):
        grade((-0.1, 0.1, 0.3, 0.13), target, shape)
    rows = [
        ("target", "word", "hit", text),
        ("target", "word", "hit", text),
        ("target", "word", "skip", "private"),
        ("edit", "word", "proposed", "private"),
    ]
    table = summary(rows)
    assert table["target"]["coverage"] == 0.66667
    assert table["target"]["conditional_accuracy"] == 1.0
    assert table["by_caption"]["macro_hit_rate"] == 0.5
    assert table["by_caption"]["all_correct"] == 1
    assert paired(rows, rows)["target"]["hit_hit"] == 2
    with pytest.raises(ValueError):
        paired(rows, rows[::-1])
    for source in (text, "private"):
        assert source not in str(table)
        assert source not in str(paired(rows, rows))


def test_no_incoming_permission_can_be_inferred_from_a_display_box():
    from bench.window_archive import allowed

    assert allowed([], False, "Invoice") == "budget"
    assert allowed([], True, "Password") == "protected"
    assert allowed([], True, "Invoice") == ""


def test_error_diagnostic_counts_boxes_at_the_annotation_only():
    from bench.window_archive import evidence

    box = (0.1, 0.2, 0.3, 0.4)
    shape = (70, 180)
    parts = [(0.42, 0.2, 0.62, 0.4, "example", 1.0)]
    assert evidence(parts, box, "example", shape) == "no_primary_box"
    parts.append((*box, "distant", 0.99))
    assert evidence(parts, box, "example", shape) == "other"
    parts.append((*box, "ехаmple", 0.99))
    assert evidence(parts, box, "example", shape) == "lookalike"
    parts.append((*box, "example", 0.92))
    assert evidence(parts, box, "example", shape) == "literal"
