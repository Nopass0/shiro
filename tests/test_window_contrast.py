"""Check the second safeguard benchmark, without photos or predictions."""

from collections import Counter

import pytest

from bench.window_contrast import boards, registry


def test_only_previously_unseen_photographers():
    rows = list(registry())
    assert len(rows) == 48
    assert len({r["sha256"] for _, r, _ in rows}) == 48
    assert len({r["url"].split("/")[4] for _, r, _ in rows}) == 48
    assert all(q.shape == (4, 2) for _, _, q in rows)


@pytest.mark.parametrize("pair", range(12))
def test_known_numeric_questions_and_duplicates(pair):
    image, tasks = list(boards())[pair]
    assert image.ndim == 3
    assert Counter(t.kind for t in tasks) == {
        "unique": 4,
        "changed": 16,
        "appended": 4,
        "single": 1,
        "duplicate": 1,
        "subphrase": 1,
    }
    valid = {q.text for q in tasks if q.box is not None}
    assert len(valid) == 4
    for q in tasks:
        if q.kind == "changed":
            assert q.text not in valid
            assert any(
                sum(c != d for c, d in zip(good, q.text, strict=True)) == 1
                for good in valid
            )
