"""No GL required. Ensure mismatches cannot disappear during aggregation."""

from __future__ import annotations

import struct

import pytest

from bench import motion_packed_area as q


def synthetic():
    raw = bytearray(struct.pack(">III", len(q.SIZES), q.WARM, q.TIMED))
    for j, (w, h) in enumerate(q.SIZES):
        raw.extend(struct.pack(">IIIQ", w, h, 4 if j < 2 else 8, 1234))
        for i in range(q.WARM + q.TIMED):
            raw.extend(struct.pack(">QQQ", 1_000_000 if i == 0 else 491, 233, 87))
            mismatch = int(j == 2 and i == 4)
            raw.extend(struct.pack(">IIQII", mismatch, mismatch, mismatch, 1, 0))
            raw.extend(struct.pack(">IIQII", 50, 1, 50, 1, 1))
    return bytes(raw)


def test_capture_reference_keeps_cold_mismatches_but_timing_excludes_them():
    table = q.parse(synthetic())
    methods = table["1280x720"]["methods"]
    assert methods["pyramid"]["cold_us"] == 1000
    assert methods["pyramid"]["warm"]["mean_us"] == 0.491
    assert methods["fused"]["different_frames"] == 1
    assert methods["fused"]["different_rgb_bytes"] == 1
    assert methods["single"]["different_frames"] == q.WARM + q.TIMED
    assert methods["single"]["different_rgb_bytes"] == 50 * (q.WARM + q.TIMED)
    with pytest.raises(ValueError, match="Unexpected"):
        q.parse(synthetic() + b"\0")
    with pytest.raises((ValueError, struct.error)):
        q.parse(synthetic()[:-1])


def test_recorded_gl_observations_keep_the_exact_jar_pointer_and_failures():
    import json
    from pathlib import Path

    rec = json.loads(Path("reports/motion-packed-area.json").read_bytes())
    assert not rec["production_changes"]
    assert rec["jar"] == q.KNOWN
    assert rec["sources"] == {p.name: q.cpu.sha(p) for p in q.SOURCES}
    assert rec["warmup"] == q.WARM and rec["timed"] == q.TIMED
    assert [f"{x}x{y}" for x, y in q.SIZES] == list(rec["sizes"])
    rows = list(rec["sizes"].values())
    assert sum(r["bytes_per_method"] for r in rows) == q.CHANNELS * len(rows) * (
        q.TIMED + q.WARM
    )
    assert rec["identical"] == all(
        not r["methods"]["fused"]["different_rgb_bytes"]
        and not r["methods"]["fused"]["different_decisions"]
        for r in rows
    )
    assert sum(r["methods"]["single"]["different_key_proposals"] for r in rows) > 0
