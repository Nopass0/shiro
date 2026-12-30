"""Exhaustive verification of the finite word program used by the client."""

from pathlib import Path
import hashlib
import json
import time
import numpy as np
from shira.phrasing import Writer, WEIGHTS, surface
from bench.phrase_pairs import frames, parallel, split


def audit(path):
    with np.load(path, allow_pickle=False) as z:
        w = Writer(z)
    assert w.shared
    plans = list(frames())
    held = split(plans)
    prefix = split(plans, True)
    exact = group = subset = disjoint = 0
    conf = []
    durations = []
    errors = []
    codes = set()
    rendered = set()
    for i, m in enumerate(plans):
        reference = parallel(m, True, True)
        expected = surface(m, reference)
        assert surface(m, parallel(m, False)) == expected
        codes.add(m.vector(True))
        rendered.add(expected)
        t = time.perf_counter_ns()
        result, score = w.decode(m)
        actual = surface(m, result)
        durations.append((time.perf_counter_ns() - t) / 1000)
        conf.append(score)
        ok = actual == expected and score >= 0.9 and result == reference
        exact += ok
        group += ok and int(held[i] == 2)
        subset += ok and int(prefix[i] == 2)
        disjoint += ok and int(held[i] == 2 and prefix[i] == 2)
        if not ok and len(errors) < 10:
            errors.append((m.codes(), expected, actual, score))
    assert not set(
        m.vector(True) for i, m in enumerate(plans) if prefix[i] == 0
    ).intersection(m.vector(True) for i, m in enumerate(plans) if prefix[i] == 2)
    return dict(
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        bytes=path.stat().st_size,
        distinct_input_vectors=len(codes),
        distinct_texts=len(rendered),
        n=len(plans),
        exact=exact,
        template_holdout=int(subset),
        legacy_group_including_train=int(group),
        intersection=[int(disjoint), int(((prefix == 2) & (held == 2)).sum())],
        errors=errors,
        p_min=round(min(conf), 7),
        latency_us_p50_p95_p99=np.percentile(durations, [50, 95, 99]).round(2).tolist(),
    )


if __name__ == "__main__":
    a = audit(Path("models") / WEIGHTS)
    print(a)
    Path("reports/phrase-audit.json").write_text(
        json.dumps(a, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
