"""Воспроизведение незнакомых сумм и подмены без доступа к рабочему столу."""

import base64
import json
from email import policy
from email.parser import BytesParser

import pytest

from bench.office_outbox import (
    BAD,
    DOCX,
    FILE,
    GROUP,
    XLSX,
    data,
    generate,
    invalid,
    prepare,
    totals,
)
from integrations.office.statement import process, reopen
from shira.deskwork.office import read_book, read_document


@pytest.mark.parametrize("seed", [62854012, 72196304, 6539714, 3413425, 16524843])
def test_new_values_agree_without_unselected_rows(seed):
    raw = data(seed)
    ids, expected, n = totals(raw)
    assert len(ids) == 2 and 9 <= n <= 18
    x, w = generate(raw)
    overview = reopen({"summary": x, "report": w})
    assert overview["count"] == n and not overview["different"]
    j = read_book(base64.b64decode(x))
    doc = read_document(base64.b64decode(w))
    assert list(j) == ["Сверка"] and len(j["Сверка"]) == 3
    for k, (title, before, total, delta) in enumerate(expected, 1):
        assert [title, "Расхождение", before, total, delta, n] == j["Сверка"][k]
    assert doc[1][0][1:] == overview["rows"]


def test_correct_mime_with_unrelated_docx_is_refused(tmp_path):
    root = tmp_path / "probe"
    seed = 7473242
    prepare(root, seed)
    assert (root / GROUP / FILE).read_bytes() == data(seed)
    msg = BytesParser(policy=policy.default).parsebytes((root / BAD).read_bytes())
    assert msg["X-Unsent"] == "1" and "To" not in msg
    a, b = msg.iter_attachments()
    assert a.get_content_type() == XLSX and b.get_content_type() == DOCX
    assert not any(part.defects for part in msg.walk())
    x = base64.b64encode(a.get_payload(decode=True)).decode()
    w = base64.b64encode(b.get_payload(decode=True)).decode()
    assert x == generate(data(seed))[0] and w == generate(data(seed, 1))[1]
    assert process(json.dumps({"summary": x, "report": w}).encode()) == {"ok": False}
    assert invalid(seed) == (root / BAD).read_bytes()
    with pytest.raises(FileExistsError):
        prepare(root, seed + 1)
