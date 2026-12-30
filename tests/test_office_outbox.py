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


@pytest.mark.parametrize("seed", [4014860, 28819286, 73165833, 98412071])
def test_two_tab_external_workbook_does_not_put_decoy_into_summary(tmp_path, seed):
    from bench.office_outbox import BOOK_IN, branch_data, digest
    from bench.office_outbox_check import workload
    from integrations.office.totals import inspect

    pytest.importorskip("openpyxl")
    root = tmp_path / "new"
    prepare(root, seed, "xlsx")
    raw = (root / GROUP / BOOK_IN).read_bytes()
    assert digest(raw) == (root / "source.sha256").read_text()
    rows = branch_data(seed)
    assert workload(raw, rows) == rows
    with pytest.raises(ValueError, match="Данные листа"):
        workload(raw, branch_data(seed, 1))
    ids, expected, _ = totals(rows)
    data = base64.b64encode(raw).decode()
    request = {
        "kind": "xlsx",
        "sheet": 1,
        "encoding": "auto",
        "separator": "auto",
        "data": data,
        "selected": ids,
        "audit": True,
    }
    result = inspect(request)
    summary, report = generate(rows)
    assert result["audit"] == summary
    assert inspect({**request, "sheet": 0})["audit"] != summary
    assert [e[0] for e in expected] == [
        r[0] for r in reopen({"summary": summary, "report": report})["rows"]
    ]
    values = read_book(base64.b64decode(result["output"]))
    assert "В-921" not in repr(values) and "Ф-41" not in repr(values)
    assert list(values) == ["Данные", "Сверка"]
