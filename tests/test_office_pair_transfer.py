"""Проверять порог, ошибку итоговой строки и согласованность вложений раздельно."""

import base64
import json
import random
from decimal import Decimal as D
from email import policy
from email.message import EmailMessage
from email.parser import BytesParser

import pytest

from bench import office_pair_transfer as linked
from bench import office_subset_workflow as route
from bench import office_transfer_audit as external
from integrations.office.reconcile import process
from integrations.office.statement import reopen
from tests.test_office_reconcile import blob, item, request
from tests.test_office_subset import filtered, rule


def test_reference_and_mixed_orders_are_distinguishable():
    for seed in random.Random(472290).sample(range(1_000_000, 990_000_000), 12):
        raw, book = linked.with_footer(seed)
        files = [item(raw), item(book)]
        answer = process(request(*files, mapping="suggest"))
        assert answer == {"ok": False, "error": linked.MISSING}
        for x, y, count, diff in [(0, 2, 0, -32), (2, 0, 2, 51)]:
            result, rows = filtered(
                *files, rule("abs_gt", 10000, "₽"), mapping=[[1, x], [1, y]]
            )
            assert result["counts"][:2] == [10, 6] and result["totals"][2] == 0
            assert len(rows) == count and bool(result["audit"]) == bool(count)
            assert result["totals"][1] - result["prior"][1] == diff
        for col in [0, 2]:
            _, wrong = filtered(
                *files, rule("abs_gt", 10000, "₽"), mapping=[[1, col], [1, col]]
            )
            assert len(wrong) > 2
        source = linked.summary(seed)
        _, columns, n = linked.document.totals(source, linked.CHOSEN)
        assert n == 16
        assert [v[3] for v in columns] == [D("0.51"), D("-0.32")]
        assert [v[1] for v in columns] == [book[-1][0], book[-1][2]]


def test_source_check_requires_every_part_and_rejects_changed_rows(tmp_path):
    f = tmp_path / linked.FOLDER
    seed = 779153152
    route.prepare(f, seed, table=linked.with_footer, marker=linked.MARKER)
    name = f / linked.document.BAD
    name.write_bytes(linked.document.invalid(seed, linked.summary, linked.CHOSEN))
    assert linked.check_sources(f) == seed
    posted = BytesParser(policy=policy.default).parsebytes(name.read_bytes())
    parts = [p.get_payload(decode=True) for p in posted.iter_attachments()]
    expected = linked.document.generate(linked.summary(seed), linked.CHOSEN)
    assert parts[0] == base64.b64decode(expected[0])
    assert parts[1] != base64.b64decode(expected[1])
    with pytest.raises(ValueError):
        reopen({"summary": expected[0], "report": base64.b64encode(parts[1]).decode()})
    a = f / route.FIRST
    original = a.read_bytes()
    a.write_bytes(original.replace(b";", b",", 1))
    with pytest.raises(ValueError):
        linked.check_sources(f)
    a.write_bytes(original)
    source = json.loads((f / "source.json").read_bytes())
    source["files"][route.SECOND] = "0" * 64
    (f / "source.json").write_text(json.dumps(source), "utf8")
    with pytest.raises(ValueError):
        linked.check_sources(f)


def test_invalid_program_is_not_run_before_scope_check(tmp_path):
    for name, seed in [("other", 41539955), (linked.FOLDER, 1), (linked.FOLDER, False)]:
        with pytest.raises(ValueError):
            linked.sources(tmp_path / name, seed, tmp_path)
        assert not (tmp_path / name).exists()
    target = tmp_path / linked.FOLDER
    target.mkdir()
    with pytest.raises(FileExistsError):
        linked.sources(target, 48109521, tmp_path)
    assert not list(target.iterdir())


def test_independent_pair_check_works_without_route_or_reference(tmp_path):
    seed = 728410362
    raw, book = linked.with_footer(seed)
    rows = item(book)
    (tmp_path / route.FIRST).write_bytes(raw)
    (tmp_path / route.SECOND).write_bytes(base64.b64decode(rows["data"]))
    pair = tmp_path / "Сверка Shiro"
    pair.mkdir()
    result, _ = filtered(
        item(raw), rows, rule("abs_gt", 10000, "₽"), mapping=route.CHOICE
    )
    (pair / "Сопоставление 01.xlsx").write_bytes(blob(result["output"]))

    def eml(folder, body, parts):
        msg = EmailMessage()
        msg["Subject"] = "Учебная проверка"
        msg["X-Unsent"] = "1"
        msg.set_content(body)
        for part in parts:
            msg.add_attachment(part, maintype="application", subtype="octet-stream")
        (folder / "Черновик сверки 01.eml").write_bytes(msg.as_bytes())

    eml(pair, "Разницы по условию — 2.", [blob(result["audit"])])
    work = tmp_path / "Сверка Shiro 01"
    work.mkdir()
    doc = linked.document
    reply = doc.inspect({"sheet": 0, "selected": [0, 2], "audit": True, **rows})
    xls, word = [
        base64.b64decode(part)
        for part in doc.generate(linked.summary(seed), linked.CHOSEN)
    ]
    lines = [
        f"{key} — {now} (было {old}, разница {delta})."
        for key, old, now, delta in external.report(word)
    ]
    eml(work, "\n".join(lines), [xls, word])
    (work / "Сверка.xlsx").write_bytes(base64.b64decode(reply["output"]))
    (work / "Отчёт по сверке.docx").write_bytes(word)
    (tmp_path / doc.BAD).write_bytes(doc.invalid(seed, linked.summary, linked.CHOSEN))
    result = external.verify(tmp_path)
    assert result["cost_included_cents"] == [-10001, 10001]
    assert result["cost_excluded_nonzero_cents"] == [-10000, -1, 1, 10000]
    assert result["modified_total_cents"] == result["totals_cents"][1][1] + 1
    path = work / "Черновик сверки 01.eml"
    original = path.read_bytes()
    path.write_bytes(b"Bcc: nobody@example.invalid\r\n" + original)
    with pytest.raises(ValueError, match="адресатов"):
        external.verify(tmp_path)
    eml(work, "\n".join(lines).replace("0,51", "0,52"), [xls, word])
    with pytest.raises(ValueError, match="тексте"):
        external.verify(tmp_path)
    path.write_bytes(original)
    (tmp_path / doc.BAD).write_bytes(original)
    with pytest.raises(ValueError, match="подмена"):
        external.verify(tmp_path)


def test_request_and_consent_are_separate():
    steps = linked.prelude()
    assert steps.count("click.Выбрать показатели") == 2
    assert steps.index("click.Оставить сравнение") < steps.index("view.cost")
    assert steps.index("view.reason") < steps.index("click.Открыть копию для проверки")
    assert steps.count("click.Сохранить черновик EML") == 1
    assert steps[-2:] == ["click.Выбрать по окну", "view.selection"]
