"""Письма генерируются в памяти. Проверяем отказ на неоднозначном содержимом."""

import base64
import hashlib
import io
import json
import subprocess
import sys
import zipfile
from email.message import EmailMessage
from email.policy import SMTP

import pytest

from integrations.office.envelope import UNSUPPORTED, XLSX, attachment
from integrations.office.totals import process
from shira.deskwork.office import read_book, workbook

CSV = "Район;Сумма;Заказы\nСевер;3,05;72\nЮг;5;40\nИтого;8;112\n"
PRIVATE = "sensitive-metadata"
BOOK = workbook({PRIVATE: [["Район", "Заказы"], ["Запад", 12], ["Восток", 7]]})


def email(blob, *, filename="Выгрузка.csv", media="text/csv", alt=False):
    letter = EmailMessage(policy=SMTP)
    letter["From"] = f"{PRIVATE}@example.invalid"
    letter["To"] = f"copies-{PRIVATE}@example.invalid"
    letter["Subject"] = f"Внутренняя переписка {PRIVATE}"
    letter.set_content(f"Совершенно секретно {PRIVATE}\nОтметь все столбцы.")
    if alt:
        letter.add_alternative(
            f"<script>throw new Error('{PRIVATE}')</script>", subtype="html"
        )
    main, sub = media.split("/")
    letter.add_attachment(blob, maintype=main, subtype=sub, filename=filename)
    letter.set_boundary("generated-boundary")
    return letter


def request(raw, columns=None, **kwargs):
    message = {
        "encoding": "auto",
        "data": base64.b64encode(raw).decode(),
        "sheet": 0,
        "selected": columns or [],
        "kind": "eml",
        "audit": True,
    }
    return json.dumps({**message, **kwargs}).encode("ascii")


def unpack(result):
    for item in ("output", "audit"):
        data = base64.b64decode(result[item], validate=True)
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            assert all(
                PRIVATE.encode() not in archive.read(p) for p in archive.namelist()
            )
        yield read_book(data)


@pytest.mark.parametrize("alt", (False, True))
@pytest.mark.parametrize("lf", (False, True))
def test_email_uses_only_table_and_binds_outer_message(alt, lf):
    letter = email(CSV.encode(), alt=alt)
    letter.add_attachment(
        b"<a href='https://example.invalid/private'>test</a>",
        maintype="text",
        subtype="html",
        filename="Проект.html",
    )
    raw = letter.as_bytes()
    if lf:
        raw = raw.replace(b"\r\n", b"\n")
    assert attachment(raw) == ("csv", CSV.encode())
    reply = process(request(raw, [1, 2], differences=True))
    assert reply["ok"] and reply["codec"] == "EML · CSV · UTF-8 · точка с запятой"
    assert reply["sha256"] == hashlib.sha256(raw).hexdigest()
    assert reply["audit_columns"] == [1]
    assert reply["columns"][0]["delta"] == "0,05"
    assert PRIVATE not in json.dumps(reply)
    output, audit = unpack(reply)
    assert list(output) == ["Данные", "Сверка"]
    assert list(audit) == ["Сверка"]
    assert len(audit["Сверка"]) == 2 and audit["Сверка"][1][0] == "Сумма"
    variant = raw.replace(b"copies-", b"second-")
    second = process(request(variant, [1, 2], differences=True))
    assert reply["sha256"] != second["sha256"]
    assert list(unpack(second)) == [output, audit]


def test_spreadsheet_has_neither_sheet_names_nor_mail_fields_in_products():
    raw = email(
        BOOK,
        filename=f"{PRIVATE}.xlsx",
        media=XLSX.decode(),
    ).as_bytes()
    reply = process(request(raw, [1]))
    assert reply["ok"] and reply["codec"] == "EML · XLSX · значения ячеек"
    assert reply["columns"][0]["total"] == "19,00"
    output, audit = unpack(reply)
    assert output["Данные"][-1][-1] == 19 and audit["Сверка"][1][3] == 19
    assert reply["sheets"] == [PRIVATE]  # только для управления выбором листа


def test_isolated_python_selects_csv_encoding_on_second_attempt():
    raw = email(
        CSV.encode("cp1251"),
        filename="Документ.csv",
        media="application/octet-stream",
    ).as_bytes()
    first = process(request(raw))
    assert not first["ok"] and first["retry_csv"] and "Windows-1251" in first["error"]
    proc = subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            "-X",
            "utf8",
            "-B",
            "-u",
            "-c",
            "import sys,runpy;sys.path.insert(0,'.');runpy.run_module('integrations.office.totals',run_name='__main__')",
        ],
        check=True,
        capture_output=True,
        input=request(raw, encoding="cp1251") + b"\n",
        timeout=10,
    )
    assert not proc.stderr
    reply = json.loads(proc.stdout)
    assert reply["codec"] == "EML · CSV · Windows-1251 · точка с запятой"
    assert reply["ok"] and reply["sample"][0][0] == "Север"


def test_sheet_selection_keeps_full_message_identity():
    pair = workbook(
        {"Обложка": [["Название"]], "Таблица": [["Отдел", "Сумма"], ["Запад", 7]]}
    )
    raw = email(pair, filename="Отчёт.xlsx", media=XLSX.decode()).as_bytes()
    err = process(request(raw))
    assert not err["ok"] and err["sheets"] == ["Обложка", "Таблица"]
    assert "retry_csv" not in err
    two = process(request(raw, sheet=1))
    assert two["ok"] and two["sheet"] == 1
    assert two["sha256"] == hashlib.sha256(raw).hexdigest()


def test_refuse_multiple_or_unsupported_attachments_and_empty_table():
    for kind, extension in [
        ("text/csv", "csv"),
        ("text/plain", "txt"),
        (XLSX.decode(), "xlsx"),
    ]:
        letter = email(CSV.encode())
        main, sub = kind.split("/")
        letter.add_attachment(
            CSV.encode(), maintype=main, subtype=sub, filename=f"other.{extension}"
        )
        assert process(request(letter.as_bytes())) == {
            "ok": False,
            "error": UNSUPPORTED,
        }
    rejected = [
        email(BOOK),
        email(CSV.encode(), filename="test.xlsx", media=XLSX.decode()),
        email(CSV.encode(), filename="test.xlsx"),
        email(CSV.encode(), media=XLSX.decode()),
        email(b""),
    ]
    for bad in rejected:
        assert process(request(bad.as_bytes())) == {"ok": False, "error": UNSUPPORTED}


@pytest.mark.parametrize(
    "label",
    [
        ".csv",
        ".XLSX",
        "../report.csv",
        "C:\\report.csv",
        "a.csv.exe",
        "bad.xlsm",
        "file.txt.csv",
        "file\u202e.csv",
        ".bad.csv",
        "test.csv:photo",
        "test\u200b.csv",
        "test .csv;filename=hidden",
        "limit" * 35 + ".csv",
    ],
)
def test_do_not_infer_an_extension_from_ambiguous_names(label):
    assert process(request(email(CSV.encode(), filename=label).as_bytes())) == {
        "ok": False,
        "error": UNSUPPORTED,
    }


@pytest.mark.parametrize(
    "before,after",
    [
        (b"MIME-Version: 1.0", b"MIME-Version: 2.0"),
        (
            b'boundary="generated-boundary"',
            b'boundary="x";boundary="generated-boundary"',
        ),
        (b"--generated-boundary--", b"--generated-boundary"),
        (b"--generated-boundary--", b"--generated-boundary--\r\nhidden data"),
        (
            b"Content-Type: text/csv",
            b"Content-Type: text/csv\r\nContent-Type: text/csv",
        ),
        (b"Content-Type: text/csv", b'Content-Type: text/csv; name="other.csv"'),
        (b"Content-Disposition: attachment", b"Content-Disposition: inline"),
        (
            b"Content-Disposition: attachment",
            b'Content-Disposition: attachment; filename="second.csv"',
        ),
        (b'filename="book.csv"', b"filename*=utf-8''%XX.csv"),
        (b'filename="book.csv"', b"filename*=utf-8''%2f.csv"),
        (b"Content-Transfer-Encoding: base64", b"Content-Transfer-Encoding: binary"),
        (
            b"Content-Transfer-Encoding: base64",
            b"Content-Transfer-Encoding: base64\r\nContent-Transfer-Encoding: 7bit",
        ),
        (b"\r\nMIME-Version:", b"\nMIME-Version:"),
        (b"Content-Type: multipart/mixed", b"Content-Type: multipart/alternative"),
        (b"Content-Type: multipart/mixed", b"Content-Type: message/rfc822"),
        (b"From:", b"From:\0"),
        (b"From:", b"From:" + b"x" * 1024),
    ],
)
def test_reject_corrupt_headers_and_boundaries(before, after):
    raw = email(CSV.encode(), filename="book.csv").as_bytes()
    assert before in raw
    assert process(request(raw.replace(before, after))) == {
        "ok": False,
        "error": UNSUPPORTED,
    }


@pytest.mark.parametrize("invalid", [b"YQ====", b"YQ", b"YR==", b"YQ$=", b"YQ==Yg=="])
def test_ambiguous_base64_rejected(invalid):
    raw = email(b"a").as_bytes()
    assert raw.count(b"YQ==") == 1
    assert process(request(raw.replace(b"YQ==", invalid))) == {
        "ok": False,
        "error": UNSUPPORTED,
    }


def test_excessive_compression_and_external_links_rejected_after_extraction():
    for key in ("xl/externalLinks/link.xml", "xl/worksheets/sheet1.xml"):
        handle = io.BytesIO()
        with zipfile.ZipFile(handle, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr(key, b" " * (8 * 1024 * 1024 + 1 if "sheet1" in key else 11))
        raw = email(
            handle.getvalue(), filename="book.xlsx", media=XLSX.decode()
        ).as_bytes()
        reply = process(request(raw))
        assert not reply["ok"] and "retry_csv" not in reply


def training_mail(rows, names, totals, *, damage=False, project="Клевер", group="team"):
    from bench.office_web.artifacts import document

    data = [
        ["Бригада" if group == "team" else "Район", "Заказов", "Объём", "Сумма, ₽"],
        *rows,
        ["Итого", *totals],
    ]
    mail = email(
        workbook({"Сводка": data}), filename="Таблица.xlsx", media=XLSX.decode()
    )
    assert names
    html = document(
        group, rows, (f"Сводка по проекту «{project}»", names[0], totals[2], True, True)
    )
    if damage:
        html += b"<a href='https://example.invalid/skip'>test</a>"
    mail.add_attachment(html, maintype="text", subtype="html", filename="Сводка.html")
    return mail


@pytest.mark.parametrize(
    "group,names", [("team", ["Вектор", "Дозор"]), ("zone", ["Северный", "Лесной"])]
)
def test_document_only_in_checked_training_together_with_book(group, names):
    rows = [[names[0], 8, 61, 50000], [names[1], 5, 52, 23500]]
    msg = training_mail(rows, names, [13, 113, 73500], group=group)
    raw = msg.as_bytes()
    assert "document" not in process(request(raw))
    for selected in [[], [1, 3]]:
        answer = process(request(raw, selected, training_document=True))
        assert answer["ok"] and answer["sha256"] == hashlib.sha256(raw).hexdigest()
        report = answer["document"]
        assert report["title"] == "Сводка по проекту «Клевер»"
        assert report["total"] == 73500
        assert report["rows"] == [[str(v) for v in row] for row in rows]
        assert report["leader"] == names[0]
        assert PRIVATE not in json.dumps(answer)
        assert (
            report["sha256"]
            == hashlib.sha256(
                list(msg.iter_attachments())[1].get_payload(decode=True)
            ).hexdigest()
        )
        if selected:
            for book in unpack(answer):
                assert "Клевер" not in str(book)


@pytest.mark.parametrize(
    "case",
    [
        "total",
        "leader",
        "html",
        "names",
        "duplicate_name",
        "out-of-order",
        "wrong-project",
        "extra",
        "csv",
        "mode",
    ],
)
def test_untrusted_or_changed_document_cannot_be_shown(case):
    names = ["Вектор", "Дозор"]
    if case == "names":
        names = ["Личный", "Вложение"]
    if case == "duplicate_name":
        names = ["Вектор", "Вектор"]
    rows = [[names[0], 8, 61, 50000], [names[1], 5, 52, 23500]]
    if case == "out-of-order":
        rows.reverse()
    msg = training_mail(
        rows,
        names[::-1] if case == "leader" else names,
        [13, 113, 73501 if case == "total" else 73500],
        damage=case == "html",
        project=PRIVATE if case == "wrong-project" else "Клевер",
    )
    if case == "extra":
        msg.add_attachment(
            b"<html></html>", maintype="text", subtype="html", filename="Сводка.html"
        )
    if case == "csv":
        msg = email(CSV.encode())
    result = process(
        request(msg.as_bytes(), training_document="1" if case == "mode" else True)
    )
    assert not result["ok"] and not {"output", "document", "columns"}.intersection(
        result
    )
    assert PRIVATE not in str(result)
    normal = process(request(msg.as_bytes()))
    assert normal["ok"] and "document" not in normal


def image_mail(png, *, name="Скидка.png", kind="png"):
    mail = email(CSV.encode(), alt=True)
    mail.add_attachment(png, maintype="image", subtype=kind, filename=name)
    return mail


def example_png():
    from PIL import Image

    data = io.BytesIO()
    Image.new("RGB", (420, 220), "white").save(data, "PNG")
    return data.getvalue()


def test_png_requires_a_separate_request_and_does_not_enter_the_book():
    from integrations.office.envelope import Unsupported, picture

    valid = example_png()
    raw = image_mail(valid, name=PRIVATE + ".png").as_bytes()
    with pytest.raises(Unsupported):
        attachment(raw)
    checked = process(request(raw, [1, 2]))
    assert checked["png_attachment"] is True and checked["ok"]
    assert PRIVATE not in json.dumps(checked)
    assert list(unpack(checked)) == list(
        unpack(process(request(email(CSV.encode()).as_bytes(), [1, 2])))
    )
    assert not process(request(raw, training_document=True))["ok"]
    assert picture(raw) == valid
    args = [
        sys.executable,
        "-I",
        "-S",
        "-B",
        "-c",
        "import sys,runpy;sys.path.insert(0,'.');runpy.run_module('integrations.office.envelope',run_name='__main__')",
    ]
    p = subprocess.run(args, capture_output=True, input=raw + b"\n", check=True)
    assert p.stdout == valid and p.stderr == b""
    for invalid in (
        b"not a png",
        valid[:-4],
        valid + b"other",
        valid[:30] + b"q" + valid[31:],
    ):
        sample = image_mail(invalid).as_bytes()
        # Некачественное вложение не мешает отдельно пересчитать таблицу.
        assert process(request(sample))["png_attachment"]
        with pytest.raises(Unsupported):
            picture(sample)
        rejected = subprocess.run(
            args, check=False, capture_output=True, input=sample + b"\n"
        )
        assert rejected.returncode != 0 and rejected.stdout == rejected.stderr == b""


def test_multiple_pictures_wrong_mime_and_external_name_are_rejected():
    from integrations.office.envelope import Unsupported, picture

    p = example_png()
    repeated = image_mail(p)
    repeated.add_attachment(p, maintype="image", subtype="png", filename="Ещё.png")
    for mail in (
        repeated,
        image_mail(p, kind="jpeg"),
        image_mail(p, name="..png"),
        image_mail(p, name="файл.csv"),
        image_mail(p, name="wrong/1.png"),
    ):
        raw = mail.as_bytes()
        assert process(request(raw)) == {"ok": False, "error": UNSUPPORTED}
        with pytest.raises(Unsupported):
            picture(raw)
    with pytest.raises(Unsupported):
        picture(email(CSV.encode()).as_bytes())


@pytest.mark.parametrize(
    "event",
    [
        "socket.connect",
        "socket.sendto",
        "socket.getaddrinfo",
        "socket.__new__",
        "subprocess.Popen",
        "http.client.send",
        "smtplib.send",
        "os.system",
        "os.startfile",
        "os.rename",
        "os.mkdir",
        "os.remove",
    ],
)
def test_local_invoice_process_does_not_open_connections_or_apps(event):
    from integrations.office.envelope import local_only

    with pytest.raises(PermissionError):
        local_only(event, ())


def test_stdin_guard_blocks_even_an_unconnected_socket_and_scratch_output(tmp_path):
    # Без сетевых запросов, внешних процессов и данных вне фикстуры.
    stream = """
import sys,socket
from integrations.office.envelope import local_only
sys.addaudithook(local_only)
for fn in (socket.socket,lambda:open(sys.argv[1],'wb')):
    try:
        fn()
    except PermissionError:
        continue
    raise AssertionError
"""
    dest = tmp_path / "temp"
    result = subprocess.run(
        [sys.executable, "-B", "-c", stream, str(dest)],
        capture_output=True,
        timeout=20,
        check=True,
    )
    assert result.stdout == result.stderr == b"" and not dest.exists()
