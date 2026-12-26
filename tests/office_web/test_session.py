"""End-to-end checks on local files. The browser tests use a separate driver."""

from __future__ import annotations

import io
import tempfile
import unittest
from email import policy
from email.parser import BytesParser
from pathlib import Path
from zipfile import ZipFile

from bench.office_web.artifacts import aggregate, unpack
from bench.office_web.records import BOOK, DRAFT, MAIN, PATCH, REPORT, Invalid, payloads
from bench.office_web.session import Session
from bench.office_web.verify import LABELS, check, sheet_values, truth
from bench.office_web.views import page


class Flow:
    def __init__(self, parent, seed):
        self.session = Session(parent, seed)
        self.letter = self.session.case.last_approved()
        self.project = self.session.case.project

    def send(self, action, **fields):
        return self.session.apply(
            {"action": action, "version": str(self.session.version), **fields}
        )

    def download(self, **overrides):
        fields = {
            "letter": self.letter.key,
            "query": self.project,
            "order": "new",
            "attached": "on",
        }
        self.send("open", **(fields | overrides))
        self.send("save")
        self.send("inspect")

    def recover(self, copy=None):
        self.send("restore", copy=copy or self.letter.key)
        if self.session.retry:
            self.send("retry")
        self.send("inspect")

    def summarize(self, **overrides):
        options = {
            "mode": "latest",
            "scope": "Принято",
            "group": self.session.case.group,
            "order": "big",
        }
        self.send("preview", **(options | overrides))
        self.send("book")

    def report(self, **overrides):
        rows = self.session.saved_rows()
        values = {
            "heading": self.session.case.heading,
            "leader": rows[0][0],
            "amount": str(sum(r[-1] for r in rows)),
            "style": "title",
            "emphasis": "on",
        }
        self.send("report", **(values | overrides))

    def draft(self, **overrides):
        values = {
            "body": "Добрый день!\r\nПрикладываю сводную таблицу и отчёт.",
            "book": "on",
            "summary": "on",
        }
        self.send("draft", **(values | overrides))
        self.send("review")
        return self.session.verdict

    def complete(self):
        self.download()
        self.recover()
        self.summarize()
        self.report()
        return self.draft()


class OfficeCase(unittest.TestCase):
    def setUp(self):
        here = tempfile.TemporaryDirectory()
        self.addCleanup(here.cleanup)
        self.root = Path(here.name)

    def test_real_email_workbook_and_report(self):
        for seed in (0, 1, 2, 3):
            with self.subTest(seed=seed):
                flow = Flow(self.root, seed)
                s = flow.session
                self.assertFalse(check(s)["ok"])
                self.assertEqual(len(list(s.files.root.glob("Почта/*.eml"))), 68)
                self.assertEqual(s.assets(), {})
                self.assertTrue(flow.complete()["ok"])
                self.assertEqual(s.verdict["checks"], dict.fromkeys(LABELS, True))
                self.assertEqual(s.version, 11)
                self.assertEqual(len(s.events), s.version)
                self.assertEqual(s.events.count("inspect"), 2)
                self.assertIn("Сводка готова", page(s, "/review").decode())
                _, values = truth(s.case, s.files)
                self.assertEqual(len(s.raw()), 121)
                self.assertLess(values[-1][1], 84)
                self.assertEqual(sum(v[3] for v in values[1:-1]), values[-1][3])
                xlsx = s.files.read("out", BOOK)
                self.assertEqual(sheet_values(xlsx), values)
                with ZipFile(io.BytesIO(xlsx)) as workbook:
                    self.assertIsNone(workbook.testzip())
                    self.assertIn(
                        b"<autoFilter", workbook.read("xl/worksheets/sheet1.xml")
                    )
                name, draft = s.read_asset("draft")
                self.assertEqual(name, DRAFT)
                msg = BytesParser(policy=policy.default).parsebytes(draft)
                self.assertEqual(msg["To"], flow.letter.address)
                self.assertEqual(msg["In-Reply-To"], flow.letter.ref)
                self.assertIn(
                    "Добрый день!\r\nПрикладываю", msg.get_body().get_content()
                )
                parts = {
                    a.get_filename(): a.get_payload(decode=True)
                    for a in msg.iter_attachments()
                }
                self.assertEqual(
                    parts, {BOOK: xlsx, REPORT: s.files.read("out", REPORT)}
                )

    def test_filters_precede_extraction(self):
        f = Flow(self.root, 173)
        s = f.session
        candidates = [x for x in s.case.letters if x.project == s.case.project]
        self.assertTrue(any(not x.files for x in candidates))
        self.assertTrue(
            any(
                x.sender != s.case.sender
                and x.status == "Согласовано"
                and x.when > f.letter.when
                for x in candidates
            )
        )
        self.assertTrue(
            any(
                x.sender == s.case.sender
                and x.status != "Согласовано"
                and x.when > f.letter.when
                for x in candidates
            )
        )
        f.download(order="old", query="", attached="off")
        f.send("open", letter=f.letter.key, query=f.project, order="new", attached="on")
        verdict = check(s)["checks"]
        self.assertFalse(verdict["sort"])
        self.assertFalse(verdict["search"])
        self.assertTrue(verdict["edition"])
        before = s.version
        with self.assertRaises(Invalid):
            f.send("open", letter=f.letter.key, query="Чужой проект", order="new")
        with self.assertRaises(Invalid):
            f.send(
                "open",
                letter=next(x.key for x in candidates if not x.files),
                query="",
                attached="on",
                order="new",
            )
        self.assertEqual(s.version, before)

    def test_wrong_backup_can_be_corrected_without_restarting(self):
        f = Flow(self.root, 991)
        s = f.session
        f.download()
        main, patch = payloads(s.case.seed, f.letter.key)
        self.assertEqual(s.inspection, "damaged")
        self.assertEqual(s.files.read("work", MAIN), main)
        self.assertNotEqual(s.files.read("work", PATCH), patch)
        backup = next(
            x
            for x in s.case.letters
            if x.files and x.project == f.project and x.key != f.letter.key
        )
        f.send("restore", copy=backup.key)
        self.assertIn("Файл занят", s.latest)
        self.assertEqual(s.retry, backup.key)
        self.assertNotEqual(s.files.read("work", PATCH), patch)
        f.send("retry")
        self.assertFalse(s.verified)
        f.send("inspect")
        self.assertEqual(s.inspection, "damaged")
        with self.assertRaises(Invalid):
            f.summarize()
        with self.assertRaises(Invalid):
            f.send("retry")
        f.recover()
        self.assertTrue(s.verified)
        self.assertEqual(s.files.read("work", PATCH), patch)
        self.assertEqual(s.events.count("retry"), 1)
        f.summarize()
        f.report()
        self.assertTrue(f.draft()["ok"])

    def test_wrong_edition_and_right_sender(self):
        f = Flow(self.root, 173)
        s = f.session
        earlier = next(
            m
            for m in s.case.letters
            if m.files
            and m.sender == s.case.sender
            and m.project == f.project
            and m.status == "Согласовано"
            and m.when < f.letter.when
        )
        f.download(letter=earlier.key)
        f.recover(earlier.key)
        f.summarize()
        f.report()
        verdict = f.draft()["checks"]
        for key in ("edition", "sources", "book", "document", "reply"):
            self.assertFalse(verdict[key], key)
        self.assertIn("Что нужно исправить", page(s, "/review").decode())

    def test_latest_revision_wins_before_status_filter(self):
        f = Flow(self.root, 173)
        f.download()
        f.recover()
        s = f.session
        all_rows = s.raw()
        latest = {r[0]: r for r in sorted(all_rows, key=lambda row: row[1])}
        accepted = {k for k, r in latest.items() if r[4] == "Принято"}
        self.assertTrue(
            any(r[4] == "Принято" and r[0] not in accepted for r in all_rows)
        )
        rows, _ = aggregate(s.files, ("latest", "Принято", s.case.group, "big"))
        self.assertEqual(set(rows), {latest[k] for k in accepted})
        f.summarize(mode="all")
        f.report()
        results = f.draft()["checks"]
        self.assertFalse(results["criteria"])
        self.assertFalse(results["book"])
        f.summarize()
        self.assertNotIn("summary", s.assets())
        self.assertNotIn("draft", s.assets())
        with self.assertRaises(Invalid):
            f.draft()
        f.report()
        self.assertTrue(f.draft()["ok"])

    def test_form_and_attachment_errors_are_independent(self):
        f = Flow(self.root, 173)
        f.download()
        f.recover()
        f.summarize()
        with self.assertRaises(Invalid):
            f.report(amount="=1+1")
        for key, value in (
            ("style", "body"),
            ("emphasis", ""),
            ("leader", "Чужая строка"),
            ("heading", "<проба>"),
            ("amount", "7"),
        ):
            f.report(**{key: value})
            verdict = f.draft()["checks"]
            self.assertFalse(verdict["document"], key)
            self.assertTrue(verdict["book"])
            self.assertTrue(verdict["attachments"])
            if key == "heading":
                output = f.session.files.read("out", REPORT).decode()
                self.assertIn("&lt;проба&gt;", output)
                self.assertNotIn("<проба>", output)
        f.report()
        self.assertFalse(f.draft(body="Ок")["checks"]["reply"])
        self.assertFalse(f.draft(input="on")["checks"]["attachments"])
        self.assertFalse(f.draft(book="off")["checks"]["attachments"])
        self.assertTrue(f.draft()["ok"])

    def test_grade_reads_saved_bytes_again(self):
        f = Flow(self.root, 991)
        self.assertTrue(f.complete()["ok"])
        s = f.session
        for part, name, expected in (
            ("out", REPORT, "document"),
            ("out", BOOK, "book"),
            ("out", DRAFT, "reply"),
            ("work", PATCH, "sources"),
            ("mail", f.letter.mail, "sources"),
        ):
            original = s.files.read(part, name)
            s.files.write(part, name, b"damaged")
            status = check(s)
            self.assertFalse(status["ok"])
            self.assertFalse(status["checks"][expected])
            if part == "out":
                self.assertFalse(status["checks"]["attachments"])
            s.files.write(part, name, original)
            self.assertTrue(check(s)["ok"])

    def test_data_validation_and_root(self):
        with self.assertRaises(Invalid):
            Session(self.root, -1)
        with self.assertRaises(Invalid):
            Session(self.root, 8, theme="other")
        self.assertEqual(list(self.root.iterdir()), [])
        s = Session(self.root, 8)
        with self.assertRaises(Invalid):
            s.files.path("out", "../Сводка.html")
        with self.assertRaises(Invalid):
            s.read_asset("book")
        with self.assertRaises(Invalid):
            s.apply({"version": "0", "action": "unknown"})
        with self.assertRaises(Invalid):
            unpack(b"bad\n")
        self.assertEqual(s.version, 0)
