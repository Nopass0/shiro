"""Обе разновидности дистрибутива с реальными модулями офисного профиля.

Интерпретатор, исполняемый файл и не относящиеся к OCR веса взяты из
минимальной сборочной фикстуры. Этот тест не запускает EXE.
"""

import json
import shutil
from pathlib import Path

import pytest

from integrations.office.package import REQUIRED, RUNTIME
from scripts import package_windows as pack
from tests.test_package_windows import project  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("lite", [True, False])
def test_both_profiles_include_invoice_ocr(project, lite):  # noqa: F811
    # Оставляем нефункциональные бинарники из фикстуры, используем живой
    # обход импортов и тот же список весов, что и в поставке Windows.
    for f in sorted((ROOT / "shira").rglob("*.py")):
        rel = f.relative_to(ROOT)
        if "tests" not in rel.parts and not f.is_symlink():
            rel.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(f, rel)
    for s in (
        *RUNTIME,
        *REQUIRED,
        "integrations/office/package.py",
        "integrations/office/RunOffice.cmd",
        "bench/office_start.py",
        "bench/fixtures/office/statement.png",
    ):
        rel = Path(s)
        rel.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(ROOT / rel, rel)
    out = Path("office")
    manifest_sha = pack.build(out, office=True, lite=lite, **project)
    assert pack.verify(out, manifest_sha) == manifest_sha
    manifest = json.loads((out / pack.INPUTS).read_text())
    assert manifest["office"] is True
    assert (out / "gguf" / pack.GGUF).exists() is (not lite)
    for s in (
        "models/receipt_invoice.onnx",
        "integrations/office/receipt_invoice.py",
        "models/office_pair_digits.npz",
        "models/office_pair_fonts.npz",
        "integrations/office/pair_win.py",
        "integrations/office/pair_pixels.py",
        "integrations/office/pair_check.py",
        "integrations/office/subset.py",
        "integrations/office/reconcile.py",
    ):
        assert pack.digest(out / s) == pack.digest(ROOT / s)
    assert not (out / "bench/office_receipt/train_invoice.py").exists()
    assert not (out / "bench/office_native_client.py").exists()
    assert not (out / "bench/train_office_pair_pixels.py").exists()
    assert not (out / "bench/train_office_pair_fonts.py").exists()
    assert not (out / "bench/office_subset_workflow.py").exists()
