"""Явный список файлов автономной тренировки. Запускается из сборщика."""

from pathlib import Path

REQUIRED = (
    "shira/deskwork/office.py",
    "shira/shift.py",
    "shira/sight.py",
    "shira/dots.py",
    "shira/office_recovery.py",
    "shira/office_focus.py",
    "shira/office_scan.py",
    "data/sight_route.json",
    "models/brief.npz",
    "models/dots.npz",
    "models/sight.npz",
    "models/office_focus.npz",
    "models/glyph_check.onnx",
    "models/display.onnx",
)

RUNTIME = (
    "integrations/office/__init__.py",
    "integrations/office/__main__.py",
    "integrations/office/browser.py",
    "integrations/office/desktop.py",
    "integrations/office/totals.py",
    "integrations/office/envelope.py",
    "integrations/office/choices.py",
    "integrations/office/amounts.py",
    "integrations/office/counts.py",
    "integrations/office/digits.py",
    "integrations/office/initial.py",
    "integrations/office/review.py",
    "integrations/office/scope.py",
    "models/office_choice.npz",
    "models/office_initial.npz",
    "models/office_digits.npz",
    "integrations/office/pipe.py",
    "integrations/office/pixels.py",
    "integrations/office/README.md",
    "bench/__init__.py",
    "bench/office_web/artifacts.py",
    "bench/office_web/isolated.py",
    "bench/office_web/loop.py",
    "bench/office_web/records.py",
    "bench/office_web/server.py",
    "bench/office_web/session.py",
    "bench/office_web/ui.css",
    "bench/office_web/ui.js",
    "bench/office_web/verify.py",
    "bench/office_web/views.py",
)


def pack(pkg):
    """Вызвать после modules и optional_files в каталоге репозитория."""
    missing = [name for name in REQUIRED if name.casefold() not in pkg.paths]
    if missing:
        raise ValueError("Не хватает компонентов учебной смены — " + ", ".join(missing))
    pkg.source(Path("integrations/office/package.py"))
    for name in RUNTIME:
        pkg.copy(Path(name))
    # Исходный __init__ импортирует генератор экспертной разметки.
    # В учебной сборке положим пустой пакет без учителя.
    pkg.write("bench/office_web/__init__.py", b"")
    launcher = Path("integrations/office/RunOffice.cmd")
    pkg.source(launcher)
    pkg.write(
        "RunOffice.cmd",
        launcher.read_text("ascii").replace("\n", "\r\n").encode("ascii"),
    )
