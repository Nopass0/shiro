"""Проверка компонентов Office из распакованного Win64 без запуска браузера.

Запускать из корня распакованного приложения со встроенным runtime/python.exe.
Входы — только учебные записи с журналом, снимками и черновиком.
"""

import argparse
import base64
import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path


def require(ok, error):
    if not ok:
        raise ValueError(error)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def raw(path, limit=1024 * 1024):
    require(
        path.is_file() and not path.is_symlink() and 0 < path.stat().st_size <= limit,
        "Файл отсутствует или вне лимита",
    )
    return path.read_bytes()


def replay(folder):
    from tempfile import TemporaryDirectory

    from bench.office_web.loop import FINISH
    from bench.office_web.session import Session
    from integrations.office.__main__ import prepare

    original = json.loads(raw(folder / "Проверка.json"))
    require(
        original["ok"] and original["download_verified"], "Нужен подтверждённый прогон"
    )
    with TemporaryDirectory(prefix="shiro-check-") as private:
        task = (
            Session(Path(private), original["seed"], defer_review=True).case.brief
            + FINISH
        )
    actions = raw(folder / "Кадры" / "actions.jsonl").splitlines()
    require(
        len(actions) == original["frames_saved"] <= 101
        and not original["trace_truncated"],
        "Нет полной записи",
    )
    actor = prepare()
    counts = Counter()
    for i, step in enumerate(actions, 1):
        expected = json.loads(step)
        filename = f"{i:04}.png"
        require(expected.pop("image") == filename, "Неверное имя кадра")
        image = raw(folder / "Кадры" / filename, 4 << 20)
        got = actor(image, task if i == 1 else None)
        require(got == expected, f"Несовпадение решения на шаге {i}")
        counts[got["action"]] += 1
    require(
        counts.pop("stop", 0) == 1 and counts == original["actions"],
        "Неверное завершение",
    )
    return {"seed": original["seed"], "actions": counts, "frames": len(actions)}


def command(module, isolated):
    args = [sys.executable, "-I", "-X", "utf8", "-B", "-u"]
    if isolated:
        args.append("-S")
    args.extend(
        [
            "-c",
            "import sys,runpy; sys.path.insert(0,'.'); runpy.run_module(sys.argv.pop(1),run_name='__main__')",
            "integrations.office." + module,
        ]
    )
    return args


def launch(module, data, isolated):
    args = command(module, isolated)
    text = json.dumps(data, ensure_ascii=True).encode() + b"\n"
    got = subprocess.run(args, input=text, capture_output=True, check=True, timeout=60)
    return json.loads(got.stdout)


def spreadsheet(folder):
    from shira.deskwork.office import read_book

    raw_mail = raw(folder / "Загруженный черновик.eml")
    source = read_book(raw(folder / "Таблица.xlsx"))["Сводка"]
    request = {
        "kind": "eml",
        "encoding": "auto",
        "sheet": 0,
        "selected": [1, 3],
        "audit": True,
        "data": base64.b64encode(raw_mail).decode("ascii"),
    }
    reply = launch("totals", request, True)
    require(
        reply["ok"] and reply["sha256"] == digest(raw_mail),
        "Идентичность входного письма",
    )
    created = base64.b64decode(reply["output"], validate=True)
    audit = base64.b64decode(reply["audit"], validate=True)
    require(read_book(created)["Данные"] == source, "Строки входной таблицы")
    summary = read_book(audit)["Сверка"]
    require(
        len(summary) == 3
        and [s[3] for s in summary[1:]] == [source[-1][1], source[-1][3]],
        "Состав сводки",
    )
    return {
        "source_sha256": digest(raw_mail),
        "data_rows": len(source) - 2,
        "summary_rows": len(summary) - 1,
    }


def visual(folder, numbers):
    import cv2
    import numpy as np

    packets, outputs = [], []

    def choose(image, box, phrase):
        # В тестах зависимости используем уже обрезанное поле виджета.
        # Осуществимость самого выбора измеряется полным опытом клиента.
        f = cv2.imdecode(np.frombuffer(raw(image, 4 << 20), np.uint8), cv2.IMREAD_COLOR)
        require(f.shape == (870, 1120, 3), "Ожидалось окно учебного стенда")
        x, y, r, b = box
        ok, png = cv2.imencode(".png", f[y:b, x:r])
        require(ok, "Не удалось прочитать снимок")
        data = {"png": base64.b64encode(png).decode("ascii"), "query": phrase}
        result = launch("choices", data, False)
        packets.append(json.dumps(data, ensure_ascii=False).encode("utf8"))
        outputs.append(result)
        return result

    transfer = choose(
        folder / "08-scan.png", (230, 330, 362, 488), "Сверь заказы и сумму без объёма"
    )
    require(
        transfer["reason"] == "ok"
        and [q["label"] for q in transfer["hits"]] == ["заказов", "сумма, ₽"],
        "Проверка OCR подписей",
    )
    tests = [
        ("кадр-0.png", "Итоги ₽ ровно -9", [-900, -900]),
        ("шт-кадр-0.png", "Итоги шт наименьшие 2", [-888800, -842800]),
    ]
    for file, query, wanted in tests:
        report = choose(numbers / file, (230, 312, 560, 571), query)
        require(
            report["reason"] == "amount_ok" and len(report["hits"]) == 5,
            "Проверка OCR итогов",
        )
        require(
            [q["value"] for q in report["hits"] if q["selected"]] == wanted,
            "Выбор итогов",
        )
    batch = subprocess.run(
        [*command("choices", False), "--session"],
        input=b"\n".join(packets) + b"\n",
        capture_output=True,
        timeout=60,
        check=True,
    ).stdout
    require(
        batch.endswith(b"\n") and b"\r" not in batch,
        "Двоичный канал распознавания",
    )
    for request, row, expected in zip(
        packets, batch[:-1].split(b"\n"), outputs, strict=True
    ):
        key, _, value = row.partition(b" ")
        require(
            key == digest(request).encode("ascii") and json.loads(value) == expected,
            "Ответ OCR не совпал с однократным запуском",
        )
    return {
        "labels": len(transfer["hits"]),
        "currency_rows": 5,
        "count_rows": 5,
        "session_equivalent": len(packets),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--edge", type=Path, required=True)
    cli.add_argument("--envelope", type=Path, required=True)
    cli.add_argument("--numbers", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    here = Path.cwd().resolve()
    require(
        Path(sys.executable).resolve() == here / "runtime" / "python.exe",
        "Нужен встроенный Python",
    )
    import io

    import cv2
    import numpy
    import onnxruntime

    from integrations.office.choices import Choice
    from integrations.office.desktop import Gate
    from integrations.office.digits import Digits
    from integrations.office.pipe import Closed, installed

    shiro = Choice()
    require(
        shiro.address and shiro.initial and Digits().w.size, "Не все модели доступны"
    )
    Gate(io.BytesIO(), io.BytesIO())
    try:
        present = installed("edge").is_file()
    except Closed:
        present = False
    result = {
        "python": sys.version.split()[0],
        "cv2": cv2.__version__,
        "numpy": numpy.__version__,
        "onnxruntime": onnxruntime.__version__,
        "edge_installed": present,
        "browser_replay": replay(args.edge),
        "sheet": spreadsheet(args.envelope),
        "recognition": visual(args.envelope, args.numbers),
    }
    for key, module in list(sys.modules.items()):
        if key.split(".")[0] in (
            "shira",
            "bench",
            "integrations",
            "onnxruntime",
            "numpy",
            "cv2",
        ):
            location = getattr(module, "__file__", None)
            if location:
                require(
                    Path(location).resolve().is_relative_to(here),
                    f"Внешний модуль {key}",
                )
    with args.out.open("x", encoding="utf8") as out:
        json.dump(result, out, indent=2, ensure_ascii=False)
        out.write("\n")


if __name__ == "__main__":
    main()
