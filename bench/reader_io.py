"""Measure disk, token-cache and full-scan retrieval on the shipped Rust path."""

import argparse
import hashlib
import json
import math
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path("runs/reader")
OUT = Path("reports/reader_io.json")


def documents(folder, rows=256000):
    """A fictional, UTF-8 freight log with false friends and a no-answer control."""
    folder.mkdir(parents=True, exist_ok=True)
    txt, questions = folder / "dispatch.txt", folder / "tasks.tsv"
    targets = {
        17: "На платформе «Белый парус» погрузка завершена, акт принят.",
        rows
        // 13: "Забери конверт у Лидии у входа в северное депо. Пароль не спрашивай.",
        rows // 4: "Регистрация «Синий маяк» закончена. Документы у Юлии.",
        rows // 2
        + 7: "Запасной ключ передали Надежде. Мастерская переехала на Набережную.",
        rows * 3 // 4: "Проверка фонарей закончилась в 18:45, записал Виталий.",
        rows - 81: "Ящики с маркировкой «Жёлтый клён» перенеси на линию В.",
        rows
        - 3: "Проект «Тихий меридиан» завершён. Встречу перенесли с 09:45 на 11:20. Переговорная «Иней».",
        rows - 1: "Заказ 790421 задержан до среды. Накладная у Светланы.",
    }
    q = [
        "«белый парус»",
        "«входа в северное депо»",
        "«СИНИЙ МАЯК»",
        "«запасной ключ»",
        "«проверка фонарей»",
        "«желтый клен»",
        "«тихий меридиан»",
        "«заказ 790421»",
    ]
    with txt.open("wb") as f:
        for i in range(rows):
            if i in targets:
                line = targets[i]
            else:
                title = (
                    "Тихий меридианный",
                    "Тихий меридаан",
                    "Меридиан тихий",
                    "Жёлтый клин",
                    "Белый парусник",
                    "Синий маячок",
                    "Синее море",
                    "Зелёный клён",
                )[i % 8]
                state = (
                    "Принята заявка на повторный осмотр.",
                    "Данные проверены, пломба в порядке.",
                    "Требуется повторная сверка утром.",
                )[i % 3]
                line = f"Заказ {100000 + i} · Проект «{title}» · участок {1 + i % 51} · товарная линия {i % 67 + 1} · {state}"
            f.write((line + "\n").encode())
    cases = list(zip(targets, q, strict=True)) + [
        (-1, "«тихий меридиана»"),
        (-1, "«заказ 790420»"),
        (-1, "«жёлтый клёнок»"),
        (-1, "«северного депо»"),
    ]
    # The unique order is tested both as an exact phrase and an unquoted query.
    cases.extend(
        [
            (rows - 1, "Когда привезут заказ 790421?"),
            (rows - 3, "Во сколько встреча по проекту Тихий меридиан?"),
        ]
    )
    questions.write_text("".join(f"{i}\t{s}\n" for i, s in cases))
    return txt, questions


def run(binary, text, questions, out, mode="fast", limit=999999, core=None, spans=None):
    cmd = [str(binary), str(text), str(questions), str(limit), mode]
    if spans:
        cmd.append(str(spans))
    if core is not None:
        cmd = ["taskset", "-c", str(core), *cmd]
    with out.open("w") as f:
        subprocess.run(cmd, check=True, stdout=f)


def read(file):
    header, *rows = file.read_text().splitlines()
    meta = header.split("\t")
    assert meta[0] == "index"
    index = {
        "bytes": int(meta[1]),
        "lines": int(meta[2]),
        "pages": int(meta[3]),
        "retained_bytes": int(meta[4]),
        "build_ms": float(meta[5]),
        "cached": meta[6] == "true",
    }
    for i, row in enumerate(rows):
        j, expected, size, pages, count, ms, control, results = row.split("\t")
        assert int(j) == i
        rows[i] = {
            "target": int(expected),
            "bytes": int(size),
            "pages": int(pages),
            "matches": int(count),
            "ms": float(ms),
            "scan": float(control),
            "top": [int(n) for n in results.split(",") if n],
        }
    return index, rows


def stats(a):
    a = sorted(a)

    def p(q):
        x = q * (len(a) - 1)
        i, j = math.floor(x), math.ceil(x)
        return round(a[i] + (a[j] - a[i]) * (x - i), 5)

    return {"p50": p(0.5), "p95": p(0.95), "p99": p(0.99), "max": p(1.0)}


def tally(p):
    d, a = read(p)
    out = {
        "index": d,
        "queries": len(a),
        "ms": stats([r["ms"] for r in a]),
        "ge50": sum(r["ms"] >= 50 for r in a),
        "bytes_read": stats([r["bytes"] for r in a]),
    }
    if all(r["scan"] > 0 for r in a):
        out["verified_full_ms"] = stats([r["scan"] for r in a])
    out["target_in_first"] = sum(r["target"] in r["top"][:1] for r in a)
    out["target_in_first_five"] = sum(r["target"] in r["top"] for r in a)
    out["negative_cases"] = sum(r["target"] < 0 for r in a)
    out["correct_empty"] = sum(r["target"] < 0 and not r["top"] for r in a)
    return out


def spans_report(bench, path):
    from .reader import load

    held = load()[2]
    index, tasks = read(bench)
    assert len(held) == len(tasks)
    hits = [0 for _ in range(5)]
    proposals = 0
    strong_correct = 0
    for row in path.read_text().splitlines():
        n, j, start, pos, sent, strong, span = row.split("\t", 6)
        n, j = int(n), int(j)
        doc = int(start)
        assert doc == tasks[n]["top"][j] and 0 <= int(pos) < index["bytes"]
        expected = held[n]["answers"]["text"]
        ok = (
            doc == tasks[n]["target"]
            and sent == "true"
            and any(" ".join(t.split()) in span for t in expected if t)
        )
        hits[j] += int(ok)
        if j == 0 and sent == "true" and strong == "true":
            proposals += 1
            strong_correct += int(ok)
    return {
        "correct_line_and_exact_substring_by_rank": hits,
        "first": hits[0],
        "top_five": sum(hits),
        "high_softmax_first": proposals,
        "high_softmax_first_correct": strong_correct,
    }


def summary(root, core, dest):
    corpus = root / "k6/long"
    sample = root / "disk"
    note = {
        "platform": sys.platform,
        "processor": platform.machine(),
        "core": core,
        "claim": "File warm from generation. Includes Rust query, at most five reads for highlights in cache mode for unquoted queries. No GUI, ASR, voice, GGUF or true cold-SSD measurement. Logged retained bytes are index vector capacities, not process RSS.",
        "cpu": next(
            (
                s.split(":", 1)[1].strip()
                for s in Path("/proc/cpuinfo").read_text().splitlines()
                if s.startswith("model name")
            ),
            "",
        )
        if sys.platform == "linux"
        else "",
        "weights": {
            p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
            for p in (
                "models/reader.bin",
                "models/reader-focus.bin",
                "models/reader-roles.bin",
            )
        },
        "disk_sha256": hashlib.sha256(
            (sample / "dispatch.txt").read_bytes()
        ).hexdigest(),
        "tydiqa_sha256": hashlib.sha256(
            (corpus / "lines.txt").read_bytes()
        ).hexdigest(),
        "cache": tally(root / "cache.tsv"),
        "pages": tally(root / "pages.tsv"),
        "disk": tally(root / "dispatch.tsv"),
        "selected": spans_report(root / "cache.tsv", root / "spans.tsv"),
        "disk_per_question": read(root / "dispatch.tsv")[1],
    }
    assert (
        note["tydiqa_sha256"]
        == json.loads(Path("reports/reader.json").read_bytes())["long"]["lines_sha256"]
    )
    dest.write_text(json.dumps(note, indent=2) + "\n")
    for k in ["cache", "pages", "disk", "selected"]:
        print(k, note[k])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--core", type=int)
    p.add_argument("--base", type=Path, default=ROOT)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--report", action="store_true")
    p.add_argument("--write-demo", type=Path)
    p.add_argument("--verify", type=int, default=32)
    a = p.parse_args()
    root = a.base
    if a.write_demo:
        print(documents(a.write_demo))
        return
    binary = root / "io"
    text = root / "k6/long/lines.txt"
    qs = text.with_name("queries.tsv")
    if not a.report:
        subprocess.run(
            [
                "rustc",
                "-O",
                "--edition=2021",
                "-C",
                "target-cpu=x86-64",
                "bench/reader_io.rs",
                "-o",
                binary,
            ],
            check=True,
        )
        demo = documents(root / "disk")
        run(
            binary,
            text,
            qs,
            root / "cache.tsv",
            "verify" if a.verify == 812 else "fast",
            core=a.core,
            spans=root / "spans.tsv",
        )
        run(
            binary,
            text,
            qs,
            root / "pages.tsv",
            "verify-disk",
            limit=a.verify,
            core=a.core,
        )
        run(binary, *demo, root / "dispatch.tsv", "verify", core=a.core)
    summary(root, a.core, a.out)


if __name__ == "__main__":
    main()
