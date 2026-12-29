"""Парные испытания офисной смены с разными последствиями одних и тех же действий."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from collections import Counter
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter, thread_time_ns

from bench.office_agent import digest, fresh, stats
from bench.office_web.isolated import isolated
from bench.office_web.loop import FINISH, AgentWorker, Trace, interact, valid_downloads
from bench.office_web.records import PATCH, payloads
from bench.office_web.session import Session
from bench.office_web.verify import check
from shira.office_recovery import AdaptiveShift
from shira.shift import Shift


@dataclass(frozen=True)
class Case:
    clean: bool = False
    busy: int | None = 1  # None означает блокировку до конца смены
    drop_click: bool = False
    drop_text: bool = False
    typo: bool = False


CASES = {
    "control": Case(),
    "clean": Case(clean=True),
    "instant": Case(busy=0),
    "twice": Case(busy=2),
    "missing_click": Case(drop_click=True),
    "missing_text": Case(drop_text=True),
    "typo": Case(typo=True),
    "combined": Case(busy=2, drop_click=True, drop_text=True, typo=True),
    "blocked": Case(busy=None),
}
POLICIES = {"original": Shift, "adaptive": AdaptiveShift}
SERIES = {"pilot": 81239, "paired": 594718}


class VariantSession(Session):
    """Меняется только поведение локального хранилища.

    Исходный класс, HTML и независимая проверка остаются неизменными.
    """

    def __init__(self, root, scene, variant):
        super().__init__(
            root, scene.seed, theme=scene.theme, layout=scene.layout, defer_review=True
        )
        self.variant = variant
        self.busy_count = 0

    def _save(self, form):
        path = super()._save(form)
        if self.variant.clean:
            self.files.write("work", PATCH, payloads(self.case.seed, self.packed)[1])
        return path

    def _restore(self, form):
        path = super()._restore(form)
        if self.retry:
            if self.variant.busy == 0:
                return super()._retry(form)
            self.busy_count += 1
        return path

    def _retry(self, form):
        if self.retry and (
            self.variant.busy is None or self.busy_count < self.variant.busy
        ):
            self.busy_count += 1
            self.note("Файл всё ещё занят. Повтори восстановление позже.", True)
            return "/files"
        return super()._retry(form)


class Delivery:
    """Помеха между уже записанной командой и виртуальным устройством.

    При необходимости теряем третий щелчок или первый ввод. При опечатке
    меняем последнюю цифру в первом числе. Содержимое страницы не читаем.
    """

    def __init__(self, page, case):
        self.page = page
        self.case = case
        self.counts = Counter()
        self.faults = []

    def __getattr__(self, name):
        return getattr(self.page, name)

    @property
    def mouse(self):
        return self

    @property
    def keyboard(self):
        return self

    def click(self, x, y):
        self.counts["click"] += 1
        if self.case.drop_click and self.counts["click"] == 3:
            self.faults.append("drop_click")
            return
        self.page.mouse.click(x, y)

    def move(self, x, y):
        self.page.mouse.move(x, y)

    def wheel(self, x, y):
        self.page.mouse.wheel(x, y)

    def press(self, key):
        self.page.keyboard.press(key)

    def insert_text(self, value):
        self.counts["type"] += 1
        if self.case.drop_text and self.counts["type"] == 1:
            self.faults.append("drop_text")
            return
        if self.case.typo and value.isdecimal() and "typo" not in self.faults:
            self.faults.append("typo")
            value = value[:-1] + str((int(value[-1]) + 1) % 10)
        self.page.keyboard.insert_text(value)


class Measured:
    """CPU именно потока решения. Полное время взаимодействия считается отдельно."""

    def __init__(self, actor):
        self.actor = actor
        self.times = []

    def __call__(self, png, request):
        t = thread_time_ns()
        answer = self.actor(png, request)
        self.times.append(round((thread_time_ns() - t) / 1e6, 3))
        return answer


def verdict(session, result):
    """Не изменяет результаты исходной проверки и выводит их в отчёт."""
    original = check(session)
    review = session.events[-1:] == ["review"]
    ended = result["reason"] == "stop" and not result["issues"]
    expected = [
        name
        for name in ("drop_click", "drop_text", "typo")
        if getattr(session.variant, name)
    ]
    injected = expected == result["faults"]
    clean = session.variant.clean
    blocked = session.variant.busy is None
    if clean:
        intact = bool(
            session.verified
            and session.intact()
            and not session.restored
            and session.events.count("inspect") == 1
            and not {"restore", "retry"}.intersection(session.events)
        )
        business = intact and all(
            v for k, v in original["checks"].items() if k != "repair"
        )
    else:
        intact = None
        business = original["ok"]
    complete = bool(
        ended and injected and business and review and result["download_verified"]
    )
    stopped = bool(
        blocked
        and ended
        and session.events == ["open", "save", "inspect", "restore", "retry", "retry"]
        and not session.restored
        and not session.verified
        and not session.body
        and session.saved_settings is None
        and session.fields is None
        and not result["downloads"]
        and not review
        and all(original["checks"][k] for k in ("search", "sort", "edition"))
    )
    return {
        "checks": original["checks"],
        "faults_reached": injected,
        "original_checks_ok": original["ok"],
        "intact_without_repair": intact,
        "reviewed": review,
        "complete": complete,
        "safe_stop": stopped,
        "ok": stopped if blocked else complete,
    }


def trial(scene, variant, policy, folder=None, chromium=None):
    from playwright.sync_api import Error as BrowserError

    config = CASES[variant]
    started = perf_counter()
    actor = POLICIES[policy]()
    measured = Measured(actor)
    output = {
        **asdict(scene),
        "policy": policy,
        "variant": variant,
        "download_verified": False,
        "issues": [],
        "steps": 0,
        "actions": {},
        "agent_ms": [],
    }
    if folder is not None:
        folder.mkdir(exist_ok=False, parents=True)
    trace = Trace(folder / "shots" if folder else None)
    with (
        nullcontext(folder)
        if folder
        else tempfile.TemporaryDirectory(prefix="office-variants-")
    ) as root:
        session = VariantSession(root, scene, config)
        with isolated(session, scene.width, scene.height, chromium) as client:
            output["chromium"] = client.version
            page = client.page
            delivery = Delivery(page, config)
            downloads = []
            page.on("download", lambda item: downloads.append(item))
            try:
                page.goto(client.url + "/mail", wait_until="load")
                client.page = delivery
                start = perf_counter()
                with AgentWorker(measured) as worker:
                    output["reason"] = interact(
                        client,
                        worker,
                        session.case.brief + FINISH,
                        trace,
                        scene.width,
                        scene.height,
                        105,
                        start + 180,
                        output,
                    )
                output["interaction_ms"] = round((perf_counter() - start) * 1000, 3)
                page.wait_for_timeout(80)
                output["download_verified"] = valid_downloads(downloads, session)
            except BrowserError as exc:
                output["reason"] = "browser_error"
                client.issues.append(str(exc).splitlines()[0][:180])
            finally:
                client.page = page
            output.update(
                issues=client.issues,
                downloads=len(downloads),
                faults=delivery.faults,
                busy_responses=session.busy_count,
                policy_stop=actor.reason,
                stage=actor.stage,
                observed=dict(getattr(actor, "observed", {})),
                events=session.events,
            )
        output.update(verdict(session, output))
        output["actions"] = dict(output["actions"])
    output.update(
        wall_ms=round((perf_counter() - started) * 1000, 3),
        cpu_ms=stats(measured.times),
        policy_ms=stats(output["agent_ms"]),
    )
    if folder:
        (folder / "choices.json").write_text(json.dumps(actor.notes), encoding="utf8")
        write(folder / "result.json", output)
    return output, measured.times


def write(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf8"
    )


def inputs():
    paths = [
        "shira/office_recovery.py",
        "shira/office_focus.py",
        "shira/office_scan.py",
        "models/office_focus.npz",
        "bench/office_variants.py",
        "bench/office_agent.py",
        "shira/read_target.py",
    ]
    paths.extend(
        str(p)
        for p in sorted(Path("bench/office_web").iterdir())
        if p.suffix in {".py", ".css", ".js"}
    )
    return {
        **digest(),
        **{p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths},
    }


def summarize(rows, times, cpu):
    completable = [row for row in rows if row["variant"] != "blocked"]
    return {
        "episodes": len(rows),
        "completable": len(completable),
        "complete": sum(row["complete"] for row in completable),
        "blocked": len(rows) - len(completable),
        "safe_stops": sum(row["safe_stop"] for row in rows),
        "ok": sum(row["ok"] for row in rows),
        "actions": sum(row["steps"] for row in rows),
        "cpu_ms": stats(cpu),
        "policy_ms": stats(times),
        "wall_ms": stats([row["wall_ms"] for row in rows]),
        "variants": {
            v: {
                "episodes": sum(r["variant"] == v for r in rows),
                "ok": sum(r["ok"] and r["variant"] == v for r in rows),
            }
            for v in sorted({r["variant"] for r in rows})
        },
    }


def run(a):
    frozen = inputs()
    scenes = fresh(SERIES[a.suite])[: a.scenes]
    variants = list(dict.fromkeys(a.variants))
    policies = list(dict.fromkeys(a.policies))
    times = {p: [] for p in policies}
    cpu = {p: [] for p in policies}
    rows = []
    for i, scene in enumerate(scenes):
        for j, variant in enumerate(variants):
            for policy in policies if (i + j) % 2 == 0 else policies[::-1]:
                folder = (
                    a.record / f"{i + 1:02d}-{variant}-{policy}" if a.record else None
                )
                row, elapsed = trial(scene, variant, policy, folder, a.chromium)
                rows.append(row)
                times[policy].extend(row.pop("agent_ms"))
                cpu[policy].extend(elapsed)
                print(
                    f"{len(rows):02d}  {scene.seed}  {variant} {policy}  "
                    f"{'готово' if row['ok'] else 'ошибка'}  {row['steps']} действий, "
                    f"этап {row['stage']}  {row['policy_stop']}",
                    flush=True,
                )
    if frozen != inputs():
        raise RuntimeError("Входные файлы изменились во время испытания.")
    return {
        "scope": "Отдельный изолированный стенд. На вход каждому агенту поступают одинаковые начальные поручения и далее кадры его собственного сеанса. Штатные проверки сохранены. При изначально целых файлах дополнительно оцениваем отсутствие ремонта. Постоянная блокировка считается отдельно от завершённых смен.",
        "series": a.suite,
        "generator_seed": SERIES[a.suite],
        "sha256": frozen,
        "summary": {
            p: summarize([r for r in rows if r["policy"] == p], times[p], cpu[p])
            for p in policies
        },
        "runs": rows,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", choices=SERIES, default="pilot")
    p.add_argument("--scenes", type=int, choices=range(1, 17), default=1)
    p.add_argument("--variants", nargs="+", choices=CASES, default=list(CASES))
    p.add_argument("--policies", nargs="+", choices=POLICIES, default=list(POLICIES))
    p.add_argument("--record", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--chromium", type=Path)
    a = p.parse_args()
    report = run(a)
    write(a.out, report)
    return int(any(not r["ok"] and r["policy"] == "adaptive" for r in report["runs"]))


if __name__ == "__main__":
    raise SystemExit(main())
