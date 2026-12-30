"""Evaluate gate selection without letting this score choose what to publish."""

from pathlib import Path
from contextlib import redirect_stdout
import io
import json
import argparse
from bench.phrase_sessions import build, evaluate
from shira.semantic import Meaning


def compare(dir, out, sets):
    encoder = Meaning(Path(".local/models"))
    report = {}
    for path in [
        None,
        *sorted((p for p in dir.glob("*.npz") if p.name != "labels.npz")),
    ]:
        model = build(Path("models/phrase_context.npz"), encoder, gate_path=path)
        label = path.stem if path else "off"
        result = {}
        for s in sets:
            with redirect_stdout(io.StringIO()):
                res = evaluate(model, False, path=s)
            result[s.stem] = res
        report[label] = result
        print(
            label,
            "start/edit/chains/bad",
            " ".join(
                f"{v['start_correct']}/{v['edit_correct']}/{v['chains']}/{v.get('bad_draft', 0)}"
                for v in result.values()
            ),
            flush=True,
        )
        out.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dir", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("sets", nargs="+", type=Path)
    a = p.parse_args()
    compare(a.dir, a.out, a.sets)


if __name__ == "__main__":
    main()
