"""Generate ephemeral Boards replies for the native motor protocol test."""

from __future__ import annotations

import argparse
import json
import runpy
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from bench.drag import snapshot, with_frame
from shira.boards import Boards
from shira.drag import Drag


def active():
    return False


def synthetic(boards, api, kind, retry_at):
    case = api["puzzle"](kind)
    trainer, shot, selected = (api[key] for key in ("trainer", "shot", "selected"))
    placed = []
    results = [boards.begin(shot(trainer(case)), kind, active)]
    for i in range(9):
        if i == retry_at:
            slip = boards.advance(shot(trainer(case, placed, refused=True)), active)
            assert slip["board"]["retry"] is True
            results.append(slip)
        placed.append(selected(case, results[-1]["action"]))
        results.append(boards.advance(shot(trainer(case, placed)), active))
    assert results[-1]["status"] == "done"
    return results


def recorded(boards, path, index, kind, ending):
    # Optional, locally generated 866 x 832 GDI test boards. No OS input.
    events = ["before", "wrong"] if ending == "wrong" else ["before", "slip", ending]
    rows = []
    for event in events:
        image = cv2.imread(str(path / f"{index}-{event}.ppm"))
        assert image is not None and image.shape == (832, 866, 3)
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        shot = snapshot(with_frame(rgb)) | {"via": "RGB"}
        if rows:
            rows.append(boards.advance(shot, active))
        else:
            rows.append(boards.begin(shot, kind, active))
    assert rows[-1]["status"] == ("confirm" if ending == "slow" else "ask")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--gdi", type=Path, help="optional local ShiroBlocks PPM fixtures")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    fixtures = runpy.run_path(str(ROOT / "tests" / "test_slip.py"))
    boards = Boards(ROOT / "models")
    boards.matcher = Drag(ROOT / "models")
    chains = []
    for index, kind in enumerate(("cards", "puzzle", "jigsaw")):
        if args.gdi:
            for outcome in ("slow", "again", "wrong"):
                chains.append(recorded(boards, args.gdi, index, kind, outcome))
        for step in (0, 3, 8):
            chains.append(synthetic(boards, fixtures, kind, step))
    # Exclude snapshots, strings, diagnostics and per-frame clocks.
    data = []
    for chain in chains:
        events = []
        for i, answer in enumerate(chain):
            event = {k: answer[k] for k in ("route", "source", "status")}
            event["id"] = i + 1
            if "board" in answer:
                event["board"] = {
                    k: answer["board"][k] for k in ("left", "total", "placed", "kind", "retry")
                }
            if "action" in answer:
                event["action"] = {k: v for k, v in answer["action"].items() if k != "label"}
                event["silent"] = answer["silent"]
            events.append(event)
        data.append(events)
    with args.destination.open("x", encoding="utf8") as out:
        json.dump(data, out, separators=(",", ":"))
    print(f"{len(chains)} series, {sum(map(len, chains))} responses")


if __name__ == "__main__":
    main()
