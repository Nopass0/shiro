"""Offline readout and synthetic scene. Never sends actions to other processes."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2
from load import Movie
from sensor import HERE, Sensor
from stage import Pursuit, Room


def check(path=None):
    s = Sensor(HERE)
    r = Pursuit(Room(3703028, False), s, "fused")
    count = 0
    for i in range(60):
        if i == 35:
            r.select(1)
        r.tick(blocked=r.goal if i == 19 else -1)
        if i == 19 and r.command.any():
            raise ValueError("Поворот на пустой цели")
        count += int(r.error < 2)
    if count < 20:
        raise ValueError("Стенд не прошёл проверку")
    print("3D", count, 60, "OK")
    if path is not None:
        s.reset()
        m = Movie(path)
        ticks = 0
        try:
            while (b := m.next()) is not None and ticks < 180:
                rgb = cv2.resize(b, (128, 72), interpolation=cv2.INTER_AREA)
                s.update(cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB))
                ticks += 1
        finally:
            m.close()
        print(m.backend, ticks, "OK")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("movie", nargs="?")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    check(a.movie)


if __name__ == "__main__":
    main()
