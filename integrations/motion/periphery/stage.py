"""Analytic 3D room with moving viewpoint, inertial camera and procedural textures."""

import math

import cv2
import numpy as np

CARDS = ((255, 35, 180), (19, 254, 255))
TARGETS = ("pink", "cyan")


class Room:
    def __init__(self, seed, shift):
        self.seed = seed
        rng = np.random.default_rng(seed)
        palette = np.array(
            [
                [34, 49, 74],
                [50, 98, 125],
                [70, 151, 157],
                [116, 181, 164],
                [255, 170, 81],
                [222, 97, 96],
                [222, 218, 193],
            ],
            np.uint8,
        )
        if shift:
            palette = palette[:, [1, 2, 0]]
        tiles = np.empty((512, 1024, 3), np.uint8)
        tiles[:] = palette[0]
        for y in range(0, 512, 32):
            for x in range(0, 1024, 32):
                base = palette[rng.integers(1, 4)]
                tint = palette[rng.integers(4, 7)]
                tiles[y + 1 : y + 31, x + 1 : x + 31] = base
                tiles[y + 3 : y + 29, x + 3 : x + 29] = base.astype(np.float32) * 0.7
                cx, cy = x + int(rng.integers(10, 22)), y + int(rng.integers(10, 22))
                size = int(rng.integers(4, 11))
                color = tuple(map(int, tint))
                if rng.random() < 0.5:
                    cv2.circle(
                        tiles,
                        (cx, cy),
                        size,
                        color,
                        int(rng.integers(1, 4)),
                        cv2.LINE_AA,
                    )
                else:
                    cv2.rectangle(
                        tiles, (cx - size, cy - size), (cx + size, cy + size), color, 2
                    )
                if rng.random() < 0.5:
                    tiles[y + 27 : y + 29, x + 6 : x + 24] = tint
        self.wall = cv2.GaussianBlur(tiles, (3, 3), 0.65)
        self.floor = cv2.resize(self.wall, (512, 256), interpolation=cv2.INTER_AREA)
        self.focal = float(rng.uniform(44, 66) if shift else rng.uniform(48, 56))
        self.X, self.Y = np.meshgrid(
            (np.arange(128, dtype="f") - 63.5) / self.focal,
            (np.arange(72, dtype="f") - 35.5) / self.focal,
        )
        self.start = float(rng.uniform(310, 660))
        self.phase = float(rng.uniform(-math.pi, math.pi))
        self.rate = float(rng.uniform(0.65, 1.4))
        self.sign = 1 if seed % 2 else -1

    def render(self, tick, pose, move, signs=False, blocked=-1, duplicate=-1):
        t = tick * 0.05
        a, b = map(math.radians, pose)
        # A pinhole ray is pitched and yawed, then intersected with the plane
        # of a 3D wall and floor. Horizontal motion produces parallax.
        r = math.cos(b) - self.Y * math.sin(b)
        x = self.X * math.cos(a) + r * math.sin(a)
        y = self.Y * math.cos(b) + math.sin(b)
        z = r * math.cos(a) - self.X * math.sin(a)
        walk = math.sin(0.9 * t)
        step = 0.065 * math.sin(t * 9)
        jump = (
            max(0, math.sin(math.pi * (tick % 44 - 17) / 13))
            if 17 < tick % 44 < 30
            else 0.0
        )
        pos = self.start + move * (walk * 31 + step * 7)
        height = 1.85 + move * (step + jump * 0.56)
        distance = 5.4 - move * (0.32 * walk + 0.7 * math.sin(0.87 * t))
        depth = distance / np.maximum(0.03, z)
        floor_depth = height / np.maximum(0.008, y)
        wall = cv2.remap(
            self.wall,
            pos + 49 * x * depth,
            202 + 49 * (y * depth - height + 1.85),
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_WRAP,
        )
        floor = cv2.remap(
            self.floor,
            pos * 0.5 + 32 * x * floor_depth,
            32 * (z * floor_depth - distance),
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_WRAP,
        )
        mask = floor_depth < depth
        wall[mask] = floor[mask]
        if signs:
            # Rasterize independent wall signs by intersecting the very same rays.
            # Their geometry is unavailable to the RGB controller.
            u = pos + 49 * x * depth - self.start
            v = 49 * (y * depth - height + 1.85)
            centers = self.centers(tick)
            for index, (tx, ty) in enumerate(centers):
                if index == blocked:
                    continue
                footprint = (np.abs(u - tx) + np.abs(v - ty) < 27) & ~mask
                core = (np.abs(u - tx) + np.abs(v - ty) < 19) & ~mask
                wall[footprint] = (9, 14, 37)
                wall[core] = CARDS[index]
            if duplicate != -1:
                a = (np.abs(u) + np.abs(v + 110) < 19) & ~mask
                wall[a] = CARDS[duplicate]
        return wall

    def centers(self, tick):
        t = tick * 0.05 * self.rate
        shift = 8 * math.cos(self.phase)
        return (
            (-58 + 17 * math.sin(t + self.phase), -28 + 15 * math.cos(t) + shift),
            (57 + 19 * math.cos(t - self.phase), -37 + 18 * math.sin(t * 1.2) - shift),
        )

    def project(self, tick, pose, move, idx):
        # For scoring only. This is the inverse pinhole projection, independent
        # of the colour mask and centroid computation.
        t = tick * 0.05
        a, b = map(math.radians, pose)
        walk = math.sin(0.9 * t)
        step = 0.065 * math.sin(t * 9)
        jump = math.sin(math.pi * (tick % 44 - 17) / 13) if 17 < tick % 44 < 30 else 0.0
        tx, ty = self.centers(tick)[idx]
        x = (tx - move * (31 * walk + 7 * step)) / 49
        y = ty / 49 + move * (step + jump * 0.56)
        z = 5.4 - move * (0.32 * walk + 0.7 * math.sin(0.87 * t))
        r = x * math.sin(a) + z * math.cos(a)
        depth = r * math.cos(b) + y * math.sin(b)
        return (
            np.array(
                [
                    (x * math.cos(a) - z * math.sin(a)),
                    (y * math.cos(b) - r * math.sin(b)),
                ]
            )
            * self.focal
            / max(0.01, depth)
        )

    def impulse(self, tick):
        if 14 < tick < 30 or 43 < tick < 57 or 68 < tick < 86 or 115 < tick < 129:
            t = tick * 0.082 * self.rate + self.phase
            return self.sign * np.array([0.22 * math.cos(t), 0.14 * math.sin(t)], "f")
        return np.zeros(2, "f")


class Exercise:
    # Controls are read from the last two RGB frames. No pose is passed to the
    # sensor or returned in a command.
    def __init__(self, stage, sensor, move=1.0, policy="measure", gain=0.62):
        self.stage = stage
        self.sensor = sensor
        self.move = move
        self.policy = policy
        self.gain = gain
        self.sensor.reset()
        self.angle = np.zeros(2, "f")
        self.velocity = self.angle.copy()
        self.command = self.angle.copy()
        self.index = 0

    def choose(self, f):
        if not f.valid or f.ratio < 0.34 or f.spread > 1.0:
            return np.zeros(2, "f")
        if self.policy == "vote":
            vec = -f.vote
        elif self.policy == "measure":
            vec = f.actual.turn
        elif self.policy == "predict":
            vec = f.forecast.turn
        else:
            vec = None
        n = 0 if vec is None else math.hypot(*vec)
        if n < 1e-5:
            return np.zeros(2, "f")
        strength = math.hypot(*f.center)
        return (-self.gain * min(1.10, strength) / n) * vec

    def tick(self):
        i = self.index
        self.velocity = 0.91 * self.velocity + self.stage.impulse(i) + self.command
        self.angle += self.velocity
        rgb = self.stage.render(i, self.angle, self.move)
        view = self.sensor.update(rgb)
        self.command = self.choose(view)
        self.index += 1
        return rgb, view


def locate(rgb, index):
    # The scene uses two emissive pigments. The commands are strictly local to it.
    r, g, b = rgb.transpose((2, 0, 1))
    tag = (
        (r > 243) & (g < 55) & (b > 154)
        if index == 0
        else (r < 38) & (g > 240) & (b > 240)
    )
    _n, _, stats, centers = cv2.connectedComponentsWithStats(tag.astype("u1"), 8)
    valid = np.flatnonzero(stats[1:, 4] >= 10) + 1
    if len(valid) != 1:
        return None
    c = valid[0]
    x, y, w, h, _ = stats[c]
    if (
        w < 4
        or h < 4
        or w > 21
        or h > 21
        or x <= 0
        or y <= 0
        or x + w >= 128
        or y + h >= 72
    ):
        return None
    return centers[c].astype("f") - [63.5, 35.5]


def bounded(x, limit):
    return x * (limit / max(limit, math.hypot(*x)))


class Pursuit:
    # The 3D room issues the command and awards points from the projection.
    # Only two candidate labels, two RGB frames and a fixed history reach the tracker.
    def __init__(self, room, sensor, mode="measure", move=1.0, sensitivity=1.0):
        self.stage = room
        self.sensor = sensor
        self.sensor.reset()
        self.mode = mode
        self.move = move
        self.sensitivity = sensitivity
        self.index = 0
        self.goal = 0
        self.angle = np.zeros(2, "f")
        self.velocity = self.angle.copy()
        self.command = self.angle.copy()
        self.visible = None
        self.previous = None
        self.error = None
        self.enabled = True

    def select(self, i):
        if i not in (0, 1):
            raise ValueError("Unknown wall sign")
        self.goal = i
        self.previous = None
        self.command.fill(0)

    def stop(self):
        self.enabled = False
        self.command.fill(0)
        self.sensor.reset()
        self.visible = None
        self.previous = None

    def decide(self, sample, point):
        if not self.enabled or point is None or self.mode == "off":
            return np.zeros(2, "f")
        signal = 0.35 * point
        delta = None if self.previous is None else point - self.previous
        if self.mode in ("pd", "fused", "smooth") and delta is not None:
            signal += 0.5 * delta
        if self.mode in ("fused", "smooth"):
            signal += 0.17 * point
            if delta is not None:
                signal += 0.06 * delta
        if sample.valid and sample.ratio >= 0.34 and sample.spread <= 1.0:
            vec = None
            if self.mode == "vote":
                vec = -sample.vote
            elif self.mode in ("measure", "fused"):
                vec = sample.actual.turn
            elif self.mode == "predict":
                vec = sample.forecast.turn
            if vec is not None:
                amplitude = min(3.0, math.hypot(*sample.center))
                signal -= (
                    (0.20 if self.mode == "fused" else 0.62)
                    * amplitude
                    * vec
                    / max(0.01, math.hypot(*vec))
                )
                if delta is not None and self.mode == "measure":
                    signal += 0.15 * delta
        return bounded(signal, 3.8).astype("f")

    def tick(self, blocked=-1, duplicate=-1):
        i = self.index
        self.velocity = bounded(
            0.77 * self.velocity
            + self.stage.impulse(i)
            + self.sensitivity * self.command,
            4.0,
        )
        self.angle += self.velocity
        rgb = self.stage.render(i, self.angle, self.move, True, blocked, duplicate)
        sample = self.sensor.update(rgb)
        self.visible = locate(rgb, self.goal)
        self.command = self.decide(sample, self.visible)
        self.previous = self.visible
        self.error = math.hypot(
            *self.stage.project(i, self.angle, self.move, self.goal)
        )
        self.index += 1
        return rgb, sample
