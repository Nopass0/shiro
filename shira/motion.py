"""Causal action learner shared by CPU training, scoring and Java export.

Input frame t plus the recurrent state from t-1 predicts keyboard and look at
t. The game response first appears in frame t+1. Future labels are used for
auxiliary supervision only. The raw pose and action history are never inputs.
"""

from __future__ import annotations

import numpy as np

KEYS = ("forward", "back", "left", "right", "jump", "sprint", "sneak", "attack", "use")
EDGES = (0.075, 0.375, 0.825, 1.725, 3.525, 7.125, 14.325)
CENTERS = (
    -18.0,
    -9.6,
    -4.8,
    -2.4,
    -1.2,
    -0.6,
    -0.15,
    0.0,
    0.15,
    0.6,
    1.2,
    2.4,
    4.8,
    9.6,
    18.0,
)
BINS = len(CENTERS)
MOTOR = len(KEYS) + BINS * 2
AUX = len(KEYS) + 2
HORIZON = 10
WIDTH = 244
ROLL = 64


def quantize(mouse):
    # A small neighbourhood of zero is a single independent outcome.
    mouse = np.asarray(mouse)
    return (
        np.sign(mouse) * np.searchsorted(EDGES, np.abs(mouse), side="right")
        + len(EDGES)
    ).astype(np.int64)


def mirror(x, y):
    """Horizontal reflection swaps A/D, yaw, and screen columns."""
    out = x.copy()
    fields = out[..., :-4].reshape(*x.shape[:-1], 4, 6, 10)
    fields[:] = fields[..., ::-1, :].copy()
    fields[..., 5] *= -1
    out[..., -4] *= -1
    ny = y.copy()
    ny[..., 2] = y[..., 3]
    ny[..., 3] = y[..., 2]
    ny[..., -1] *= -1
    return out, ny


def targets(y, steps=HORIZON):
    """Forecast duration fractions and accumulated look over ticks t+1...t+k.

    No incomplete target crosses a video boundary.
    """
    z = np.zeros((len(y), AUX + 1), np.float32)
    sums = np.cumsum(y, axis=0, dtype=np.float64)
    z[:-steps, :AUX] = (sums[steps:] - sums[:-steps]) / steps
    z[:-steps, -3:-1] = np.tanh(z[:-steps, -3:-1] * 0.5)
    z[:-steps, -1] = 1.0
    return z


def distribution(x):
    p = np.exp(x - x.max(-1, keepdims=True))
    return p / p.sum(-1, keepdims=True)


def decode(z):
    """Return key likelihoods, mean signed pitch and yaw, and coarse plan."""
    z = np.asarray(z)
    key = 1 / (1 + np.exp(-np.clip(z[..., : len(KEYS)], -30, 30)))
    logits = z[..., len(KEYS) : MOTOR].reshape(*z.shape[:-1], 2, BINS)
    look = distribution(logits)
    mean = look @ np.array(CENTERS, "f")
    plan = 1 / (1 + np.exp(-np.clip(z[..., MOTOR : MOTOR + len(KEYS)], -30, 30)))
    return key, mean, look, plan, np.tanh(z[..., -2:])


def torch_model(hidden=80, embed=72, recurrent=True, guidance=True):
    """Weights are exported as dense arrays. No torch is needed for play."""
    import torch
    from torch import nn

    class Motion(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Linear(WIDTH, embed)
            self.memory = (
                nn.GRU(embed, hidden, batch_first=True)
                if recurrent
                else nn.Linear(embed, hidden)
            )
            self.plan = nn.Linear(hidden, AUX)
            self.motor = nn.Linear(hidden + embed + (AUX if guidance else 0), MOTOR)
            self.config = (hidden, embed, recurrent, guidance)

        def forward(self, x, state=None):
            encoded = torch.relu(self.encoder(x))
            if recurrent:
                memory, state = self.memory(encoded, state)
            else:
                memory = torch.tanh(self.memory(encoded))
            plan = self.plan(memory)
            inputs = [encoded, memory]
            if guidance:
                inputs.append(torch.tanh(plan))
            z = self.motor(torch.cat(inputs, dim=-1))
            return torch.cat((z, plan), dim=-1), state

    return Motion()
