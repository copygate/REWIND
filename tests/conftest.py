"""Shared helpers: a synthetic array with a planted week-lag structure, and a tiny trunk.

`show` prints what a test saw next to the test's own name, so a run of the suite reads as a list of results rather
than one summary line.
"""
import numpy as np
import torch


def show(name, **values):
    parts = ", ".join(f"{k}={v}" for k, v in values.items())
    print(f"[{name}] {parts}")


N, T, H, S, LAG = 6, 12, 12, 288, 288


def planted(steps=1400, n=N, repeat=(0, 1, 2), seed=0):
    """Half the sensors repeat one lag earlier exactly, half carry a cycle that does not repeat at the lag.

    The cycle's period does not divide the lag, so the week-earlier value is the wrong answer for those sensors and
    substituting it must cost accuracy. That is what makes the test able to tell a learned decision from a switch.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(steps)[:, None]
    cycle = 180.0 + 90.0 * np.sin(2 * np.pi * t / 100.0) + 0.02 * t
    raw = cycle + rng.normal(0.0, 12.0, size=(steps, n))
    raw[raw < 1.0] = 0.0
    for j in repeat:
        for step in range(LAG, steps):
            raw[step, j] = raw[step - LAG, j]
    return raw.astype(np.float64)


def topology(n=N, seed=0):
    g = torch.Generator().manual_seed(seed)
    a = (torch.rand(n, n, generator=g) > 0.6).float()
    a = ((a + a.T) > 0).float()
    a.fill_diagonal_(0.0)
    return a
