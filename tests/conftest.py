"""Shared helpers: a synthetic array with a planted week-lag structure, and a tiny trunk.

`show` prints what a test saw next to the test's own name, so a run of the suite reads as a list of results rather
than one summary line.
"""
import numpy as np
import torch


def show(name, **values):
    rendered = ", ".join(f"{k}={v}" for k, v in values.items())
    print(f"[{name}] {rendered}")


N, T, H, S, LAG = 6, 12, 12, 288, 288


def planted_array(step_count=1400, sensor_count=N, repeating_sensors=(0, 1, 2), seed=0):
    """Half the sensors repeat one lag earlier exactly, half carry a cycle that does not repeat at the lag.

    The cycle's period does not divide the lag, so the week-earlier value is the wrong answer for those sensors and
    substituting it must cost accuracy. That is what makes the test able to tell a learned decision from a switch.
    """
    generator = np.random.default_rng(seed)
    step_index = np.arange(step_count)[:, None]
    seasonal_cycle = 180.0 + 90.0 * np.sin(2 * np.pi * step_index / 100.0) + 0.02 * step_index
    array = seasonal_cycle + generator.normal(0.0, 12.0, size=(step_count, sensor_count))
    array[array < 1.0] = 0.0
    for sensor in repeating_sensors:
        for step_index in range(LAG, step_count):
            array[step_index, sensor] = array[step_index - LAG, sensor]
    return array.astype(np.float64)


def topology(sensor_count=N, seed=0):
    generator = torch.Generator().manual_seed(seed)
    adjacency = (torch.rand(sensor_count, sensor_count, generator=generator) > 0.6).float()
    adjacency = ((adjacency + adjacency.T) > 0).float()
    adjacency.fill_diagonal_(0.0)
    return adjacency
