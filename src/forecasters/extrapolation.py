"""Forecasters that need no training: they extrapolate from the past window alone."""
import numpy as np

from forecasters.base import Forecaster
from trajs import Recent


class NoChange(Forecaster):
    """Keep the last observed parameters."""

    past = Recent(1)

    def predict(self, past, past_steps, target_steps, layout):
        return np.repeat(past[:, -1:], len(target_steps), axis=1)


class LinearFit(Forecaster):
    """Least-squares line through the last ``k`` snapshots, per parameter."""

    def __init__(self, k: int, spacing: int | None = None):
        if k < 2:
            raise ValueError(f"LinearFit needs k >= 2, got {k}")
        self.past = Recent(k, spacing)

    def predict(self, past, past_steps, target_steps, layout):
        past_steps = past_steps.astype(np.float64)
        centered = past_steps - past_steps.mean()
        past_mean = past.mean(axis=1)
        slope = (centered[None, :, None] * (past - past_mean[:, None])).sum(axis=1) / (centered**2).sum()
        offsets = target_steps.astype(np.float64) - past_steps.mean()
        return past_mean[:, None] + slope[:, None] * offsets[None, :, None]


class DecayFit(Forecaster):
    """Keep the direction of the last ``k`` snapshots, with step sizes shrinking geometrically.

    Updates are projected onto the net direction of the window (which reduces
    minibatch noise), a geometric decay rate is fitted to their sizes per run, and
    the remaining travel is the geometric series of that decay.
    """

    def __init__(self, k: int, min_rate: float = 0.5, max_rate: float = 0.999, spacing: int | None = None):
        if k < 3:
            raise ValueError(f"DecayFit needs k >= 3 to fit a rate, got {k}")
        self.past = Recent(k, spacing)
        self.min_rate = min_rate
        self.max_rate = max_rate

    def predict(self, past, past_steps, target_steps, layout):
        interval = past_steps[1] - past_steps[0]
        if not np.all(np.diff(past_steps) == interval):
            raise ValueError("DecayFit needs evenly spaced snapshots")
        net = past[:, -1] - past[:, 0]
        direction = net / np.linalg.norm(net, axis=1, keepdims=True)

        speeds = (np.diff(past, axis=1) * direction[:, None]).sum(axis=2).clip(min=1e-8)
        positions = np.arange(speeds.shape[1]) - (speeds.shape[1] - 1) / 2
        log_speeds = np.log(speeds)
        log_slope = (positions * (log_speeds - log_speeds.mean(axis=1, keepdims=True))).sum(axis=1) / (positions**2).sum()
        rate = np.exp(log_slope).clip(self.min_rate, self.max_rate)
        last_speed = np.exp(log_speeds.mean(axis=1) + log_slope * positions[-1])

        remaining = (target_steps - past_steps[-1]) / interval  # [targets]
        travel = last_speed[:, None] * rate[:, None] * (1 - rate[:, None] ** remaining[None, :]) / (1 - rate[:, None])
        return past[:, -1][:, None] + direction[:, None] * travel[..., None]


class Ema(Forecaster):
    """Exponential moving average of the last ``k`` snapshots, held constant.

    Tests whether averaging out minibatch noise alone beats the raw last snapshot.
    ``decay`` is per snapshot: weights are decay**(age), newest has age 0.
    """

    def __init__(self, k: int, decay: float, spacing: int | None = None):
        if not 0 < decay < 1:
            raise ValueError(f"decay must be in (0, 1), got {decay}")
        self.past = Recent(k, spacing)
        self.decay = decay

    def predict(self, past, past_steps, target_steps, layout):
        weights = self.decay ** np.arange(past.shape[1] - 1, -1, -1, dtype=np.float64)
        average = (past * weights[None, :, None]).sum(axis=1) / weights.sum()
        return np.repeat(average[:, None], len(target_steps), axis=1)
