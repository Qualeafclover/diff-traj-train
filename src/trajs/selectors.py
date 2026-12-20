"""Which snapshots make up a window around a cutoff.

A window is one run cut at one snapshot (the "cutoff"). A past selector picks the
snapshots a forecaster sees, ending at the cutoff; a future selector picks the
snapshots it is scored or trained against. Both work on snapshot indices into a
group's ``steps`` array, so the same selector gives the same window in training
(``dsets.TrajWindows``) and in evaluation (``protocols.OneShot``).

Build one from config with ``build_selector({"type": "Recent", "params": {"k": 10}})``.
"""
import numpy as np


def _nearest(steps: np.ndarray, step: float) -> int:
    """Index of the snapshot closest to ``step`` (ties go to the earlier one)."""
    right = int(np.searchsorted(steps, step))
    if right == 0:
        return 0
    if right == len(steps):
        return len(steps) - 1
    return right - 1 if step - steps[right - 1] <= steps[right] - step else right


class PastSelector:
    """Picks ``size`` snapshots up to and including the cutoff, oldest first."""

    size: int

    def indices(self, steps: np.ndarray, cutoff: int) -> np.ndarray | None:
        """Snapshot indices for the cutoff at index ``cutoff``, or None if the run can't provide them."""
        raise NotImplementedError

    def __repr__(self) -> str:
        params = ", ".join(f"{key}={value}" for key, value in vars(self).items() if key != "size")
        return f"{type(self).__name__}({params})"


class Recent(PastSelector):
    """The last ``k`` snapshots, ``spacing`` steps apart (None = every stored snapshot)."""

    def __init__(self, k: int, spacing: int | None = None):
        if k < 1:
            raise ValueError(f"Recent needs k >= 1, got {k}")
        if spacing is not None and spacing <= 0:
            raise ValueError(f"spacing must be positive, got {spacing}")
        self.k = int(k)
        self.spacing = None if spacing is None else int(spacing)
        self.size = self.k

    def indices(self, steps, cutoff):
        if self.spacing is None:
            if cutoff < self.k - 1:
                return None
            return np.arange(cutoff - self.k + 1, cutoff + 1)
        wanted = steps[cutoff] - self.spacing * np.arange(self.k - 1, -1, -1)
        found = np.minimum(np.searchsorted(steps, wanted), len(steps) - 1)
        if np.any(steps[found] != wanted):
            return None
        return found


class Proportional(PastSelector):
    """Snapshots at fractions of the cutoff step, as in Introspection (0, 0.4t, 0.7t, t).

    Each fraction maps to the nearest stored snapshot, so at small cutoffs
    neighbouring fractions can land on the same snapshot.
    """

    def __init__(self, fractions: list[float]):
        fractions = [float(f) for f in fractions]
        if not fractions or fractions != sorted(fractions) or fractions[0] < 0 or fractions[-1] != 1.0:
            raise ValueError(f"fractions must be ascending in [0, 1] and end at 1.0, got {fractions}")
        self.fractions = fractions
        self.size = len(fractions)

    def indices(self, steps, cutoff):
        cutoff_step = steps[cutoff]
        if cutoff_step <= 0:
            return None
        wanted = np.array(self.fractions) * cutoff_step
        found = np.array([_nearest(steps[: cutoff + 1], step) for step in wanted])
        # Every fraction needs a snapshot within half a spacing (e.g. a stored step 0 for fraction 0).
        if np.any(np.abs(steps[found] - wanted) > (steps[1] - steps[0]) / 2):
            return None
        return found


class FutureSelector:
    """Picks ``size`` target snapshots after the cutoff."""

    size: int

    def targets(self, steps: np.ndarray, cutoff: int) -> tuple[np.ndarray, np.ndarray]:
        """(target steps [size], snapshot indices [size]); index -1 where the run has no such snapshot."""
        raise NotImplementedError

    def __repr__(self) -> str:
        params = ", ".join(f"{key}={value}" for key, value in vars(self).items() if key != "size")
        return f"{type(self).__name__}({params})"


class Horizons(FutureSelector):
    """Fixed offsets after the cutoff, in training steps. Each must match a stored snapshot exactly."""

    def __init__(self, horizons: list[int]):
        horizons = sorted(int(h) for h in horizons)
        if not horizons or horizons[0] <= 0:
            raise ValueError(f"horizons must be positive, got {horizons}")
        self.horizons = horizons
        self.size = len(horizons)

    def targets(self, steps, cutoff):
        wanted = steps[cutoff] + np.asarray(self.horizons, dtype=np.int64)
        found = np.searchsorted(steps, wanted)
        clipped = np.minimum(found, len(steps) - 1)
        return wanted, np.where(steps[clipped] == wanted, clipped, -1)


class Ratios(FutureSelector):
    """Multiples of the cutoff step (Introspection predicts 2t), rounded to the nearest snapshot."""

    def __init__(self, ratios: list[float]):
        ratios = sorted(float(r) for r in ratios)
        if not ratios or ratios[0] <= 1.0:
            raise ValueError(f"ratios must be > 1, got {ratios}")
        self.ratios = ratios
        self.size = len(ratios)

    def targets(self, steps, cutoff):
        spacing = steps[1] - steps[0]
        wanted = np.array([round(r * steps[cutoff] / spacing) * spacing for r in self.ratios], dtype=np.int64)
        found = np.searchsorted(steps, wanted)
        clipped = np.minimum(found, len(steps) - 1)
        valid = (steps[clipped] == wanted) & (wanted > steps[cutoff])
        return wanted, np.where(valid, clipped, -1)


SELECTORS = {cls.__name__: cls for cls in [Recent, Proportional, Horizons, Ratios]}


def build_selector(spec) -> PastSelector | FutureSelector:
    """Build a selector from ``{"type": name, "params": {...}}`` (a dict or OmegaConf node)."""
    try:
        selector_type = SELECTORS[spec["type"]]
    except KeyError as exc:
        raise ValueError(f"Unknown selector {spec.get('type')}; choose from {sorted(SELECTORS)}") from exc
    params = spec.get("params") or {}
    return selector_type(**dict(params))
