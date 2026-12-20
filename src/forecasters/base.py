import numpy as np

from trajs import ParamLayout, PastSelector, Recent


class Forecaster:
    """Predicts future parameters from a window of past snapshots.

    Subclasses set ``past`` (a ``trajs.PastSelector``: which snapshots they see,
    ending at the cutoff) and implement ``predict``. Learned forecasters load a
    trained checkpoint in ``__init__`` and reuse the selector they were trained with;
    training happens in a separate script.
    """

    past: PastSelector = Recent(1)

    @property
    def history(self) -> int:
        """Number of past snapshots passed to ``predict``."""
        return self.past.size

    def predict(
        self,
        past: np.ndarray,
        past_steps: np.ndarray,
        target_steps: np.ndarray,
        layout: ParamLayout,
    ) -> np.ndarray:
        """Forecast parameters at each target step.

        Args:
            past: [runs, history, parameters], oldest first; the last entry is the cutoff.
            past_steps: [history] training steps of ``past``.
            target_steps: [targets] training steps to forecast (all after the cutoff).
            layout: names and shapes of the flattened parameters.

        Returns:
            [runs, targets, parameters]
        """
        raise NotImplementedError

    def __repr__(self) -> str:
        params = ", ".join(f"{key}={value}" for key, value in vars(self).items())
        return f"{type(self).__name__}({params})"
