import numpy as np

from trajs import ParamLayout


class Forecaster:
    """Predicts future parameters from a window of past snapshots.

    Subclasses set ``history`` (how many past snapshots they need, ending at the
    cutoff) and implement ``predict``. Learned forecasters load a trained
    checkpoint in ``__init__``; training happens in a separate script.
    """

    history: int = 1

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
