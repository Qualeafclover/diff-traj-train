"""Forecasters backed by a model trained with ``tasks.TrajectoryForecast``."""
from pathlib import Path

import numpy as np
import torch

import models
from forecasters.base import Forecaster
from utils.get_root import get_project_root


class LearnedForecaster(Forecaster):
    """Load a ``TrajectoryForecast`` checkpoint and forecast with its model.

    The past selector is the one the model was trained with, so evaluation cuts
    the same kind of window. ``checkpoint`` is relative to the project root unless
    absolute, e.g. ``runs/train_model/train-introspection/paper/checkpoints/best.ckpt``.
    """

    def __init__(self, checkpoint: str, device: str = "cpu", runs_per_batch: int = 64):
        path = Path(checkpoint)
        if not path.is_absolute():
            path = get_project_root() / path
        saved = torch.load(path, map_location="cpu", weights_only=False)
        if "forecaster" not in saved:
            raise ValueError(f"{path} was not written by TrajectoryForecast (no 'forecaster' entry)")
        saved = saved["forecaster"]

        self.checkpoint = str(checkpoint)
        self.past = saved["past"]
        self.trained_future = saved["future"]
        self.device = torch.device(device)
        self.runs_per_batch = runs_per_batch
        self._info = saved["info"]
        self._model = getattr(models, saved["model_type"])(
            {**saved["info"], "past": saved["past"], "future": saved["future"]}, **saved["model_params"]
        )
        self._model.load_state_dict(saved["model_state"])
        self._model.to(self.device).eval()

    def predict(self, past, past_steps, target_steps, layout):
        if layout.size != self._info["param_size"]:
            raise ValueError(f"Model was trained on {self._info['param_size']} parameters, got {layout.size}")
        past_steps = torch.as_tensor(np.asarray(past_steps), device=self.device)
        target_steps = torch.as_tensor(np.asarray(target_steps), device=self.device)
        predicted = []
        for start in range(0, len(past), self.runs_per_batch):
            chunk = torch.as_tensor(past[start : start + self.runs_per_batch], dtype=torch.float32, device=self.device)
            predicted.append(self._model.forecast(chunk, past_steps, target_steps).cpu().numpy())
        return np.concatenate(predicted).astype(np.float64)

    def __repr__(self) -> str:
        return f"LearnedForecaster(checkpoint={self.checkpoint}, past={self.past})"
