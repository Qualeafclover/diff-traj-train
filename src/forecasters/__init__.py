from .base import Forecaster
from .extrapolation import DecayFit, Ema, LinearFit, NoChange
from .learned import LearnedForecaster

__all__ = [
    "Forecaster",
    "DecayFit",
    "Ema",
    "LearnedForecaster",
    "LinearFit",
    "NoChange",
]
