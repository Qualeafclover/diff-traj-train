import logging
import re

import numpy as np
import pandas as pd

from forecasters import Forecaster
from trajs import TrajectoryGroup

logger = logging.getLogger(__name__)


class OneShot:
    """Forecast from each cutoff to several horizons and score against real SGD.

    Every forecaster is scored on the same cutoffs: those where every forecaster's
    past selector finds its snapshots, at or after ``first_cutoff`` and aligned to
    ``cutoff_every``. Rows are one per run, forecaster, cutoff and horizon.
    """

    def __init__(self, first_cutoff: int, cutoff_every: int, horizons: list[int], repeat_pattern: str | None = r"-?run=[^-/]+"):
        self.first_cutoff = first_cutoff
        self.cutoff_every = cutoff_every
        self.horizons = list(horizons)
        # Removing this pattern from run names gives the key shared by repeats of one setting.
        self.repeat_pattern = repeat_pattern

    def real_metrics(self, group: TrajectoryGroup, evaluator) -> pd.DataFrame:
        """Metrics of the real SGD heads at every snapshot: one row per run and step."""
        rows = []
        for i, step in enumerate(group.steps):
            metrics = evaluator.evaluate(group.trajectories[:, i])
            rows.append(pd.DataFrame({"group": group.label, "run": group.names, "step": int(step), **metrics}))
        return pd.concat(rows, ignore_index=True)

    def run(self, group: TrajectoryGroup, forecasters: dict[str, Forecaster], evaluator, real: pd.DataFrame) -> pd.DataFrame:
        steps = group.steps
        step_index = {int(step): i for i, step in enumerate(steps)}
        # Each forecaster's past snapshots at every candidate cutoff (None where it can't be cut).
        past_index = {
            name: [forecaster.past.indices(steps, i) for i in range(len(steps))] for name, forecaster in forecasters.items()
        }
        cutoffs = [
            i for i, step in enumerate(steps)
            if step >= self.first_cutoff
            and (step - self.first_cutoff) % self.cutoff_every == 0
            and all(index[i] is not None for index in past_index.values())
        ]
        if not cutoffs:
            raise ValueError(f"No cutoffs for group {group.label}: check first_cutoff, cutoff_every and past selectors")
        logger.info(f"Group {group.label}: {len(cutoffs)} cutoffs from step {steps[cutoffs[0]]} to {steps[cutoffs[-1]]}")

        real_by_step = {step: frame.set_index("run").loc[group.names] for step, frame in real.groupby("step")}
        trajectories = group.trajectories.astype(np.float64)
        records = []
        for name, forecaster in forecasters.items():
            for cutoff in cutoffs:
                targets = [(h, step_index[int(steps[cutoff]) + h]) for h in self.horizons if int(steps[cutoff]) + h in step_index]
                if not targets:
                    continue
                past = trajectories[:, past_index[name][cutoff]]
                past_steps = steps[past_index[name][cutoff]]
                target_steps = np.array([steps[target] for _, target in targets])
                predicted = forecaster.predict(past, past_steps, target_steps, group.layout)
                if predicted.shape != (len(trajectories), len(targets), trajectories.shape[2]):
                    raise ValueError(f"{name} returned shape {predicted.shape}")

                for j, (horizon, target) in enumerate(targets):
                    metrics = evaluator.evaluate(predicted[:, j])
                    real_target = real_by_step[int(steps[target])]
                    moved = np.linalg.norm(trajectories[:, target] - trajectories[:, cutoff], axis=1)
                    weight_error = np.linalg.norm(predicted[:, j] - trajectories[:, target], axis=1)
                    records.append(
                        pd.DataFrame(
                            {
                                "group": group.label,
                                "run": group.names,
                                "method": name,
                                "cutoff_step": int(steps[cutoff]),
                                "horizon": horizon,
                                "loss": metrics["loss"],
                                "accuracy": metrics["accuracy"],
                                "excess_loss": metrics["loss"] - real_target["loss"].to_numpy(),
                                "excess_accuracy": metrics["accuracy"] - real_target["accuracy"].to_numpy(),
                                "weight_error": weight_error,
                                "relative_error": weight_error / moved,
                            }
                        )
                    )
            logger.info(f"Group {group.label}: scored {name}")
        results = pd.concat(records, ignore_index=True)

        # Share of SGD's progress recovered relative to stopping at the cutoff (the "no change" forecast,
        # computed here from the real heads so it doesn't depend on which forecasters are configured).
        cutoff_loss = real.set_index(["run", "step"])["loss"]
        stop_excess = (
            cutoff_loss.reindex(pd.MultiIndex.from_arrays([results["run"], results["cutoff_step"]])).to_numpy()
            - cutoff_loss.reindex(pd.MultiIndex.from_arrays([results["run"], results["cutoff_step"] + results["horizon"]])).to_numpy()
        )
        # stop_excess = loss(cutoff) - loss(target): what stopping costs. 1 - excess / that.
        results["progress_recovered"] = 1 - results["excess_loss"] / stop_excess
        return results

    def noise_floor(self, real: pd.DataFrame) -> pd.DataFrame | None:
        """Std of final metrics across repeats of the same setting (median over settings), for scale."""
        if self.repeat_pattern is None:
            return None
        final = real[real["step"] == real["step"].max()].copy()
        final["key"] = [re.sub(self.repeat_pattern, "", name) for name in final["run"]]
        counts = final.groupby(["group", "key"]).size()
        repeated = counts.loc[counts > 1].index
        if len(repeated) == 0:
            return None
        final = final.set_index(["group", "key"]).loc[repeated]
        spread = final.groupby(["group", "key"])[["loss", "accuracy"]].std()
        return spread.groupby("group").median().assign(settings=spread.groupby("group").size())

    def summarize(self, results: pd.DataFrame, real: pd.DataFrame, method_order: list[str]) -> str:
        """Plain-text tables of medians by group, method and horizon."""
        sections = []
        for column, title in [
            ("excess_loss", "Median excess val loss (0 = matches SGD)"),
            ("progress_recovered", "Median progress recovered (0 = no better than stopping, 1 = matches SGD)"),
            ("excess_accuracy", "Median excess val accuracy (0 = matches SGD)"),
            ("relative_error", "Median relative weight error (stopping = 1.0)"),
        ]:
            table = (
                results.pivot_table(index=["group", "method"], columns="horizon", values=column, aggfunc="median")
                .reindex(method_order, level="method")
            )
            sections.append(f"{title}\n{table.round(4).to_string()}")

        noise = self.noise_floor(real)
        if noise is not None:
            sections.append(f"Std of final val metrics across repeated runs (median over settings)\n{noise.round(4).to_string()}")

        loss_by_step = real.groupby(["group", "step"])["loss"].median().unstack("group")
        shown = loss_by_step.iloc[:: max(1, len(loss_by_step) // 10)]
        sections.append(f"Median real val loss by step\n{shown.round(3).to_string()}")
        return "\n\n".join(sections)
