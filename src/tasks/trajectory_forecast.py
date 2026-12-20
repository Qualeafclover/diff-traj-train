"""Train a weight-trajectory forecaster on ``dsets.TrajWindows``.

The task is the same for every method: the model brings its own representation
and loss through two methods,

    training_loss(batch, sample=True) -> scalar
    forecast(past, past_steps, target_steps) -> predicted raw weights [B, T, P]

Validation logs the model's own loss (``val/loss``, over all weights) and the
relative weight error of its forecasts (``val/relative_error``, median over
windows and targets; ``val/relative_error/h=<steps>`` per horizon when the future
selector uses fixed horizons). Relative error is ||forecast - real|| over
||real - cutoff||, the same number ``eval_forecast.py`` reports, so 1.0 means
"no better than keeping the cutoff weights" and runs of different methods are
directly comparable.

Checkpoints carry what ``forecasters.LearnedForecaster`` needs to rebuild the
model and cut the same past windows.

Example ``task`` config:

    task:
      type: TrajectoryForecast
      model:
        type: Introspection
        params: {hidden: [40]}
      optimizer:
        type: torch_optimizer
        params: {optimizer_name: Adam, lr: 5.0e-4}
      scheduler:
        type: torch_scheduler
        params: {name: ConstantLR, factor: 1.0, total_iters: 0}
        config_params: {interval: step, frequency: 1, name: progress/lr}
"""
import logging
from typing import cast

import pytorch_lightning as pl
import torch
from omegaconf import OmegaConf
from pytorch_lightning.utilities.types import OptimizerLRSchedulerConfig

import models
import optims
import scheds
from trajs import Horizons

logger = logging.getLogger(__name__)

# Keys of TrajWindows.info a model may need when it is rebuilt from a checkpoint.
INFO_KEYS = ("param_size", "past_size", "future_size", "max_step", "snapshot_spacing")


class TrajectoryForecast(pl.LightningModule):
    def __init__(self, args, task_config, dataset_info, verbose=True):
        super().__init__()
        self.args = args
        self.task_config = task_config
        self.dataset_info = dataset_info

        self.model = getattr(models, self.task_config.model.type)(dataset_info, **self.task_config.model.get("params", {}))
        if verbose:
            parameters = sum(p.numel() for p in self.model.parameters())
            logger.info(f"Model: {parameters} parameters\n{self.model}")

        future = dataset_info["future"]
        # Per-horizon validation curves only make sense when every window has the same horizons.
        self.val_horizons = list(future.horizons) if isinstance(future, Horizons) else None
        self.accumulated_metrics: dict[str, list[float]] = {}
        self.val_errors: list[torch.Tensor] = []
        self.val_error_horizons: list[torch.Tensor] = []

    def forward(self, past, past_steps, target_steps):
        return self.model.forecast(past, past_steps, target_steps)

    def accumulate_log(self, metrics: dict[str, float]):
        for name, value in metrics.items():
            self.accumulated_metrics.setdefault(name, []).append(float(value))

        interval = self.trainer.log_every_n_steps  # type: ignore
        if self.global_step % interval == 0:
            log_metrics = {name: sum(values) / len(values) for name, values in self.accumulated_metrics.items()}
            self.log_dict(log_metrics, on_step=True, on_epoch=False, prog_bar=True)
            self.accumulated_metrics.clear()

    def training_step(self, batch, batch_idx):
        loss = self.model.training_loss(batch)
        self.accumulate_log({"train/loss": float(loss.detach())})
        return loss

    def validation_step(self, batch, batch_idx):
        loss = self.model.training_loss(batch, sample=False)
        self.log("val/loss", loss, on_step=False, on_epoch=True, prog_bar=True, batch_size=len(batch["past"]))

        predicted = self.model.forecast(batch["past"], batch["past_steps"], batch["future_steps"])
        moved = (batch["future"] - batch["past"][:, -1:]).norm(dim=2)
        error = (predicted - batch["future"]).norm(dim=2) / moved.clamp_min(1e-12)
        mask = batch["future_mask"]
        self.val_errors.append(error[mask].detach().cpu())
        self.val_error_horizons.append(batch["horizons"][mask].detach().cpu())
        return loss

    def on_validation_epoch_end(self):
        if not self.val_errors:
            return
        errors = torch.cat(self.val_errors)
        horizons = torch.cat(self.val_error_horizons)
        metrics = {"val/relative_error": errors.median().item()}
        for horizon in self.val_horizons or []:
            selected = errors[horizons == horizon]
            if len(selected):
                metrics[f"val/relative_error/h={horizon}"] = selected.median().item()
        self.log_dict(metrics, prog_bar=False)
        self.val_errors.clear()
        self.val_error_horizons.clear()

    def configure_optimizers(self) -> OptimizerLRSchedulerConfig:
        optimizer = getattr(optims, self.task_config.optimizer.type)(
            params=self.model.parameters(), **self.task_config.optimizer.params
        )
        scheduler = getattr(scheds, self.task_config.scheduler.type)(
            optimizer=optimizer, **self.task_config.scheduler.params
        )
        return cast(OptimizerLRSchedulerConfig, {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                **self.task_config.scheduler.config_params,
            },
        })

    def on_save_checkpoint(self, checkpoint):
        # Everything LearnedForecaster needs, without the training data or this class.
        checkpoint["forecaster"] = {
            "model_type": self.task_config.model.type,
            "model_params": OmegaConf.to_container(self.task_config.model.get("params", {}), resolve=True),
            "info": {key: self.dataset_info[key] for key in INFO_KEYS},
            "past": self.dataset_info["past"],
            "future": self.dataset_info["future"],
            "model_state": self.model.state_dict(),
        }
