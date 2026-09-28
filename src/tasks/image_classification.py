import logging
from typing import cast

import pytorch_lightning as pl
import torch
import torchsummary
from pytorch_lightning.utilities.types import OptimizerLRSchedulerConfig

import metrics
import models
import optims
import scheds

logger = logging.getLogger(__name__)


class ImageClassification(pl.LightningModule):
    def __init__(self, args, task_config, dataset_info, verbose=True):
        super(ImageClassification, self).__init__()
        self.args = args
        self.task_config = task_config

        self.model = getattr(models, self.task_config.model.type)(dataset_info, **self.task_config.model.params)
        if verbose:
            summary = torchsummary.summary(
                self.model,
                input_data=(tuple(self.task_config.model.model_input),),
                dtypes=[torch.float32],
                verbose=0,
            )
            logger.info(f"Model: \n{summary}")

        self.loss_fn = getattr(metrics, self.task_config.loss.type)(**self.task_config.loss.params)
        self.binary_loss = isinstance(
            self.loss_fn,
            (torch.nn.BCELoss, torch.nn.BCEWithLogitsLoss),
        )
        logger.info(f"Loss: {self.loss_fn}")

        self.metrics_dict = {
            metric_cfg["name"]: getattr(metrics, metric_cfg["type"])(**metric_cfg["params"])
            for metric_cfg in self.task_config.metrics
        }
        self.accumulated_metrics: dict[str, list[float]] = {}
        logger.info(f"Metrics: {self.metrics_dict}")

    def forward(self, x):
        return self.model(x)

    def get_pred_and_loss(self, batch):
        x, y = batch["image"], batch["label"]
        pred = self(x)
        if self.binary_loss:
            pred_for_loss = pred.squeeze(-1)
            y_for_loss = y.float()
        else:
            pred_for_loss = pred
            y_for_loss = y
        loss = self.loss_fn(pred_for_loss, y_for_loss)
        return pred, loss

    def accumulate_log(self, metrics: dict[str, float]):
        for name, value in metrics.items():
            self.accumulated_metrics.setdefault(name, []).append(float(value))

        interval = self.trainer.log_every_n_steps  # type: ignore
        if self.global_step % interval == 0:
            log_metrics = {
                name: sum(values) / len(values)
                for name, values in self.accumulated_metrics.items()
            }
            self.log_dict(log_metrics, on_step=True, on_epoch=False, prog_bar=True)
            self.accumulated_metrics.clear()

    def training_step(self, batch, batch_idx):
        pred, loss = self.get_pred_and_loss(batch)
        metric_results = {
            f"train/{name}": float(metric(pred, batch["label"]).detach())
            for name, metric in self.metrics_dict.items()
        }
        metric_results["train/loss"] = float(loss.detach())
        self.accumulate_log(metric_results)
        return loss

    def validation_step(self, batch, batch_idx):
        pred, loss = self.get_pred_and_loss(batch)
        metric_results = {f"val/{name}": metric(pred, batch["label"]) for name, metric in self.metrics_dict.items()}
        metric_results["val/loss"] = loss
        self.log_dict(metric_results, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def test_step(self, batch, batch_idx):
        pred, loss = self.get_pred_and_loss(batch)
        metric_results = {f"test/{name}": metric(pred, batch["label"]) for name, metric in self.metrics_dict.items()}
        metric_results["test/loss"] = loss
        self.log_dict(metric_results, on_step=False, on_epoch=True, prog_bar=True)
        return loss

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
