import csv
import logging
from pathlib import Path
from typing import cast

import pytorch_lightning as pl
import torch
from pytorch_lightning.utilities.types import OptimizerLRSchedulerConfig

import metrics
import models
import optims
import scheds

logger = logging.getLogger(__name__)


class TrajectoryPrediction(pl.LightningModule):
    """Train a model to predict the next state in a weight trajectory.

    This is the supervised adjacent-step baseline. The stored step values are
    kept in each batch so future diffusion-time conditioning can be added
    without changing the dataset interface.
    """

    def __init__(self, args, task_config, dataset_info, verbose=True):
        super().__init__()
        self.args = args
        self.task_config = task_config
        self.dataset_info = dataset_info

        self.model = getattr(models, task_config.model.type)(
            dataset_info,
            **task_config.model.params,
        )
        if verbose:
            logger.info("Model: %s", self.model)

        self.loss_fn = getattr(metrics, task_config.loss.type)(
            **task_config.loss.params,
        )
        logger.info("Loss: %s", self.loss_fn)

        self.metrics_dict = {
            metric_cfg["name"]: getattr(metrics, metric_cfg["type"])(**metric_cfg["params"])
            for metric_cfg in task_config.metrics
        }
        self.test_records = []
        self.test_csv_path = Path(args.runs_dir) / args.run_name / "trajectory_test.csv"
        logger.info("Metrics: %s", self.metrics_dict)

    def forward(self, current):
        return self.model(current)

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        """Predict the next weights from a pair-loader batch."""
        with torch.inference_mode():
            prediction = self(batch["current"])
        result = {"prediction": prediction}
        for key in ("step", "next_step", "run_name"):
            if key in batch:
                result[key] = batch[key]
        return result

    def get_pred_and_loss(self, batch):
        target = batch["next"]
        pred = self(batch["current"])
        loss = self.loss_fn(pred, target)
        return pred, target, loss

    def _step(self, batch, prefix):
        pred, target, loss = self.get_pred_and_loss(batch)
        self.log(
            f"{prefix}/loss",
            loss,
            on_step=prefix == "train",
            on_epoch=True,
            prog_bar=True,
        )
        for name, metric in self.metrics_dict.items():
            self.log(
                f"{prefix}/{name}",
                metric(pred, target),
                on_step=False,
                on_epoch=True,
                prog_bar=False,
            )
        return loss

    def training_step(self, batch, batch_idx):
        return self._step(batch, "train")

    def validation_step(self, batch, batch_idx):
        return self._step(batch, "val")

    def test_step(self, batch, batch_idx):
        trajectories = batch["trajectory"]
        steps = batch["steps"]
        run_names = batch["run_name"]

        # Start an independent autoregressive rollout from every possible step.
        with torch.no_grad():
            for start_index in range(trajectories.shape[1] - 1):
                current = trajectories[:, start_index]
                rollout_errors = []

                for target_index in range(start_index + 1, trajectories.shape[1]):
                    prediction = self(current)
                    target = trajectories[:, target_index]
                    rollout_errors.append((prediction - target).pow(2).mean(dim=1))
                    current = prediction

                rollout_mse = torch.stack(rollout_errors, dim=1).mean(dim=1)
                for batch_index, run_name in enumerate(run_names):
                    self.test_records.append({
                        "run_name": run_name,
                        "start_step": int(steps[batch_index, start_index].item()),
                        "start_step_index": start_index,
                        "end_step": int(steps[batch_index, -1].item()),
                        "num_predicted_steps": trajectories.shape[1] - start_index - 1,
                        "mse": float(rollout_mse[batch_index].item()),
                    })

        return None

    def on_test_epoch_end(self):
        if not self.test_records or not self.trainer.is_global_zero:
            return

        self.test_csv_path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "run_name",
            "start_step",
            "start_step_index",
            "end_step",
            "num_predicted_steps",
            "mse",
        ]
        with self.test_csv_path.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self.test_records)

        mse_values = [record["mse"] for record in self.test_records]
        self.log("test/rollout_mse", sum(mse_values) / len(mse_values), prog_bar=True)
        logger.info(
            "Saved %d trajectory test records to %s",
            len(self.test_records),
            self.test_csv_path,
        )

    def configure_optimizers(self) -> OptimizerLRSchedulerConfig:
        optimizer = getattr(optims, self.task_config.optimizer.type)(
            params=self.parameters(),
            **self.task_config.optimizer.params,
        )
        scheduler = getattr(scheds, self.task_config.scheduler.type)(
            optimizer=optimizer,
            **self.task_config.scheduler.params,
        )
        return cast(OptimizerLRSchedulerConfig, {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                **self.task_config.scheduler.config_params,
            },
        })
