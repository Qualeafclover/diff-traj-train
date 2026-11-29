import fnmatch
from collections.abc import Iterable
from pathlib import Path

import pytorch_lightning as pl
import torch


class StoreLayers(pl.Callback):
    """Save selected model layers at the start of fit and then periodically.

    Layers are saved after every validation run by default. Setting
    ``every_n_steps`` saves every that many training steps instead.
    """

    def __init__(
        self,
        layer_names: str | Iterable[str],
        dirpath: str | None = None,
        filename: str = "layers-step={step:08d}-epoch={epoch:04d}.pt",
        every_n_steps: int | None = None,
    ):
        super().__init__()
        if isinstance(layer_names, str):
            layer_names = [layer_names]
        self.layer_names = tuple(layer_names)
        if not self.layer_names:
            raise ValueError("layer_names must contain at least one layer name")
        if every_n_steps is not None and every_n_steps < 1:
            raise ValueError(f"every_n_steps must be positive, got {every_n_steps}")
        self.dirpath = Path(dirpath) if dirpath is not None else None
        self.filename = filename
        self.every_n_steps = every_n_steps
        self._last_saved_step = None

    def _matches(self, state_name: str) -> bool:
        names = {state_name}
        if state_name.startswith("model."):
            names.add(state_name.removeprefix("model."))
        if state_name.startswith("module."):
            names.add(state_name.removeprefix("module."))

        for configured_name in self.layer_names:
            configured_name = configured_name.rstrip(".")
            for name in names:
                if (
                    name == configured_name
                    or name.startswith(f"{configured_name}.")
                    or fnmatch.fnmatchcase(name, configured_name)
                ):
                    return True
        return False

    def _output_dir(self, trainer: pl.Trainer) -> Path:
        if self.dirpath is not None:
            if self.dirpath.is_absolute():
                return self.dirpath
            base_dir = getattr(trainer, "log_dir", None) or trainer.default_root_dir
            return Path(base_dir) / self.dirpath

        base_dir = getattr(trainer, "log_dir", None) or trainer.default_root_dir
        return Path(base_dir) / "layers"

    def _save_layers(self, trainer: pl.Trainer, pl_module: pl.LightningModule):
        if not trainer.is_global_zero:
            return

        layers = {
            name: value.detach().cpu().clone()
            for name, value in pl_module.state_dict().items()
            if self._matches(name)
        }
        if not layers:
            configured = ", ".join(self.layer_names)
            raise ValueError(f"None of the configured layer names matched model state: {configured}")

        output_dir = self._output_dir(trainer)
        output_dir.mkdir(parents=True, exist_ok=True)
        filename = self.filename.format(step=trainer.global_step, epoch=trainer.current_epoch)
        torch.save(
            {
                "step": trainer.global_step,
                "epoch": trainer.current_epoch,
                "layers": layers,
            },
            output_dir / filename,
        )

    def on_fit_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule):
        self._save_layers(trainer, pl_module)

    def on_train_batch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule, outputs, batch, batch_idx):
        if self.every_n_steps is None:
            return
        step = trainer.global_step
        # global_step repeats across batches when gradients are accumulated.
        if step % self.every_n_steps == 0 and step != self._last_saved_step:
            self._save_layers(trainer, pl_module)
            self._last_saved_step = step

    def on_validation_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule):
        if trainer.sanity_checking or self.every_n_steps is not None:
            return
        self._save_layers(trainer, pl_module)
