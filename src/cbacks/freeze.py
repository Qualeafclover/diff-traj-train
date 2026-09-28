import fnmatch
import logging
from collections.abc import Iterable

import pytorch_lightning as pl

logger = logging.getLogger(__name__)


class Freeze(pl.Callback):
    """Freeze all model parameters except those in the configured layers."""

    def __init__(self, layer_names: str | Iterable[str]):
        super().__init__()
        if isinstance(layer_names, str):
            layer_names = [layer_names]
        self.layer_names = tuple(layer_names)
        if not self.layer_names:
            raise ValueError("layer_names must contain at least one layer name")

    def _is_trainable(self, parameter_name: str) -> bool:
        names = {parameter_name}
        if parameter_name.startswith("model."):
            names.add(parameter_name.removeprefix("model."))
        if parameter_name.startswith("module."):
            names.add(parameter_name.removeprefix("module."))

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

    def on_fit_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule):
        matched_names = []
        frozen_count = 0

        for parameter_name, parameter in pl_module.named_parameters():
            parameter.requires_grad = self._is_trainable(parameter_name)
            if parameter.requires_grad:
                matched_names.append(parameter_name)
            else:
                frozen_count += parameter.numel()

        if not matched_names:
            configured = ", ".join(self.layer_names)
            raise ValueError(f"None of the configured layer names matched model parameters: {configured}")

        trainable_count = sum(
            parameter.numel()
            for parameter_name, parameter in pl_module.named_parameters()
            if parameter_name in matched_names
        )
        logger.info(
            "Freeze callback: keeping %d parameters trainable and freezing %d parameters",
            trainable_count,
            frozen_count,
        )
