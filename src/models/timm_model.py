import logging
from typing import Any

import timm
import torch

logger = logging.getLogger(__name__)


def build_mlp_head(in_features: int, hidden: list[int], out_features: int, activation: str) -> torch.nn.Sequential:
    layers = []
    for width in hidden:
        layers += [torch.nn.Linear(in_features, width), getattr(torch.nn, activation)()]
        in_features = width
    layers.append(torch.nn.Linear(in_features, out_features))
    return torch.nn.Sequential(*layers)


def timm_autoclasses(
    dataset_info,
    *args,
    seed: int | None = None,
    fork_rng_devices=None,
    head_hidden: list[int] | None = None,
    head_activation: str = "ReLU",
    **kwargs,
):
    """Create a timm model, optionally replacing its linear classifier with an MLP.

    ``head_hidden`` lists the hidden widths, e.g. ``[32]`` for one hidden layer.
    The MLP keeps the classifier's module name, so ``head`` still selects it.
    """
    kwargs["num_classes"] = dataset_info["num_classes"]

    def create() -> torch.nn.Module:
        # Typed as Any: create_model returns a plain nn.Module, which doesn't
        # declare timm's get_classifier() or pretrained_cfg.
        model: Any = timm.create_model(**kwargs)
        if head_hidden:
            classifier = model.get_classifier()
            mlp = build_mlp_head(classifier.in_features, list(head_hidden), classifier.out_features, head_activation)
            model.set_submodule(model.pretrained_cfg["classifier"], mlp)
            logger.info("Replaced classifier with MLP head: %s", mlp)
        return model

    if seed is None:
        model = create()
    else:
        with torch.random.fork_rng(devices=fork_rng_devices):
            torch.manual_seed(seed)
            model = create()
    return model
