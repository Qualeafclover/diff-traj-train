from collections import OrderedDict
from collections.abc import Sequence

import torch
from torch import nn


def _activation(spec):
    if spec is None:
        return nn.Identity()

    if isinstance(spec, str):
        name = spec
        params = {}
    else:
        name = spec["name"]
        params = spec.get("params", {})

    try:
        activation_type = getattr(nn, name)
    except AttributeError as exc:
        raise ValueError(f"Unknown torch activation: {name}") from exc

    activation = activation_type(**params)
    if not isinstance(activation, nn.Module):
        raise TypeError(f"Activation {name} did not produce a torch module")
    return activation


def diffusion_dnn_autofeats(
    dataset_info,
    nodes: Sequence[int],
    activations: Sequence[str | dict | None],
    *,
    seed: int | None = None,
    fork_rng_devices=None,
):
    """Build a trajectory DNN using the dataset feature width as input/output.

    ``nodes`` contains hidden widths only.  For example, with a trajectory
    feature width of 65 and ``nodes=[128, 128]``, the resulting network is
    ``65 -> 128 -> 128 -> 65``.
    """
    try:
        feature_width = int(dataset_info["num_features"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("dataset_info must contain an integer 'num_features'") from exc

    if feature_width <= 0:
        raise ValueError(f"dataset_info['num_features'] must be positive, got {feature_width}")

    nodes = [feature_width, *[int(node) for node in nodes], feature_width]
    if any(node <= 0 for node in nodes):
        raise ValueError(f"all node widths must be positive, got {nodes}")
    if len(activations) != len(nodes) - 1:
        raise ValueError(
            "activations must contain one entry per Linear layer: "
            f"expected {len(nodes) - 1}, got {len(activations)}"
        )

    def build():
        layers = []
        for index, (input_width, output_width, activation_spec) in enumerate(
            zip(nodes[:-1], nodes[1:], activations)
        ):
            layers.append((f"linear_{index}", nn.Linear(input_width, output_width)))
            layers.append((f"activation_{index}", _activation(activation_spec)))
        return nn.Sequential(OrderedDict(layers))

    if seed is None:
        return build()

    with torch.random.fork_rng(devices=fork_rng_devices):
        torch.manual_seed(seed)
        return build()
