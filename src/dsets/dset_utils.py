
import copy
from typing import Any, Protocol, cast

import numpy as np
import torch
import torchvision
from rich.progress import track
from torch.utils.data import Dataset


class LabeledDataset(Protocol):
    """A map-style dataset of (input, label) items with class names.

    For example a torchvision dataset, or a ``Subset`` of one with ``classes`` set on it.
    """

    classes: list[str]

    def __len__(self) -> int: ...

    def __getitem__(self, index: int) -> tuple[Any, int]: ...


def resolve_shuffle_seed(seed: int | None) -> int:
    """Return a valid PyTorch seed, generating one when the config uses null."""
    if seed is not None:
        return int(seed)
    return int(np.random.default_rng().integers(0, 2**63 - 1))


def image_classification_collate_fn(batch):
    images, labels = zip(*batch)

    return {
        "image": torch.stack(images),
        "label": torch.tensor(labels),
    }


def clone_with_transform(source_dataset: Dataset, transform: torchvision.transforms.Compose) -> Dataset:
    """
    Best-effort clone that swaps transform while preserving wrappers.
    """
    source = cast(Any, source_dataset)

    if hasattr(source_dataset, "base_ds"):
        cloned = copy.copy(source)
        base_ds = source.base_ds

        if hasattr(base_ds, "transform"):
            cloned.base_ds = copy.copy(base_ds)
            cloned.base_ds.transform = transform
            return cloned

        if hasattr(base_ds, "datasets"):
            cloned_base = copy.copy(base_ds)
            cloned_base.datasets = []
            for ds in base_ds.datasets:
                ds_clone = copy.copy(ds)
                if hasattr(ds_clone, "transform"):
                    ds_clone.transform = transform
                cloned_base.datasets.append(ds_clone)
            if hasattr(base_ds, "classes"):
                cloned_base.classes = base_ds.classes
            cloned.base_ds = cloned_base
            return cloned

    if hasattr(source_dataset, "transform"):
        cloned = copy.copy(source)
        cloned.transform = transform
        return cloned

    return source_dataset


class InMemoryDataset(Dataset):
    def __init__(self, dataset, description="Loading dataset into memory..."):
        self.data = []
        self.targets = []

        for x, y in track(dataset, description=description):
            self.data.append(x)
            self.targets.append(y)

        self.data = torch.stack(self.data)
        self.targets = torch.tensor(self.targets)
        self.classes = dataset.classes

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], self.targets[idx]
