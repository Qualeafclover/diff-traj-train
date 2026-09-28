import numpy as np
import pytorch_lightning as pl
import torch
import torchvision
from torch.utils.data import DataLoader, Subset

import trans
from dsets.dset_utils import (
    InMemoryDataset,
    clone_with_transform,
    image_classification_collate_fn,
    resolve_shuffle_seed,
)
from utils.get_root import get_project_root


# CIFAR100 will be loaded into memory
class CIFAR100(pl.LightningDataModule):
    def __init__(self, args, data_config):
        super().__init__()
        self.args = args
        self.data_config = data_config
        self.shuffle_seed = resolve_shuffle_seed(self.data_config.dataloader.shuffle_seed)
        self.rng = np.random.default_rng(self.shuffle_seed)
        self.setup_done = False

    def setup(self, stage=None, verbose=True):
        if self.setup_done:
            return

        # Setup dataset transforms
        self.train_compose_fn = torchvision.transforms.Compose([
            getattr(trans, transform_cfg["type"])(transform_cfg["name"], **transform_cfg["params"])
            for transform_cfg in self.data_config.transforms.train
        ])
        self.valid_compose_fn = torchvision.transforms.Compose([
            getattr(trans, transform_cfg["type"])(transform_cfg["name"], **transform_cfg["params"])
            for transform_cfg in self.data_config.transforms.validation
        ])

        # Setup datasets
        cifar_root = get_project_root() / "data/CIFAR100"
        trainvalid_ds = torchvision.datasets.CIFAR100(
            root=cifar_root,
            train=True,
            download=False,
            transform=self.train_compose_fn,
        )
        self.test_ds = torchvision.datasets.CIFAR100(
            root=cifar_root,
            train=False,
            download=False,
            transform=self.valid_compose_fn,
        )
        assert trainvalid_ds.classes == self.test_ds.classes

        train_full_val_tf = clone_with_transform(trainvalid_ds, self.valid_compose_fn)
        valid_len = int(self.data_config.params.reformat_tts * len(trainvalid_ds))

        indices = np.random.default_rng(0).permutation(len(trainvalid_ds))
        val_indices = indices[:valid_len].tolist()
        train_indices = indices[valid_len:].tolist()

        self.train_ds = Subset(trainvalid_ds, train_indices)
        self.valid_ds = Subset(train_full_val_tf, val_indices)
        setattr(self.train_ds, "classes", trainvalid_ds.classes)
        setattr(self.valid_ds, "classes", trainvalid_ds.classes)

        if self.args.ds_in_memory:
            self.train_ds = InMemoryDataset(self.train_ds, "Loading train into memory...")
            self.valid_ds = InMemoryDataset(self.valid_ds, "Loading validation into memory...")
            self.test_ds = InMemoryDataset(self.test_ds, "Loading test into memory...")

        self.info = {
            "num_classes": len(trainvalid_ds.classes),
            "train_len": len(self.train_ds),
            "valid_len": len(self.valid_ds),
            "test_len": len(self.test_ds),
        }
        self.setup_done = True

    def train_dataloader(self, workers_override=None):
        num_workers = workers_override if workers_override is not None else self.args.workers
        return DataLoader(
            self.train_ds,
            batch_size=self.data_config.dataloader.batch_size,
            num_workers=num_workers,
            shuffle=True,
            generator=torch.Generator().manual_seed(self.shuffle_seed),
            persistent_workers=num_workers > 0,
            collate_fn=image_classification_collate_fn,
        )

    def val_dataloader(self, workers_override=None):
        num_workers = workers_override if workers_override is not None else self.args.workers
        return DataLoader(
            self.valid_ds,
            batch_size=self.data_config.dataloader.batch_size,
            num_workers=num_workers,
            persistent_workers=num_workers > 0,
            collate_fn=image_classification_collate_fn,
        )

    def test_dataloader(self, workers_override=None):
        num_workers = workers_override if workers_override is not None else self.args.workers
        return DataLoader(
            self.test_ds,
            batch_size=self.data_config.dataloader.batch_size,
            num_workers=num_workers,
            persistent_workers=num_workers > 0,
            collate_fn=image_classification_collate_fn,
        )
