from typing import Any, cast

import numpy as np
import pytorch_lightning as pl
import torch
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset, Subset

import tokens
from dsets.dset_utils import resolve_shuffle_seed


class SST2(pl.LightningDataModule):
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

        dataset = load_dataset("nyu-mll/glue", "sst2")

        tokenizer = getattr(
            tokens, self.data_config.tokenizer.type
        )(**self.data_config.tokenizer.params)

        def tokenize(batch):
            return tokenizer(
                batch["sentence"],
                padding="max_length",
                truncation=True,
                max_length=128,
            )

        dataset = dataset.map(tokenize, batched=True)
        dataset.set_format(
            type="torch",
            columns=[
                "input_ids",
                "attention_mask",
                "label",
            ],
        )

        trainvalid_ds = dataset["train"]
        test_ds = dataset["validation"]
        assert trainvalid_ds.features["label"].num_classes == test_ds.features["label"].num_classes

        valid_len = int(self.data_config.params.reformat_tts * len(trainvalid_ds))
        indices = np.random.default_rng(0).permutation(len(trainvalid_ds))
        val_indices = indices[:valid_len].tolist()
        train_indices = indices[valid_len:].tolist()

        trainvalid_ds_ = cast(Dataset[Any], trainvalid_ds)
        self.train_ds = Subset(trainvalid_ds_, train_indices)
        self.valid_ds = Subset(trainvalid_ds_, val_indices)
        self.test_ds = cast(Dataset[Any], test_ds)

        self.info = {
            "num_classes": trainvalid_ds.features["label"].num_classes,
            "train_len": len(self.train_ds),
            "valid_len": len(self.valid_ds),
            "test_len": len(test_ds),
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
        )

    def val_dataloader(self, workers_override=None):
        num_workers = workers_override if workers_override is not None else self.args.workers
        return DataLoader(
            self.valid_ds,
            batch_size=self.data_config.dataloader.batch_size,
            num_workers=num_workers,
            persistent_workers=num_workers > 0,
        )

    def test_dataloader(self, workers_override=None):
        num_workers = workers_override if workers_override is not None else self.args.workers
        return DataLoader(
            self.test_ds,
            batch_size=self.data_config.dataloader.batch_size,
            num_workers=num_workers,
            persistent_workers=num_workers > 0,
        )
