import numpy as np
import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader, Dataset

from dsets.dset_utils import (
    LabeledDataset,
    image_classification_collate_fn,
    resolve_shuffle_seed,
)


def gen_pos_neg_ds(
    dataset: LabeledDataset,
    idx1: int,
    idx2: int,
    *,
    segment_index: int = 0,
    num_segments: int = 1,
    segment_indexes: tuple[int, ...] | list[int] | None = None,
) -> Dataset:
    """Create a binary dataset from one or more deterministic segments."""
    return PosNegDataset(
        dataset,
        (idx1, idx2),
        segment_index=segment_index,
        num_segments=num_segments,
        segment_indexes=segment_indexes,
    )


class PosNegDataset(Dataset):
    """Filter a dataset to two classes and remap their labels to 0 and 1."""

    def __init__(
        self,
        dataset: LabeledDataset,
        indexes: tuple[int, int],
        *,
        segment_index: int = 0,
        num_segments: int = 1,
        segment_indexes: tuple[int, ...] | list[int] | None = None,
    ):
        self.dataset = dataset
        self.indexes = indexes

        if num_segments < 1:
            raise ValueError(f"num_segments must be positive, got {num_segments}")
        if segment_indexes is not None and segment_index != 0:
            raise ValueError("Specify either segment_index or segment_indexes, not both")
        if segment_indexes is None:
            segment_indexes = [segment_index]
        else:
            segment_indexes = [int(index) for index in segment_indexes]
        if not segment_indexes:
            raise ValueError("segment_indexes must contain at least one segment")
        if len(set(segment_indexes)) != len(segment_indexes):
            raise ValueError("segment_indexes must not contain duplicates")
        if any(index < 0 or index >= num_segments for index in segment_indexes):
            raise ValueError(
                f"segment_indexes must contain values in [0, {num_segments}), "
                f"got {segment_indexes}"
            )
        self.segment_indexes = tuple(segment_indexes)
        self.segment_index = self.segment_indexes[0]
        self.num_segments = num_segments

        source_classes = dataset.classes
        self.classes = [source_classes[indexes[0]], source_classes[indexes[1]]]
        self._indices = []
        self._labels = []

        # Segment each class separately so every selected segment preserves the
        # same positive/negative structure. ``np.array_split`` also handles
        # class sizes that are not evenly divisible by ``num_segments``.
        class_indices = {indexes[0]: [], indexes[1]: []}
        for source_index in range(len(dataset)):
            _, label = dataset[source_index]
            label = int(label)
            if label == indexes[0]:
                class_indices[indexes[0]].append(source_index)
            elif label == indexes[1]:
                class_indices[indexes[1]].append(source_index)

        for class_position, source_class in enumerate(indexes):
            segments = np.array_split(class_indices[source_class], num_segments)
            selected_indices = [
                source_index
                for segment_index in self.segment_indexes
                for source_index in segments[segment_index].tolist()
            ]
            self._indices.extend(selected_indices)
            self._labels.extend([class_position] * len(selected_indices))

    @property
    def targets(self):
        return self._labels

    def __len__(self):
        return len(self._indices)

    def __getitem__(self, index):
        image, _ = self.dataset[self._indices[index]]
        return image, self._labels[index]


class PosNeg(pl.LightningDataModule):
    """Data module for binary classification over two classes of another dataset."""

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

        indexes = tuple(int(index) for index in self.data_config.pos_neg_indexes)
        if len(indexes) != 2 or indexes[0] == indexes[1]:
            raise ValueError("pos_neg_indexes must contain two distinct class indexes")

        # Import lazily to avoid a circular import while dsets exposes this module.
        import dsets

        source_name = self.data_config.pos_neg_name
        try:
            source_type = getattr(dsets, source_name)
        except AttributeError as exc:
            raise ValueError(f"Unknown source dataset: {source_name}") from exc

        source = source_type(self.args, self.data_config)
        source.setup(stage=stage, verbose=verbose)

        if any(index < 0 or index >= len(source.train_ds.classes) for index in indexes):
            raise ValueError(
                f"pos_neg_indexes {indexes} are outside the source dataset's class range"
            )

        num_segments = int(getattr(self.data_config, "num_segments", 1))
        segment_indexes = getattr(self.data_config, "segment_indexes", None)
        if segment_indexes is not None:
            segment_indexes = [int(index) for index in segment_indexes]

        self.train_ds = PosNegDataset(
            source.train_ds,
            indexes,
            num_segments=num_segments,
            segment_index=int(getattr(self.data_config, "segment_index", 0)),
            segment_indexes=segment_indexes,
        )
        self.valid_ds = PosNegDataset(source.valid_ds, indexes)
        self.test_ds = PosNegDataset(source.test_ds, indexes)
        self.info = {
            "num_classes": 1,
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
