import numpy as np
from torch.utils.data import Dataset, Subset

from dsets.dset_utils import LabeledDataset
from dsets.pos_neg_loader import PosNeg


def _source_labels(dataset: LabeledDataset) -> list[int]:
    """Labels of every item in ``dataset``, read without loading images when possible.

    Handles a torchvision dataset with ``targets`` and a ``Subset`` of one. Anything
    else (e.g. an in-memory wrapper) falls back to indexing each item.
    """
    if isinstance(dataset, Subset):
        targets = getattr(dataset.dataset, "targets", None)
        if targets is not None:
            return [int(targets[index]) for index in dataset.indices]
    targets = getattr(dataset, "targets", None)
    if targets is not None:
        return [int(label) for label in targets]
    return [int(dataset[index][1]) for index in range(len(dataset))]


class NWayDataset(Dataset):
    """Filter a dataset to N classes and remap their labels to 0..N-1.

    Labels follow the order of ``indexes``: ``indexes[k]`` becomes label ``k``.
    Segment options work as in ``PosNegDataset``: each class is split into
    ``num_segments`` parts and only the selected parts are kept.
    """

    def __init__(
        self,
        dataset: LabeledDataset,
        indexes: tuple[int, ...] | list[int],
        *,
        segment_index: int = 0,
        num_segments: int = 1,
        segment_indexes: tuple[int, ...] | list[int] | None = None,
    ):
        self.dataset = dataset
        self.indexes = tuple(int(index) for index in indexes)

        if len(self.indexes) < 2:
            raise ValueError(f"indexes must contain at least two classes, got {self.indexes}")
        if len(set(self.indexes)) != len(self.indexes):
            raise ValueError(f"indexes must not contain duplicates, got {self.indexes}")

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
        self.classes = [source_classes[index] for index in self.indexes]

        # Group source positions by class, then segment each class separately so
        # every selected segment keeps the same class balance.
        class_indices: dict[int, list[int]] = {index: [] for index in self.indexes}
        for source_index, label in enumerate(_source_labels(dataset)):
            if label in class_indices:
                class_indices[label].append(source_index)

        self._indices: list[int] = []
        self._labels: list[int] = []
        for class_position, source_class in enumerate(self.indexes):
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


class NWay(PosNeg):
    """Data module for N-way classification over a subset of another dataset's classes.

    Config keys mirror ``PosNeg``: ``n_way_indexes`` (list of N class indexes) and
    ``n_way_name`` (source dataset). Reports ``num_classes = N``, so use a
    multi-class loss such as ``CrossEntropyLoss``. Dataloaders are inherited.
    """

    def setup(self, stage=None, verbose=True):
        if self.setup_done:
            return

        indexes = tuple(int(index) for index in self.data_config.n_way_indexes)
        if len(indexes) < 2 or len(set(indexes)) != len(indexes):
            raise ValueError(f"n_way_indexes must contain at least two distinct class indexes, got {indexes}")

        # Import lazily to avoid a circular import while dsets exposes this module.
        import dsets

        source_name = self.data_config.n_way_name
        try:
            source_type = getattr(dsets, source_name)
        except AttributeError as exc:
            raise ValueError(f"Unknown source dataset: {source_name}") from exc

        source = source_type(self.args, self.data_config)
        source.setup(stage=stage, verbose=verbose)

        if any(index < 0 or index >= len(source.train_ds.classes) for index in indexes):
            raise ValueError(f"n_way_indexes {indexes} are outside the source dataset's class range")

        num_segments = int(getattr(self.data_config, "num_segments", 1))
        segment_indexes = getattr(self.data_config, "segment_indexes", None)
        if segment_indexes is not None:
            segment_indexes = [int(index) for index in segment_indexes]

        self.train_ds = NWayDataset(
            source.train_ds,
            indexes,
            num_segments=num_segments,
            segment_index=int(getattr(self.data_config, "segment_index", 0)),
            segment_indexes=segment_indexes,
        )
        self.valid_ds = NWayDataset(source.valid_ds, indexes)
        self.test_ds = NWayDataset(source.test_ds, indexes)
        self.info = {
            "num_classes": len(indexes),
            "train_len": len(self.train_ds),
            "valid_len": len(self.valid_ds),
            "test_len": len(self.test_ds),
        }
        self.setup_done = True
