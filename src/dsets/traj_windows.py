"""Windows of recorded weight trajectories for training forecasters.

Each sample is one run cut at one snapshot ("cutoff"): the last ``history``
snapshots up to the cutoff, and the snapshots ``horizons`` steps after it.
Method-specific representations (per-weight sequences, layer tokens, ...) are
built from these raw windows by the method, not here.

Config (``dataset`` section of a training config):

    dataset:
      type: TrajWindows
      train_experiment: gen-mini-train-traj   # runs/<name>
      val_experiment: gen-mini-valid-traj
      snapshot_stride: 2          # keep every 2nd stored snapshot (10 -> 20 steps apart)
      history: 10                 # snapshots up to and including the cutoff
      horizons: [20, 40, 100, 200, 400, 800]   # steps after the cutoff
      cutoff_range: [200, 1200]   # cutoff steps allowed, inclusive; null = any
      val_cutoff_every: 80        # validation cutoffs: a fixed grid from the first allowed cutoff
      samples_per_epoch: 20000    # random (run, cutoff) windows per epoch; null = all of them
      dataloader:
        batch_size: 32
        shuffle_seed: null
"""
import logging

import numpy as np
import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader, Dataset, RandomSampler

from dsets.dset_utils import resolve_shuffle_seed
from trajs import TrajectoryGroup, load_experiment
from utils.get_root import get_project_root

logger = logging.getLogger(__name__)


class TrajWindowDataset(Dataset):
    """All (run, cutoff) windows of one trajectory group.

    A sample is a dict of tensors:
        past          [history, P]  snapshots up to and including the cutoff
        past_steps    [history]
        future        [T, P]        snapshots at cutoff + horizon (zeros where past the end)
        future_steps  [T]
        future_mask   [T]           True where that horizon exists in the run
        horizons      [T]
        run           index into ``group.names``
        cutoff_step
    """

    def __init__(self, group: TrajectoryGroup, history: int, horizons: list[int], cutoffs: list[tuple[int, int]]):
        self.group = group
        # Read-only array; DataLoader workers share it copy-on-write.
        self.trajectories = group.trajectories
        self.steps = np.asarray(group.steps, dtype=np.int64)
        self.history = history
        self.horizons = np.asarray(horizons, dtype=np.int64)
        self.windows = cutoffs  # (run index, cutoff snapshot index)

        step_index = {int(step): i for i, step in enumerate(self.steps)}
        # For each snapshot, the snapshot index of every horizon (-1 if past the end).
        self.target_index = np.array(
            [[step_index.get(int(step) + int(h), -1) for h in self.horizons] for step in self.steps], dtype=np.int64
        )

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        run, cutoff = self.windows[index]
        targets = self.target_index[cutoff]
        mask = targets >= 0
        future = np.zeros((len(targets), self.trajectories.shape[2]), dtype=np.float32)
        future[mask] = self.trajectories[run, targets[mask]]
        return {
            "past": torch.from_numpy(self.trajectories[run, cutoff - self.history + 1 : cutoff + 1].copy()),
            "past_steps": torch.from_numpy(self.steps[cutoff - self.history + 1 : cutoff + 1].copy()),
            "future": torch.from_numpy(future),
            "future_steps": torch.from_numpy(self.steps[cutoff] + self.horizons),
            "future_mask": torch.from_numpy(mask),
            "horizons": torch.from_numpy(self.horizons.copy()),
            "run": run,
            "cutoff_step": int(self.steps[cutoff]),
        }


def _single_group(experiment: str, snapshot_stride: int) -> TrajectoryGroup:
    groups = load_experiment(get_project_root() / "runs" / experiment, snapshot_stride=snapshot_stride)
    if len(groups) != 1:
        labels = [group.label for group in groups]
        raise ValueError(f"{experiment} has {len(groups)} trajectory groups {labels}; TrajWindows needs exactly one")
    return groups[0]


def _cutoffs(
    group: TrajectoryGroup,
    history: int,
    horizons: list[int],
    cutoff_range: tuple[int | None, int | None],
    every: int | None,
) -> list[tuple[int, int]]:
    """(run, snapshot index) pairs with full history and at least one horizon inside the run."""
    steps = group.steps
    low, high = cutoff_range
    candidates = [
        i
        for i, step in enumerate(steps)
        if i >= history - 1
        and (low is None or step >= low)
        and (high is None or step <= high)
        and step + min(horizons) <= steps[-1]
    ]
    if every is not None and candidates:
        first = int(steps[candidates[0]])
        candidates = [i for i in candidates if (int(steps[i]) - first) % every == 0]
    if not candidates:
        raise ValueError(f"No cutoffs for {group.label}: check history, horizons and cutoff_range")
    return [(run, i) for run in range(len(group.names)) for i in candidates]


class TrajWindows(pl.LightningDataModule):
    """Train on windows of one experiment's trajectories and validate on another's."""

    def __init__(self, args, data_config):
        super().__init__()
        self.args = args
        self.data_config = data_config
        self.shuffle_seed = resolve_shuffle_seed(self.data_config.dataloader.shuffle_seed)
        self.setup_done = False

    def setup(self, stage=None, verbose=True):
        if self.setup_done:
            return
        config = self.data_config
        stride = int(config.get("snapshot_stride", 1))
        history = int(config.history)
        horizons = sorted(int(h) for h in config.horizons)
        cutoff_range = tuple(config.get("cutoff_range") or (None, None))
        if history < 1 or not horizons or horizons[0] <= 0:
            raise ValueError("history must be >= 1 and horizons positive")

        train_group = _single_group(config.train_experiment, stride)
        val_group = _single_group(config.val_experiment, stride)
        if train_group.layout.signature() != val_group.layout.signature():
            raise ValueError("Train and validation trajectories have different parameter layouts")
        spacing = int(train_group.steps[1] - train_group.steps[0])
        if any(h % spacing for h in horizons):
            raise ValueError(f"Horizons {horizons} must be multiples of the snapshot spacing {spacing}")

        self.train_ds = TrajWindowDataset(
            train_group, history, horizons, _cutoffs(train_group, history, horizons, cutoff_range, None)
        )
        self.valid_ds = TrajWindowDataset(
            val_group, history, horizons,
            _cutoffs(val_group, history, horizons, cutoff_range, config.get("val_cutoff_every")),
        )
        self.info = {
            "layout": train_group.layout,
            "param_size": train_group.layout.size,
            "history": history,
            "horizons": horizons,
            "snapshot_spacing": spacing,
            "train_runs": len(train_group.names),
            "valid_runs": len(val_group.names),
            "train_len": len(self.train_ds),
            "valid_len": len(self.valid_ds),
        }
        if verbose:
            logger.info(
                f"TrajWindows: {self.info['train_len']} train windows over {self.info['train_runs']} runs, "
                f"{self.info['valid_len']} validation windows over {self.info['valid_runs']} runs, "
                f"{self.info['param_size']} parameters, snapshots {spacing} steps apart"
            )
        self.setup_done = True

    def _loader(self, dataset, sampler=None, workers_override=None):
        num_workers = workers_override if workers_override is not None else self.args.workers
        return DataLoader(
            dataset,
            batch_size=self.data_config.dataloader.batch_size,
            sampler=sampler,
            num_workers=num_workers,
            persistent_workers=num_workers > 0,
        )

    def train_dataloader(self, workers_override=None):
        samples = self.data_config.get("samples_per_epoch")
        sampler = RandomSampler(
            self.train_ds,
            num_samples=None if samples is None else min(int(samples), len(self.train_ds)),
            generator=torch.Generator().manual_seed(self.shuffle_seed),
        )
        return self._loader(self.train_ds, sampler, workers_override)

    def val_dataloader(self, workers_override=None):
        return self._loader(self.valid_ds, workers_override=workers_override)

    def test_dataloader(self, workers_override=None):
        # Train/val only: final scoring goes through eval_forecast.py.
        return None
