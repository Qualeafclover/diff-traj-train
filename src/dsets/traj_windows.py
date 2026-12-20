"""Windows of recorded weight trajectories for training forecasters.

Each sample is one run cut at one snapshot ("cutoff"). A past selector picks the
snapshots the model sees (ending at the cutoff) and a future selector picks its
targets; both come from ``trajs.selectors``, so evaluation can cut the same
windows. Method-specific representations (per-weight sequences, layer tokens,
...) are built from these raw windows by the method, not here.

Config (``dataset`` section of a training config):

    dataset:
      type: TrajWindows
      train_experiment: gen-mini-train-traj   # runs/<name>
      val_experiment: gen-mini-valid-traj
      past:                       # snapshots up to and including the cutoff
        type: Recent              # last k, spacing steps apart (null = every stored snapshot)
        params: {k: 10, spacing: 20}
        # type: Proportional      # Introspection: steps 0, 0.4t, 0.7t, t
        # params: {fractions: [0, 0.4, 0.7, 1.0]}
      future:                     # targets after the cutoff
        type: Horizons            # fixed offsets in steps
        params: {horizons: [20, 40, 100, 200, 400, 800]}
        # type: Ratios            # Introspection: step 2t
        # params: {ratios: [2.0]}
      cutoff_range: [200, 1200]   # cutoff steps allowed, inclusive; null = any
      cutoff_every: null          # training cutoffs every n steps from the first usable one; null = every snapshot
      val_cutoff_every: 80        # validation cutoffs: a fixed grid from the first usable one
      samples_per_epoch: 20000    # random (run, cutoff) windows per epoch; null = all of them
      dataloader:
        batch_size: 32
        shuffle_seed: null

Trajectories are loaded at full resolution (every stored snapshot); spacing is
the past selector's business.
"""
import logging

import numpy as np
import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader, Dataset, RandomSampler

from dsets.dset_utils import resolve_shuffle_seed
from trajs import (
    FutureSelector,
    PastSelector,
    TrajectoryGroup,
    build_selector,
    load_experiment,
)
from utils.get_root import get_project_root

logger = logging.getLogger(__name__)


class TrajWindowDataset(Dataset):
    """Windows of one trajectory group at the given cutoffs.

    A sample is a dict:
        past          [K, P]  snapshots chosen by the past selector, oldest first; the last is the cutoff
        past_steps    [K]
        future        [T, P]  snapshots chosen by the future selector (zeros where the run has none)
        future_steps  [T]
        future_mask   [T]     True where that target exists in the run
        horizons      [T]     future_steps - cutoff_step
        run           index into ``group.names``
        cutoff_step
    """

    def __init__(
        self,
        group: TrajectoryGroup,
        past: PastSelector,
        future: FutureSelector,
        cutoff_range: tuple[int | None, int | None] = (None, None),
        cutoff_every: int | None = None,
    ):
        self.group = group
        # Read-only array; DataLoader workers share it copy-on-write.
        self.trajectories = group.trajectories
        self.steps = np.asarray(group.steps, dtype=np.int64)
        self.past = past
        self.future = future

        # Per snapshot: which past and future snapshots a cutoff there uses.
        self.past_index = [past.indices(self.steps, i) for i in range(len(self.steps))]
        self.target_steps, self.target_index = zip(*(future.targets(self.steps, i) for i in range(len(self.steps))))

        low, high = cutoff_range
        usable = [
            i
            for i, step in enumerate(self.steps)
            if self.past_index[i] is not None
            and np.any(self.target_index[i] >= 0)
            and (low is None or step >= low)
            and (high is None or step <= high)
        ]
        if cutoff_every is not None and usable:
            first = int(self.steps[usable[0]])
            usable = [i for i in usable if (int(self.steps[i]) - first) % cutoff_every == 0]
        if not usable:
            raise ValueError(f"No usable cutoffs for {group.label} with past={past}, future={future}, range={cutoff_range}")
        self.cutoffs = usable
        self.windows = [(run, i) for run in range(len(group.names)) for i in usable]  # (run, cutoff snapshot index)

        never = [j for j in range(future.size) if not any(self.target_index[i][j] >= 0 for i in usable)]
        if never:
            raise ValueError(f"Targets {never} of {future} never match a stored snapshot at these cutoffs")

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        run, cutoff = self.windows[index]
        past_index = self.past_index[cutoff]
        targets = self.target_index[cutoff]
        target_steps = self.target_steps[cutoff]
        mask = targets >= 0
        future = np.zeros((len(targets), self.trajectories.shape[2]), dtype=np.float32)
        future[mask] = self.trajectories[run, targets[mask]]
        cutoff_step = int(self.steps[cutoff])
        return {
            # Fancy indexing copies, so these don't hold references into the shared array.
            "past": torch.from_numpy(self.trajectories[run, past_index]),
            "past_steps": torch.from_numpy(self.steps[past_index]),
            "future": torch.from_numpy(future),
            "future_steps": torch.from_numpy(target_steps.copy()),
            "future_mask": torch.from_numpy(mask),
            "horizons": torch.from_numpy(target_steps - cutoff_step),
            "run": run,
            "cutoff_step": cutoff_step,
        }


def _single_group(experiment: str) -> TrajectoryGroup:
    groups = load_experiment(get_project_root() / "runs" / experiment)
    if len(groups) != 1:
        labels = [group.label for group in groups]
        raise ValueError(f"{experiment} has {len(groups)} trajectory groups {labels}; TrajWindows needs exactly one")
    return groups[0]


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
        past = build_selector(config.past)
        future = build_selector(config.future)
        if not isinstance(past, PastSelector) or not isinstance(future, FutureSelector):
            raise ValueError(f"past must be a past selector and future a future selector, got {past} and {future}")
        cutoff_range = tuple(config.get("cutoff_range") or (None, None))
        if len(cutoff_range) != 2:
            raise ValueError(f"cutoff_range must be a 2-tuple, got {cutoff_range}")

        train_group = _single_group(config.train_experiment)
        val_group = _single_group(config.val_experiment)
        if train_group.layout.signature() != val_group.layout.signature():
            raise ValueError("Train and validation trajectories have different parameter layouts")

        self.train_ds = TrajWindowDataset(train_group, past, future, cutoff_range, config.get("cutoff_every"))
        self.valid_ds = TrajWindowDataset(val_group, past, future, cutoff_range, config.get("val_cutoff_every"))
        self.info = {
            "layout": train_group.layout,
            "param_size": train_group.layout.size,
            "past": past,
            "future": future,
            "past_size": past.size,
            "future_size": future.size,
            "snapshot_spacing": int(train_group.steps[1] - train_group.steps[0]),
            # Last recorded training step; models scale step features by it.
            "max_step": int(train_group.steps[-1]),
            "train_runs": len(train_group.names),
            "valid_runs": len(val_group.names),
            "train_len": len(self.train_ds),
            "valid_len": len(self.valid_ds),
        }
        if verbose:
            logger.info(
                f"TrajWindows: past={past}, future={future}; "
                f"{self.info['train_len']} train windows over {self.info['train_runs']} runs, "
                f"{self.info['valid_len']} validation windows over {self.info['valid_runs']} runs, "
                f"{self.info['param_size']} parameters"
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
