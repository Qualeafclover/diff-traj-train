import logging
from pathlib import Path

import pytorch_lightning as pl
import torch
import torchvision
from torch.utils.data import DataLoader, Dataset

import trans
from dsets.dset_utils import resolve_shuffle_seed
from utils.get_root import get_project_root

logger = logging.getLogger(__name__)


class AdjacentTrajectoryDataset(Dataset):
    """Pairs adjacent snapshots from a batch of weight trajectories."""

    def __init__(self, trajectories: torch.Tensor, steps: torch.Tensor, transform=None):
        if trajectories.ndim != 3:
            raise ValueError(
                "trajectories must have shape [num_runs, num_steps, num_features], "
                f"got {tuple(trajectories.shape)}"
            )
        if steps.ndim != 1 or steps.shape[0] != trajectories.shape[1]:
            raise ValueError(
                "steps must have shape [num_steps], matching trajectories; "
                f"got {tuple(steps.shape)} for {trajectories.shape[1]} steps"
            )
        if trajectories.shape[1] < 2:
            raise ValueError("Each trajectory must contain at least two snapshots")

        self.trajectories = trajectories.float().contiguous()
        self.steps = steps.long().contiguous()
        self.transform = transform
        self.num_runs, self.num_steps, self.num_features = self.trajectories.shape

    def __len__(self):
        return self.num_runs * (self.num_steps - 1)

    def __getitem__(self, index):
        run_index = index // (self.num_steps - 1)
        step_index = index % (self.num_steps - 1)
        current = self.trajectories[run_index, step_index]
        next_ = self.trajectories[run_index, step_index + 1]
        if self.transform is not None:
            current = self.transform(current)
            next_ = self.transform(next_)

        return {
            "current": current,
            "next": next_,
            "step": self.steps[step_index],
            "next_step": self.steps[step_index + 1],
        }


class FullTrajectoryDataset(Dataset):
    """Return complete trajectories instead of adjacent snapshot pairs."""

    def __init__(self, trajectories: torch.Tensor, steps: torch.Tensor, run_names: list[str], transform=None):
        self.trajectories = trajectories.float().contiguous()
        self.steps = steps.long().contiguous()
        self.run_names = run_names
        self.transform = transform
        self.num_runs, self.num_steps, self.num_features = self.trajectories.shape

    def __len__(self):
        return self.num_runs

    def __getitem__(self, index):
        trajectory = self.trajectories[index]
        if self.transform is not None:
            trajectory = torch.stack([self.transform(snapshot) for snapshot in trajectory])
        return {
            "trajectory": trajectory,
            "steps": self.steps,
            "run_name": self.run_names[index],
        }


def _resolve_path(path_value) -> Path:
    path = Path(str(path_value)).expanduser()
    if not path.is_absolute():
        path = get_project_root() / path
    return path.resolve()


def _load_trajectory_file(path: Path) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    if not path.exists():
        raise FileNotFoundError(f"Trajectory dataset does not exist: {path}")

    payload = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(payload, dict) and "trajectories" in payload:
        trajectories = payload["trajectories"]
        steps = payload.get("steps", torch.arange(trajectories.shape[1]))
        run_names = payload.get(
            "run_names",
            [str(index) for index in range(trajectories.shape[0])],
        )
    elif isinstance(payload, dict):
        # Compatibility with the notebook's original trajectory_dict.pt format.
        run_names = list(payload)
        trajectories = torch.stack([payload[name] for name in run_names])
        steps = torch.arange(trajectories.shape[1])
    else:
        raise TypeError(f"Unsupported trajectory dataset format in {path}")

    trajectories = torch.as_tensor(trajectories, dtype=torch.float32)
    steps = torch.as_tensor(steps, dtype=torch.long)
    if trajectories.ndim != 3:
        raise ValueError(
            f"Expected trajectories with 3 dimensions in {path}, got {trajectories.shape}"
        )
    if steps.shape != (trajectories.shape[1],):
        raise ValueError(
            f"Expected {trajectories.shape[1]} steps in {path}, got {steps.shape}"
        )
    return trajectories, steps, run_names


class TrajectoryDataset(pl.LightningDataModule):
    """Lightning data module for adjacent weight-trajectory snapshots."""

    def __init__(self, args, data_config):
        super().__init__()
        self.args = args
        self.data_config = data_config
        self.shuffle_seed = resolve_shuffle_seed(self.data_config.dataloader.shuffle_seed)
        self.setup_done = False

    @staticmethod
    def _build_transform(transform_configs):
        return torchvision.transforms.Compose([
            getattr(trans, transform_cfg["type"])(
                transform_cfg["name"],
                **transform_cfg["params"],
            )
            for transform_cfg in transform_configs
        ])

    @staticmethod
    def _build_split(path_value, transform):
        trajectories, steps, run_names = _load_trajectory_file(_resolve_path(path_value))
        dataset = AdjacentTrajectoryDataset(trajectories, steps, transform=transform)
        dataset.run_names = run_names
        dataset.feature_dim = trajectories.shape[-1]
        return dataset

    @staticmethod
    def _build_full_split(path_value, transform):
        trajectories, steps, run_names = _load_trajectory_file(_resolve_path(path_value))
        return FullTrajectoryDataset(trajectories, steps, run_names, transform=transform)

    def setup(self, stage=None, verbose=True):
        if self.setup_done:
            return

        self.train_compose_fn = self._build_transform(self.data_config.transforms.train)
        self.valid_compose_fn = self._build_transform(self.data_config.transforms.validation)

        params = self.data_config.params
        self.train_ds = self._build_split(params.train_path, self.train_compose_fn)
        self.valid_ds = self._build_split(params.valid_path, self.valid_compose_fn)
        test_path = getattr(params, "test_path", params.valid_path)
        self.test_ds = self._build_full_split(test_path, self.valid_compose_fn)

        if self.train_ds.feature_dim != self.valid_ds.feature_dim:
            raise ValueError("Train and validation trajectories have different feature dimensions")
        if self.train_ds.steps.shape != self.valid_ds.steps.shape or not torch.equal(
            self.train_ds.steps, self.valid_ds.steps
        ):
            raise ValueError("Train and validation trajectories have different step schedules")
        if self.test_ds.steps.shape != self.train_ds.steps.shape or not torch.equal(
            self.test_ds.steps, self.train_ds.steps
        ):
            raise ValueError("Test trajectories have a different step schedule")

        self.info = {
            "num_features": self.train_ds.feature_dim,
            "trajectory_len": self.train_ds.num_steps,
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
