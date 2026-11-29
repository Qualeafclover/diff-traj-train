import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import yaml

logger = logging.getLogger(__name__)

STEP_PATTERN = re.compile(r"layers-step=(\d+)\.pt$")


@dataclass
class ParamLayout:
    """Where each stored parameter lives in a flattened parameter vector."""

    keys: list[str]
    shapes: dict[str, tuple[int, ...]]
    offsets: dict[str, tuple[int, int]] = field(init=False)

    def __post_init__(self):
        self.offsets = {}
        start = 0
        for key in self.keys:
            size = int(np.prod(self.shapes[key]))
            self.offsets[key] = (start, start + size)
            start += size

    @property
    def size(self) -> int:
        return self.offsets[self.keys[-1]][1]

    @property
    def layer_prefixes(self) -> list[str]:
        """Module prefixes in forward order: "model.head" for a linear head, "model.head.0", "model.head.2", ... for an MLP."""
        prefixes = {key.rsplit(".", 1)[0] for key in self.keys}
        return sorted(prefixes, key=lambda prefix: int(prefix.rsplit(".", 1)[1]) if prefix.rsplit(".", 1)[1].isdigit() else 0)

    def unflatten(self, flat, key: str):
        """Slice ``key`` out of flat parameters [..., size] and reshape it to [..., *shape]."""
        start, end = self.offsets[key]
        return flat[..., start:end].reshape(*flat.shape[:-1], *self.shapes[key])

    def signature(self) -> tuple:
        return tuple((key, self.shapes[key]) for key in self.keys)


@dataclass
class TrajectoryGroup:
    """Runs that share a parameter layout and snapshot steps, stacked into one array."""

    label: str
    names: list[str]
    configs: list[dict]
    steps: np.ndarray  # [snapshots]
    trajectories: np.ndarray  # [runs, snapshots, parameters], float32
    layout: ParamLayout

    @property
    def classes(self) -> list[tuple[int, ...]]:
        """Each run's source classes, in label order (PosNeg pairs or NWay subsets)."""
        result = []
        for config in self.configs:
            dataset = config["dataset"]
            result.append(tuple(int(index) for index in dataset.get("n_way_indexes") or dataset["pos_neg_indexes"]))
        return result

    @property
    def model_params(self) -> dict:
        return self.configs[0]["task"]["model"]["params"]


def head_label(config: dict) -> str:
    hidden = config["task"]["model"]["params"].get("head_hidden")
    return "linear" if not hidden else "mlp" + "x".join(str(width) for width in hidden)


CACHE_NAME = "trajectories-cache.pt"


def _find_runs(run_root: Path) -> dict[str, list[tuple[int, Path]]]:
    """Run name -> sorted (step, snapshot path) for every run with a config and snapshots."""
    runs = {}
    for run_dir in sorted(path for path in run_root.iterdir() if path.is_dir()):
        checkpoints = sorted(
            (int(match.group(1)), path)
            for path in (run_dir / "stored_layers").glob("layers-step=*.pt")
            if (match := STEP_PATTERN.match(path.name))
        )
        if not (run_dir / "train_config.yaml").exists() or not checkpoints:
            logger.warning(f"Skipping {run_dir.name}: missing train_config.yaml or snapshots")
            continue
        runs[run_dir.name] = checkpoints
    return runs


def _load_run(run_dir: Path, checkpoints: list[tuple[int, Path]]) -> dict:
    snapshots = [torch.load(path, map_location="cpu", weights_only=False)["layers"] for _, path in checkpoints]
    keys = sorted(snapshots[0])
    layout = ParamLayout(keys, {key: tuple(snapshots[0][key].shape) for key in keys})
    trajectory = np.stack([torch.cat([s[key].reshape(-1) for key in keys]).numpy() for s in snapshots])
    return {
        "name": run_dir.name,
        "config": yaml.safe_load((run_dir / "train_config.yaml").read_text()),
        "steps": tuple(step for step, _ in checkpoints),
        "layout": layout,
        "trajectory": trajectory.astype(np.float32),
    }


def _load_runs(run_root: Path, cache: bool) -> list[dict]:
    """Load all runs, from a packed cache in ``run_root`` when it matches the runs on disk.

    The cache is keyed on run names and their snapshot steps, so adding runs or
    snapshots rebuilds it; rewriting a snapshot file in place does not.
    """
    runs = _find_runs(run_root)
    fingerprint = [(name, [step for step, _ in checkpoints]) for name, checkpoints in runs.items()]
    cache_path = run_root / CACHE_NAME
    if cache and cache_path.exists():
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        if cached["fingerprint"] == fingerprint:
            logger.info(f"Loaded {len(cached['runs'])} runs from {cache_path}")
            return cached["runs"]
        logger.info(f"Runs changed since {cache_path} was written; rebuilding it")

    loaded = [_load_run(run_root / name, checkpoints) for name, checkpoints in runs.items()]
    if cache:
        torch.save({"fingerprint": fingerprint, "runs": loaded}, cache_path)
        logger.info(f"Wrote {cache_path}")
    return loaded


def load_experiment(run_root: str | Path, snapshot_stride: int = 1, cache: bool = True) -> list[TrajectoryGroup]:
    """Load every run under ``run_root`` and group runs with identical layout and steps.

    ``snapshot_stride`` keeps every n-th stored snapshot. With ``cache``, all runs
    are packed into ``run_root/trajectories-cache.pt`` on first load.
    """
    run_root = Path(run_root)
    if not run_root.is_dir():
        raise FileNotFoundError(f"No experiment directory at {run_root}")

    loaded = _load_runs(run_root, cache)

    groups: dict[tuple, list[dict]] = {}
    for run in loaded:
        groups.setdefault((head_label(run["config"]), run["layout"].signature(), run["steps"]), []).append(run)

    label_counts: dict[str, int] = {}
    for label, _, _ in groups:
        label_counts[label] = label_counts.get(label, 0) + 1

    result = []
    for index, ((label, _, steps), runs) in enumerate(groups.items()):
        # Groups sharing a head label (different steps or shapes) get a numeric suffix.
        if label_counts[label] > 1:
            label = f"{label}-{index}"
        result.append(
            TrajectoryGroup(
                label=label,
                names=[run["name"] for run in runs],
                configs=[run["config"] for run in runs],
                steps=np.array(steps)[::snapshot_stride],
                trajectories=np.stack([run["trajectory"] for run in runs])[:, ::snapshot_stride],
                layout=runs[0]["layout"],
            )
        )
        logger.info(
            f"Group {label}: {len(runs)} runs, {runs[0]['layout'].size} parameters, "
            f"{len(result[-1].steps)} snapshots (steps {result[-1].steps[0]}-{result[-1].steps[-1]})"
        )
    return result
