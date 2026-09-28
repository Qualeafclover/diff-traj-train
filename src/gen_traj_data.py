import argparse
import re
from pathlib import Path

import torch

from utils.get_root import get_project_root

WEIGHT_KEY = "model.head.weight"
BIAS_KEY = "model.head.bias"
STEP_PATTERN = re.compile(r"layers-step=(\d+)\.pt$")


def _step_from_path(path: Path) -> int:
    match = STEP_PATTERN.fullmatch(path.name)
    if match is None:
        raise ValueError(f"Unexpected stored-layer filename: {path.name}")
    return int(match.group(1))


def _load_run(run_dir: Path):
    stored_layers_dir = run_dir / "stored_layers"
    layer_paths = sorted(
        stored_layers_dir.glob("layers-step=*.pt"),
        key=_step_from_path,
    )
    if not layer_paths:
        return None

    trajectory = []
    steps = []
    for layer_path in layer_paths:
        snapshot = torch.load(layer_path, map_location="cpu", weights_only=True)
        layers = snapshot["layers"]
        if WEIGHT_KEY not in layers or BIAS_KEY not in layers:
            raise KeyError(
                f"{layer_path} must contain {WEIGHT_KEY!r} and {BIAS_KEY!r}"
            )

        # Keep this selection intentionally explicit to match the extraction notebook.
        trajectory.append(
            torch.cat([
                layers[WEIGHT_KEY].reshape(-1),
                layers[BIAS_KEY].reshape(-1),
            ]).float()
        )
        steps.append(int(snapshot.get("step", _step_from_path(layer_path))))

    return torch.stack(trajectory), torch.tensor(steps, dtype=torch.long)


def build_trajectory_bundle(
    runs_dir: Path,
    done_dir: Path | None = None,
    include_incomplete: bool = False,
):
    run_dirs = sorted(path for path in runs_dir.iterdir() if path.is_dir())
    trajectories = {}
    step_sequences = {}

    for run_dir in run_dirs:
        if not include_incomplete and done_dir is not None:
            donefile = done_dir / f"{run_dir.name}.done"
            if not donefile.exists():
                print(f"Skipping incomplete run {run_dir.name}")
                continue

        run_data = _load_run(run_dir)
        if run_data is None:
            print(f"Skipping {run_dir.name}: no stored layers found")
            continue

        trajectory, steps = run_data
        trajectories[run_dir.name] = trajectory
        step_sequences[run_dir.name] = steps

    if not trajectories:
        raise ValueError(f"No usable trajectories found in {runs_dir}")

    run_names = list(trajectories)
    first_name = run_names[0]
    first_steps = step_sequences[first_name]
    for run_name in run_names[1:]:
        if not torch.equal(step_sequences[run_name], first_steps):
            raise ValueError(
                "All runs must have the same stored steps; "
                f"{run_name} does not match {first_name}"
            )

    trajectory_tensor = torch.stack([trajectories[name] for name in run_names])
    feature_names = [
        f"{WEIGHT_KEY}[{index}]"
        for index in range(trajectories[first_name].shape[1] - 1)
    ] + [f"{BIAS_KEY}[0]"]

    return {
        "trajectories": trajectory_tensor,
        "run_names": run_names,
        "steps": first_steps,
        "feature_names": feature_names,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Build a trajectory-prediction dataset from stored layer snapshots."
    )
    parser.add_argument("--exp-name", required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--include-incomplete",
        action="store_true",
        help="Include runs without an experiment done marker.",
    )
    args = parser.parse_args()

    project_root = get_project_root()
    runs_dir = project_root / "runs" / args.exp_name
    done_dir = project_root / "exp" / args.exp_name / "done"
    output_path = args.output or (runs_dir / "trajectory_dataset.pt")
    if not output_path.is_absolute():
        output_path = project_root / output_path

    if not runs_dir.is_dir():
        parser.error(f"Runs directory does not exist: {runs_dir}")

    bundle = build_trajectory_bundle(
        runs_dir,
        done_dir=done_dir,
        include_incomplete=args.include_incomplete,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bundle, output_path)

    trajectories = bundle["trajectories"]
    print(
        f"Saved {len(bundle['run_names'])} trajectories with shape "
        f"{tuple(trajectories.shape)} to {output_path}"
    )


if __name__ == "__main__":
    main()
