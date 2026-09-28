import argparse
import csv
import json
import re
from pathlib import Path
from types import SimpleNamespace

import torch
from omegaconf import OmegaConf

import dsets
import tasks
from utils.get_root import get_project_root

STEP_PATTERN = re.compile(r"layers-step=(\d+)\.pt$")
WEIGHT_KEY = "model.head.weight"
BIAS_KEY = "model.head.bias"


def _resolve_dir(path_value: str) -> Path:
    path = Path(path_value).expanduser()
    if not path.is_absolute():
        path = get_project_root() / path
    path = path.resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"Run directory does not exist: {path}")
    return path


def _find_checkpoint(run_dir: Path) -> Path:
    checkpoints = list((run_dir / "checkpoints").glob("*.ckpt"))
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoint found in {run_dir / 'checkpoints'}")

    def sort_key(path):
        match = re.search(r"step=(\d+)", path.name)
        step = int(match.group(1)) if match else -1
        return step, path.stat().st_mtime

    return max(checkpoints, key=sort_key)


def _args_for_run(run_dir: Path):
    args_path = run_dir / "train_args.json"
    saved_args = json.loads(args_path.read_text()) if args_path.exists() else {}
    return SimpleNamespace(
        workers=0,
        ds_in_memory=False,
        runs_dir=str(run_dir.parent),
        run_name=run_dir.name,
        log_every_n_steps=saved_args.get("log_every_n_steps", 50),
    )


def _load_trajectory(run_dir: Path):
    layer_paths = sorted(
        (run_dir / "stored_layers").glob("layers-step=*.pt"),
        key=lambda path: int(STEP_PATTERN.fullmatch(path.name).group(1)),
    )
    if not layer_paths:
        raise FileNotFoundError(f"No stored layers found in {run_dir / 'stored_layers'}")

    vectors = []
    steps = []
    for path in layer_paths:
        snapshot = torch.load(path, map_location="cpu", weights_only=True)
        layers = snapshot["layers"]
        vectors.append(torch.cat([layers[WEIGHT_KEY].reshape(-1), layers[BIAS_KEY].reshape(-1)]))
        steps.append(int(snapshot.get("step", int(STEP_PATTERN.fullmatch(path.name).group(1)))))
    return torch.stack(vectors).float(), steps


def _load_task(run_dir: Path, task_type):
    config = OmegaConf.load(run_dir / "train_config.yaml")
    args = _args_for_run(run_dir)
    datamodule = getattr(dsets, config.dataset.type)(args, config.dataset)
    datamodule.setup()
    task = getattr(tasks, task_type).load_from_checkpoint(
        _find_checkpoint(run_dir),
        args=args,
        task_config=config.task,
        dataset_info=datamodule.info,
        verbose=False,
        map_location="cpu",
    )
    return task, datamodule


def _set_head(task, vector):
    weight_numel = task.model.head.weight.numel()
    bias_numel = task.model.head.bias.numel()
    if vector.numel() != weight_numel + bias_numel:
        raise ValueError(
            f"Trajectory has {vector.numel()} features, but classifier head has "
            f"{weight_numel + bias_numel} parameters"
        )
    with torch.no_grad():
        task.model.head.weight.copy_(vector[:weight_numel].reshape_as(task.model.head.weight))
        task.model.head.bias.copy_(vector[weight_numel:].reshape_as(task.model.head.bias))


@torch.inference_mode()
def _validation_loss(task, datamodule, device):
    total_loss = 0.0
    total_examples = 0
    for batch in datamodule.val_dataloader():
        batch = {
            key: value.to(device) if isinstance(value, torch.Tensor) else value
            for key, value in batch.items()
        }
        _, loss = task.get_pred_and_loss(batch)
        batch_size = batch["label"].shape[0]
        total_loss += float(loss.item()) * batch_size
        total_examples += batch_size
    return total_loss / total_examples


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(
        description="Compare actual and predicted classifier validation loss along a trajectory."
    )
    parser.add_argument("trajectory_model_run", help="Trajectory predictor run directory")
    parser.add_argument("source_trajectory_run", help="Classifier trajectory run directory")
    args = parser.parse_args()

    predictor_run = _resolve_dir(args.trajectory_model_run)
    source_run = _resolve_dir(args.source_trajectory_run)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    predictor, predictor_datamodule = _load_task(
        predictor_run,
        "TrajectoryPrediction",
    )
    classifier, classifier_datamodule = _load_task(
        source_run,
        "ImageClassification",
    )
    del predictor_datamodule
    predictor.to(device).eval()
    classifier.to(device).eval()

    actual_trajectory, steps = _load_trajectory(source_run)
    actual_trajectory = actual_trajectory.to(device)

    predicted_trajectory = [actual_trajectory[0]]
    current = actual_trajectory[0].unsqueeze(0)
    for _ in range(1, actual_trajectory.shape[0]):
        current = predictor(current)
        predicted_trajectory.append(current.squeeze(0))
    predicted_trajectory = torch.stack(predicted_trajectory)

    actual_losses = []
    predicted_losses = []
    for actual_vector, predicted_vector in zip(actual_trajectory, predicted_trajectory):
        _set_head(classifier, actual_vector)
        actual_losses.append(_validation_loss(classifier, classifier_datamodule, device))
        _set_head(classifier, predicted_vector)
        predicted_losses.append(_validation_loss(classifier, classifier_datamodule, device))

    output_path = predictor_run / f"trajectory_inference_{source_run.name}.csv"
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        fieldnames = [
            "step",
            "actual_validation_loss",
            "predicted_validation_loss",
            "loss_difference",
            "head_mse",
        ]
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for step, actual_loss, predicted_loss, actual_vector, predicted_vector in zip(
            steps,
            actual_losses,
            predicted_losses,
            actual_trajectory,
            predicted_trajectory,
        ):
            writer.writerow({
                "step": step,
                "actual_validation_loss": actual_loss,
                "predicted_validation_loss": predicted_loss,
                "loss_difference": predicted_loss - actual_loss,
                "head_mse": float((predicted_vector - actual_vector).pow(2).mean().item()),
            })

    print(f"Saved trajectory comparison to {output_path}")
    print(f"Device: {device}; steps evaluated: {len(steps)}")


if __name__ == "__main__":
    main()
