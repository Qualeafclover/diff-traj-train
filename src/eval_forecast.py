"""Score trajectory forecasters against real SGD, configured like train_model.py.

Example:
    uv run python src/eval_forecast.py --config exp/eval-valid-baselines/config.yaml
"""
import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

import evaluators
import forecasters
import protocols
from trajs import load_experiment
from utils.get_root import get_project_root
from utils.setup_logging import TELEGRAM, setup_logging

logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--runs-dir", type=str, default=f"runs/{Path(__file__).stem}")
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--no-notify", action="store_true", help="Don't send the Telegram message when finished.")
    args = parser.parse_args()

    project_root = get_project_root()
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = project_root / config_path
    config_path = config_path.resolve()

    exp_root = (project_root / "exp").resolve()
    try:
        config_path.relative_to(exp_root)
    except ValueError:
        parser.error(f"Config file must be inside '{exp_root}'.")
    if config_path.suffix != ".yaml":
        parser.error("Config file must be a .yaml file.")
    args.config = str(config_path)

    if args.run_name is None:
        args.run_name = config_path.relative_to(exp_root).with_suffix("").as_posix()
    return args


def check_against_logged(group, real: pd.DataFrame, run_root: Path, tolerance: float = 1e-3):
    """The recomputed loss of each final head should match the val loss logged during training."""
    final_step = int(group.steps[-1])
    recomputed = real[real["step"] == final_step].set_index("run")["loss"]
    logged = []
    for name in group.names:
        metrics = pd.read_csv(run_root / name / "metrics.csv").dropna(subset=["val/loss"])
        # Lightning logs validation at step n - 1 for the snapshot stored after n optimizer steps.
        if int(metrics["step"].iloc[-1]) + 1 != final_step:
            logger.info(f"Skipping logged-loss check: last logged val step {metrics['step'].iloc[-1]} vs snapshot {final_step}")
            return
        logged.append(metrics["val/loss"].iloc[-1])
    gap = np.abs(recomputed.loc[group.names].to_numpy() - np.array(logged))
    message = f"Group {group.label}: |recomputed - logged| final val loss median {np.median(gap):.5f}, max {gap.max():.5f}"
    if gap.max() > tolerance:
        raise ValueError(f"{message} exceeds {tolerance}: the evaluator does not reproduce training")
    logger.info(message)


def main():
    args = parse_args()
    run_dir = Path(args.runs_dir) / args.run_name
    setup_logging(log_path=run_dir / "eval.log", run_name=args.run_name, telegram=not args.no_notify)

    with open(run_dir / "eval_args.json", "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=4)
    config = OmegaConf.load(args.config)
    with open(run_dir / "eval_config.yaml", "w", encoding="utf-8") as f:
        OmegaConf.save(config, f)
    logger.info(f"CONFIGURATION\n{OmegaConf.to_yaml(config)}")

    run_root = get_project_root() / "runs" / config.data.experiment
    groups = load_experiment(run_root, snapshot_stride=config.data.get("snapshot_stride", 1))

    method_forecasters = {
        spec.name: getattr(forecasters, spec.type)(**spec.get("params", {})) for spec in config.forecasters
    }
    logger.info(f"Forecasters: {method_forecasters}")
    protocol = getattr(protocols, config.protocol.type)(**config.protocol.get("params", {}))

    all_results, all_real = [], []
    for group in groups:
        evaluator = getattr(evaluators, config.evaluator.type)(**config.evaluator.get("params", {}))
        evaluator.setup(group, run_root)
        real = protocol.real_metrics(group, evaluator)
        check_against_logged(group, real, run_root)
        all_results.append(protocol.run(group, method_forecasters, evaluator, real))
        all_real.append(real)

    results = pd.concat(all_results, ignore_index=True)
    real = pd.concat(all_real, ignore_index=True)
    results.to_csv(run_dir / "results.csv", index=False)
    real.to_csv(run_dir / "real_metrics.csv", index=False)

    summary = protocol.summarize(results, real, list(method_forecasters))
    (run_dir / "summary.txt").write_text(summary + "\n")
    logger.info(f"SUMMARY\n{summary}")
    logger.log(TELEGRAM, f"Forecast evaluation finished. Run directory: {run_dir}")


if __name__ == "__main__":
    main()
