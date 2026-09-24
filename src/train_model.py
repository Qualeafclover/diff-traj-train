import argparse
import json
import logging
from pathlib import Path

import pytorch_lightning as pl
from omegaconf import OmegaConf
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger, TensorBoardLogger

import cbacks
import dsets
import tasks
from utils.get_root import get_project_root
from utils.setup_logging import TELEGRAM, setup_logging

logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=str, required=True,
    )
    parser.add_argument(
        "--workers", type=int, default=4,
    )
    parser.add_argument(
        "--ds-in-memory", action="store_true", default=False,
    )
    parser.add_argument(
        "--log-every-n-steps", type=int, default=50,
    )
    parser.add_argument(
        "--runs-dir", type=str, default=f"runs/{Path(__file__).stem}",
    )
    parser.add_argument(
        "--run-name", type=str, default=None,
    )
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


def main():
    args = parse_args()

    # Setup logging
    run_dir = Path(args.runs_dir) / args.run_name
    setup_logging(log_path=run_dir / "train.log", run_name=args.run_name)  # This deals with creating the run_dir

    # Save args and config
    with open(run_dir / "train_args.json", "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=4)
    config = OmegaConf.load(args.config)
    with open(run_dir / "train_config.yaml", "w", encoding="utf-8") as f:
        OmegaConf.save(config, f)

    logger.info(f"ARGS\n{json.dumps(vars(args), indent=4)}")
    logger.info(f"CONFIGURATION\n{OmegaConf.to_yaml(config)}")

    datamodule = getattr(dsets, config.dataset.type)(args, config.dataset)
    datamodule.setup()
    logger.info(f"Dataset info: {datamodule.info}")

    task = getattr(tasks, config.task.type)(args, config.task, datamodule.info)

    pl_loggers = [
        TensorBoardLogger(
            save_dir=args.runs_dir,
            name=args.run_name,
            version="",
        ),
        CSVLogger(
            save_dir=args.runs_dir,
            name=args.run_name,
            version="",
        )
    ]

    trainer_callbacks = [
        getattr(cbacks, cb["type"])(cb["name"], **cb["params"]) if "name" in cb else
        getattr(cbacks, cb["type"])(**cb["params"])
        for cb in config.callbacks if cb is not None
    ]

    trainer = pl.Trainer(
        accelerator="auto",
        devices="auto",
        enable_progress_bar=True,
        logger=pl_loggers,
        callbacks=trainer_callbacks,
        log_every_n_steps=args.log_every_n_steps,
        **config.trainer,
    )
    trainer.fit(task, datamodule=datamodule)

    checkpoint_callbacks = [cb for cb in trainer.checkpoint_callbacks if isinstance(cb, ModelCheckpoint)]
    has_test_dataloader = False
    test_dataloader = getattr(datamodule, "test_dataloader", None)
    if callable(test_dataloader):
        try:
            has_test_dataloader = test_dataloader() is not None
        except Exception as exc:
            logger.info(f"Skipping test: failed to build test dataloader ({exc}).")

    if trainer.checkpoint_callbacks and has_test_dataloader:
        best_ckpt_path = None
        for cb in checkpoint_callbacks:
            if cb.best_model_path:
                best_ckpt_path = cb.best_model_path
                break

        if not best_ckpt_path or not Path(best_ckpt_path).exists():
            logger.warning(
                "Skipping test because best checkpoint path does not exist: %s",
                best_ckpt_path,
            )
        else:
            logger.info(f"Running test with best checkpoint: {best_ckpt_path}")
            trainer.test(model=task, datamodule=datamodule, ckpt_path=best_ckpt_path)

    logger.log(TELEGRAM, f"Training finished. Run directory: {run_dir}")


if __name__ == "__main__":
    main()
