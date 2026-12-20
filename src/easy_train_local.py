import argparse
import subprocess
import sys
from pathlib import Path

from utils.get_root import get_project_root

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
sys.path.insert(0, str(SRC_DIR))
sys.path.insert(0, str(PROJECT_ROOT))


def main():
    parser = argparse.ArgumentParser(
        description="Run all generated experiment configs sequentially on the local machine."
    )
    parser.add_argument("--exp-name", type=str, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--ds-in-memory", action="store_true")
    parser.add_argument("--log-every-n-steps", type=int, default=10)
    args = parser.parse_args()

    project_root = get_project_root()
    experiment_dir = project_root / "exp" / args.exp_name
    config_list = sorted(list((experiment_dir / "configs").glob("*.yaml")) + list((experiment_dir / "manual_configs").glob("*.yaml")))
    run_dir = project_root / "runs" / args.exp_name
    log_dir = experiment_dir / "logs"
    done_dir = experiment_dir / "done"

    if not config_list:
        parser.error(f"No YAML configs found in {experiment_dir / 'configs'}.")

    log_dir.mkdir(parents=True, exist_ok=True)
    done_dir.mkdir(parents=True, exist_ok=True)

    for index, config_path in enumerate(config_list, start=1):
        run_name = config_path.stem
        donefile = done_dir / f"{run_name}.done"
        logfile = log_dir / f"{run_name}.out"

        if donefile.exists():
            print(f"[{index}/{len(config_list)}] Skipping {run_name} (already done)")
            continue

        command = [
            sys.executable,
            str(project_root / "src" / "train_model.py"),
            "--config",
            str(config_path),
            "--workers",
            str(args.workers),
            "--runs-dir",
            str(run_dir),
            "--run-name",
            run_name,
            "--log-every-n-steps",
            str(args.log_every_n_steps),
        ]
        if args.ds_in_memory:
            command.append("--ds-in-memory")

        print(f"[{index}/{len(config_list)}] Running {run_name}")
        with logfile.open("w", encoding="utf-8") as log_file:
            result = subprocess.run(
                command,
                cwd=project_root,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                text=True,
            )

        if result.returncode != 0:
            print(f"Training failed for {run_name}; see {logfile}")
            raise SystemExit(result.returncode)

        donefile.touch()
        print(f"[{index}/{len(config_list)}] Finished {run_name}")


if __name__ == "__main__":
    main()
