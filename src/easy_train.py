import argparse
import shlex
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.easy_sbatch import (
    NoSuitableNodeError,
    generate_sbatch,
    get_job_ids,
    get_job_state,
)
from utils.get_root import get_project_root

DELAY = 0.1  # seconds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-name", type=str, required=True)
    parser.add_argument("--max-concurrent", type=int, default=4)
    parser.add_argument("--cpus-each", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    project_root = get_project_root()
    experiment_dir = project_root / "exp" / args.exp_name
    config_list = sorted(list((experiment_dir / "configs").glob("*.yaml")) + list((experiment_dir / "manual_configs").glob("*.yaml")))
    run_dir = project_root / "runs" / args.exp_name
    job_dir = experiment_dir / "jobs"
    log_dir = experiment_dir / "logs"
    done_dir = experiment_dir / "done"

    if not config_list:
        parser.error(f"No YAML configs found in {experiment_dir / 'configs'}.")

    job_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    done_dir.mkdir(parents=True, exist_ok=True)

    run_job_ids = []
    for config_path in config_list:
        job_name = config_path.stem
        job_script = job_dir / f"{job_name}.sh"
        donefile = done_dir / f"{job_name}.done"

        if donefile.exists():
            print(f"Skipping {job_name} (already done)")
            continue

        counter = 0
        while True:
            counter += 1
            num_running_jobs = len([
                job_id for job_id in get_job_ids() if job_id in run_job_ids
            ])
            if num_running_jobs >= args.max_concurrent:
                print(f"Currently running {num_running_jobs}/{args.max_concurrent} jobs{'.' * (counter % 6)}{' ' * 30}", end="\r")
                time.sleep(DELAY)
                continue
            try:
                generated_sbatch = generate_sbatch(
                    gpu_req=1,
                    cpu_per_gpu=args.cpus_each,
                ) + f"""
#SBATCH --job-name={job_name}
#SBATCH --error={log_dir}/{job_name}.out
#SBATCH --output={log_dir}/{job_name}.out

set -e
cd {shlex.quote(str(project_root))}
{shlex.quote(str(project_root / 'tools' / 'telepathy.sh'))} {shlex.quote(f'Job {config_path} from experiment {args.exp_name} starting...')}
uv run python {shlex.quote(str(project_root / 'src' / 'train_model.py'))} \
    --config {shlex.quote(str(config_path))} \
    --workers "{args.workers}" \
    --runs-dir {shlex.quote(str(run_dir))} \
    --run-name "{job_name}" \
    --ds-in-memory
touch {shlex.quote(str(donefile))}
"""
            except NoSuitableNodeError:
                print(f"No suitable node found for [{job_name}], waiting{'.' * (counter % 6)}{' ' * 30}", end="\r")
                time.sleep(DELAY)
                continue
            break

        with open(job_script, "w", encoding="utf-8") as f:
            f.write(generated_sbatch)

        result = subprocess.run(
            ["sbatch", str(job_script)],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            print("sbatch failed:")
            print(result.stderr)
            raise RuntimeError(f"sbatch exited with {result.returncode}")

        job_id = int(result.stdout.strip().split()[-1])
        print(f"Submitted job {job_id} for config {config_path}")
        run_job_ids.append(job_id)

        while True:
            counter += 1
            job_state = get_job_state(job_id)
            if job_state == "RUNNING":
                print(f"Job {job_id} is now running")
                break
            elif job_state in ("PENDING", "CONFIGURING"):
                print(f"Job {job_id} is {job_state}{'.' * (counter % 6)}{' ' * 30}", end="\r")
                time.sleep(DELAY)
            else:
                print(f"Job {job_id} is in unexpected state: {job_state}")
                break


if __name__ == "__main__":
    main()
