## Hinagata ML

Hinagata is a configuration-driven PyTorch Lightning training project.

### Running training

Run a sample experiment with:

```bash
uv run python src/train_model.py --config exp/sample/train-img.yaml
uv run python src/train_model.py --config exp/sample/train-nlp.yaml
```

Configuration paths may be relative to the project root or absolute paths inside
the `exp/` directory.

### Configuration policy

The YAML file is the source of truth for anything that can affect the training
outcome, including:

- dataset and split settings;
- preprocessing and tokenization;
- model architecture and pretrained weights;
- loss, metrics, optimizer, scheduler, callbacks, and trainer limits.

Command-line arguments are reserved for operational settings that do not change
the intended training configuration, such as:

- `--workers`, for data-loader parallelism;
- `--ds-in-memory`, for the memory/performance tradeoff when loading datasets;
- `--log-every-n-steps`, for console logging frequency;
- `--runs-dir` and `--run-name`, for output organization.

This keeps experiment definitions reproducible while allowing the same YAML to
be run with different resource and logging settings.

### Combination configs

`tools/gen_combi.py` expands YAML values marked with `!combination` into one
configuration per Cartesian-product combination. `!placeholder` removes a field
from generated configurations. For example:

```bash
uv run python tools/gen_combi.py \
  --infile exp/my-experiment.yaml \
  --outdir exp/my-experiment/configs
```

An example complete training config is provided at
`exp/sample/train-img-combi.yaml`:

```bash
uv run python tools/gen_combi.py \
  --infile exp/sample/train-img-combi.yaml \
  --outdir exp/sample/configs
```

If the input contains no combinations, the tool writes one cleaned copy.

### Submitting Slurm jobs

After generating configs under an experiment’s `configs/` directory, submit
them with:

```bash
uv run python src/easy_train.py --exp-name sample
```

`easy_train.py` creates Slurm scripts and runtime logs under the experiment
directory, and stores completed-job markers in its ignored `done/` directory.
Slurm job queries automatically use the current system username.

### Telegram notifications

Telegram notification behavior is intentionally managed outside the training
YAML. Configure the credentials in `tools/telepathy.sh`; the script uses its
configured token and user ID when sending completion or uncaught-exception
notifications. This is an operational notification setting, not part of the
training experiment definition.
