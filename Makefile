# Makefile

.venv:
	uv sync

install: .venv

format:
	.venv/bin/ruff check src --fix --show-fixes

check_sbatch:
	uv run tools/easy_sbatch.py
