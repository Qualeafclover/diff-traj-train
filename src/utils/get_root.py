from pathlib import Path


def get_project_root(start: str | Path | None = None) -> Path:
    """Find the project root by locating the nearest pyproject.toml."""
    path = Path(start or __file__).resolve()

    if path.is_file():
        path = path.parent

    for parent in (path, *path.parents):
        if (parent / "pyproject.toml").is_file():
            return parent

    raise FileNotFoundError(
        f"Could not find pyproject.toml starting from {path}"
    )
