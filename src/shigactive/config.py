"""Project paths and output-directory normalization."""

from __future__ import annotations

from pathlib import Path


def _is_project_root(path: Path) -> bool:
    return (path / "configs" / "shigactive.yaml").exists() and (
        path / "dataset"
    ).is_dir()


def _candidate_roots(start: Path) -> list[Path]:
    return [start, *start.parents]


def _find_project_root() -> Path:
    package_path = Path(__file__).resolve()
    for candidate in _candidate_roots(package_path.parent):
        if _is_project_root(candidate):
            return candidate

    cwd = Path.cwd().resolve()
    for candidate in _candidate_roots(cwd):
        if _is_project_root(candidate):
            return candidate

    return package_path.parents[2]


PROJECT_ROOT = _find_project_root()
CONFIG_PATH = PROJECT_ROOT / "configs" / "shigactive.yaml"
DEFAULT_OUTPUTS_DIR = Path("outputs")
DATASET_DIR = PROJECT_ROOT / "dataset"


def resolve_outputs_dir(raw: Path | None = None, *, cwd: Path | None = None) -> Path:
    base = Path.cwd() if cwd is None else Path(cwd)
    candidate = DEFAULT_OUTPUTS_DIR if raw is None else Path(raw)
    if candidate.is_absolute():
        return candidate.resolve()
    return (base / candidate).resolve()
