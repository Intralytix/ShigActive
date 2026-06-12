from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from shigactive.config import DATASET_DIR


DEFAULT_DATASET_DIR = DATASET_DIR


def resolve_dataset_dir(dataset_dir: Path | None = None) -> Path:
    """Resolve the canonical cleaned parquet dataset directory.

    The reduced publishable repo reads prebuilt parquet inputs from the top-level
    `dataset/` directory. Callers may pass that directory explicitly, but other
    output paths are ignored to avoid implying that model outputs can be used as
    dataset inputs.
    """
    if dataset_dir is None:
        return DEFAULT_DATASET_DIR

    resolved = Path(dataset_dir)
    if resolved.name == "dataset":
        return resolved

    return DEFAULT_DATASET_DIR


def load_table(
    name: str,
    *,
    outputs_dir: Path | None = None,
) -> pd.DataFrame:
    dataset_dir = resolve_dataset_dir(outputs_dir)
    path = dataset_dir / f"{name}.parquet"
    return pd.read_parquet(path)


def load_metadata(*, outputs_dir: Path | None = None) -> dict[str, Any]:
    dataset_dir = resolve_dataset_dir(outputs_dir)
    metadata_path = dataset_dir / "metadata.json"
    return json.loads(metadata_path.read_text(encoding="utf-8"))
