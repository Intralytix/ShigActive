"""Reporting I/O helpers."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from shigactive.config import resolve_outputs_dir as resolve_workflow_outputs_dir
from shigactive.analysis.run_catalog import latest_run
from shigactive.munging.dataset import load_metadata, load_table


def resolve_outputs_dir(base_dir: Path | None = None) -> Path:
    if base_dir is not None:
        return resolve_workflow_outputs_dir(Path(base_dir))
    return resolve_workflow_outputs_dir()


def load_dataset_table(name: str, outputs_dir: Path | None = None) -> pd.DataFrame:
    outputs_dir = outputs_dir or resolve_outputs_dir()
    return load_table(name, outputs_dir=outputs_dir)


def load_dataset_metadata(outputs_dir: Path | None = None) -> dict[str, object]:
    outputs_dir = outputs_dir or resolve_outputs_dir()
    return load_metadata(outputs_dir=outputs_dir)


def resolve_latest_fit_netcdf(
    *,
    model_name: str,
    outputs_dir: Path | None = None,
    action: str = "fit",
) -> Path:
    outputs_dir = outputs_dir or resolve_outputs_dir()
    run = latest_run(outputs_dir=outputs_dir, model=model_name, action=action)
    if run is not None:
        return run.netcdf_path

    legacy_path = outputs_dir / "stan_results" / model_name / f"{model_name}_fit.nc"
    if legacy_path.exists():
        return legacy_path
    raise FileNotFoundError(
        f"Could not find {model_name} fit NetCDF in run catalog or legacy path: {legacy_path}"
    )


def treatment_counts(participants: pd.DataFrame) -> dict[int, int]:
    counts: dict[int, int] = {}

    # Handle the normalized column name 'treatment'
    if "treatment" in participants.columns:
        vals = participants["treatment"]
    elif "treatment_arm" in participants.columns:
        # Fallback for old versions of the parquet file
        vals = (participants["treatment_arm"] == "shigactive").astype(int)
    else:
        raise KeyError(
            f"No treatment column found in participants. Columns: {participants.columns.tolist()}"
        )

    for value in vals.astype(int).tolist():
        counts[int(value)] = counts.get(int(value), 0) + 1
    return counts
