from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from shigactive.config import DEFAULT_OUTPUTS_DIR
from shigactive.munging.dataset import load_table


def raise_if_day_zero(values: Any, field_name: str) -> None:
    numeric_values = np.asarray(pd.to_numeric(values, errors="coerce"))
    if np.any(numeric_values == 0):
        raise ValueError(f"Day 0 detected in {field_name}; this is not allowed")


def stool_table_name(base_name: str, variant: str) -> str:
    if variant not in {"adjud", "non"}:
        raise ValueError(f"Unsupported stool variant '{variant}'")
    return f"{base_name}_{variant}"


def load_stool_table(
    base_name: str,
    *,
    outputs_dir: Path | None = None,
    variant: str,
) -> pd.DataFrame:
    outputs_dir = outputs_dir or DEFAULT_OUTPUTS_DIR
    if base_name == "collection_events":
        table_name = f"collection_events_{variant}"
    else:
        table_name = stool_table_name(base_name, variant)
    try:
        return load_table(table_name, outputs_dir=outputs_dir)
    except FileNotFoundError:
        if variant == "adjud":
            return load_table(base_name, outputs_dir=outputs_dir)
        raise


def load_endpoint_timeseries_table(
    *,
    outputs_dir: Path | None = None,
    variant: str,
) -> pd.DataFrame:
    outputs_dir = outputs_dir or DEFAULT_OUTPUTS_DIR
    table_name = f"endpoint_timeseries_60min_{variant}"
    try:
        return load_table(table_name, outputs_dir=outputs_dir).copy()
    except FileNotFoundError:
        raise FileNotFoundError(
            f"Canonical endpoint artifact '{table_name}' not found. "
            "This reduced repo expects prebuilt cleaned parquet artifacts under "
            "'dataset/'."
        )
