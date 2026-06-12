from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from shigactive.config import DEFAULT_OUTPUTS_DIR
from shigactive.dataset_store import load_table


@dataclass(frozen=True)
class ShigActiveStudyDataset:
    participants: pd.DataFrame
    stool_daily: pd.DataFrame
    stool_events: pd.DataFrame
    cfu_samples: pd.DataFrame
    cfu_colony_counts: pd.DataFrame
    abx: pd.DataFrame
    participant_cohort: pd.DataFrame
    study_calendar: pd.DataFrame
    endpoint_dataframe: pd.DataFrame
    variant: str


def _load_optional_table(name: str, *, outputs_dir: Path) -> pd.DataFrame:
    try:
        return load_table(name, outputs_dir=outputs_dir).copy()
    except FileNotFoundError:
        return pd.DataFrame()


def _load_variant_table(
    base_name: str, *, outputs_dir: Path, variant: str
) -> pd.DataFrame:
    if variant not in {"adjud", "non"}:
        raise ValueError(f"Unsupported stool variant '{variant}'")
    name = f"{base_name}_{variant}"
    try:
        return load_table(name, outputs_dir=outputs_dir).copy()
    except FileNotFoundError:
        if variant == "adjud":
            return load_table(base_name, outputs_dir=outputs_dir).copy()
        raise


def load_shigactive_study_dataset(
    *,
    outputs_dir: Path | None = None,
    variant: str = "adjud",
) -> ShigActiveStudyDataset:
    outputs_dir = outputs_dir or DEFAULT_OUTPUTS_DIR

    if variant == "adjud":
        stool_events = _load_optional_table(
            "stool_events_adjud_loose",
            outputs_dir=outputs_dir,
        )
        if stool_events.empty:
            stool_events = _load_variant_table(
                "stool_events",
                outputs_dir=outputs_dir,
                variant=variant,
            )
    else:
        stool_events = _load_variant_table(
            "stool_events",
            outputs_dir=outputs_dir,
            variant=variant,
        )

    endpoint_table = _load_optional_table(
        f"endpoint_timeseries_60min_{variant}",
        outputs_dir=outputs_dir,
    )
    if endpoint_table.empty:
        raise FileNotFoundError(
            f"Canonical endpoint artifact 'endpoint_timeseries_60min_{variant}' not found. "
            "This reduced repo expects prebuilt cleaned parquet artifacts under "
            "'dataset/'."
        )

    return ShigActiveStudyDataset(
        participants=load_table("participants", outputs_dir=outputs_dir).copy(),
        stool_daily=_load_variant_table(
            "stool_daily",
            outputs_dir=outputs_dir,
            variant=variant,
        ),
        stool_events=stool_events,
        cfu_samples=load_table("cfu_samples", outputs_dir=outputs_dir).copy(),
        cfu_colony_counts=load_table(
            "cfu_colony_counts", outputs_dir=outputs_dir
        ).copy(),
        abx=_load_optional_table("abx", outputs_dir=outputs_dir),
        participant_cohort=_load_optional_table(
            "participant_cohort",
            outputs_dir=outputs_dir,
        ),
        study_calendar=_load_optional_table("study_calendar", outputs_dir=outputs_dir),
        endpoint_dataframe=endpoint_table,
        variant=variant,
    )
