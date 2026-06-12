from __future__ import annotations

from pathlib import Path

import pandas as pd
import numpy as np

from shigactive.config import DEFAULT_OUTPUTS_DIR
from shigactive.munging.dataset import load_table
from shigactive.munging.stool_tables import raise_if_day_zero


def prepare_cfu_measurement_tables(
    *,
    outputs_dir: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    outputs_dir = outputs_dir or DEFAULT_OUTPUTS_DIR
    cfu_samples = load_table("cfu_samples", outputs_dir=outputs_dir).copy()
    cfu_colony_counts = load_table("cfu_colony_counts", outputs_dir=outputs_dir).copy()
    return prepare_cfu_measurement_tables_from_dataframes(
        cfu_samples=cfu_samples,
        cfu_colony_counts=cfu_colony_counts,
    )


def prepare_cfu_measurement_tables_from_dataframes(
    *,
    cfu_samples: pd.DataFrame,
    cfu_colony_counts: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    if cfu_samples.empty:
        raise ValueError("cfu_samples table is empty; cannot build CFU measurement data")
    if cfu_colony_counts.empty:
        raise ValueError(
            "cfu_colony_counts table is empty; cannot build CFU measurement data"
        )

    samples = cfu_samples.sort_values("sample_index").reset_index(drop=True)
    raise_if_day_zero(samples["day"], "cfu_samples.day")

    counts = cfu_colony_counts.copy()
    counts = counts[counts["sample_index"].notna()].copy()
    counts["sample_index"] = counts["sample_index"].astype(int)

    if "agar_type" not in counts.columns:
        raise ValueError("cfu_colony_counts is missing required column 'agar_type'")
    counts["agar_type"] = counts["agar_type"].astype(str).str.strip().str.upper()
    bad_agar = counts.loc[~counts["agar_type"].isin(["SS", "MAC"]), "agar_type"]
    if not bad_agar.empty:
        bad_values = sorted(bad_agar.unique().tolist())
        raise ValueError(f"Unexpected agar_type values: {bad_values}")

    dilution_factor = counts["dilution"].astype(float).to_numpy()
    return samples, counts, dilution_factor


def prepare_pfu_measurement_tables(
    *,
    outputs_dir: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    outputs_dir = outputs_dir or DEFAULT_OUTPUTS_DIR
    pfu = load_table("pfu", outputs_dir=outputs_dir).copy()
    if pfu.empty:
        return pd.DataFrame(), pd.DataFrame()

    required_cols = {"pid", "day", "dilution", "observation_type"}
    missing = sorted(required_cols.difference(pfu.columns))
    if missing:
        raise ValueError(f"pfu table missing required columns: {missing}")

    if "day_raw" not in pfu.columns:
        pfu["day_raw"] = pfu["day"]

    pfu["pid"] = pd.to_numeric(pfu["pid"], errors="coerce").astype("Int64")
    pfu["day"] = pd.to_numeric(pfu["day"], errors="coerce").astype("Int64")
    pfu["day_raw"] = pd.to_numeric(pfu["day_raw"], errors="coerce").astype("Int64")
    pfu["dilution"] = pd.to_numeric(pfu["dilution"], errors="coerce")
    pfu["pfu"] = pd.to_numeric(pfu.get("pfu"), errors="coerce")
    pfu["observation_type"] = pfu["observation_type"].astype(str)

    pfu = pfu.dropna(subset=["pid", "day", "day_raw", "dilution", "observation_type"])
    pfu = pfu[pfu["dilution"] > 0.0].copy()
    pfu["pid"] = pfu["pid"].astype(int)
    pfu["day"] = pfu["day"].astype(int)
    pfu["day_raw"] = pfu["day_raw"].astype(int)

    legacy_left_mask = pfu["observation_type"].eq("left_censored") & pfu["pfu"].notna()
    pfu.loc[
        legacy_left_mask & (pfu["pfu"] >= 0.0) & (pfu["pfu"] <= 30.0),
        "observation_type",
    ] = "observed"

    pfu = pfu[pfu["observation_type"].isin(["observed", "right_censored"])].copy()
    if pfu.empty:
        return pd.DataFrame(), pd.DataFrame()

    pfu_samples = (
        pfu[["pid", "day", "day_raw"]]
        .drop_duplicates()
        .sort_values(["pid", "day_raw", "day"])
        .reset_index(drop=True)
    )
    pfu_samples["pfu_sample_index"] = np.arange(1, len(pfu_samples) + 1)

    pfu = pfu.merge(
        pfu_samples,
        on=["pid", "day", "day_raw"],
        how="inner",
    )

    pfu["exposure_g"] = 0.001 * pfu["dilution"].astype(float)
    pfu = pfu[pfu["exposure_g"] > 0.0].copy()
    return pfu_samples, pfu
