from __future__ import annotations

from pathlib import Path

import pandas as pd
from pandas.testing import assert_frame_equal

from shigactive.dataset_store import load_table
from shigactive.munging.endpoint_rolling import build_endpoint_timeseries_table
from shigactive.munging.endpoint_rolling import write_endpoint_timeseries_artifacts


def test_build_endpoint_timeseries_table_matches_bundled_artifact():
    regenerated = build_endpoint_timeseries_table(variant="adjud")
    bundled = load_table("endpoint_timeseries_60min_adjud")

    assert_frame_equal(regenerated.reset_index(drop=True), bundled.reset_index(drop=True))


def test_write_endpoint_timeseries_artifacts_writes_requested_variants(tmp_path):
    written_paths = write_endpoint_timeseries_artifacts(
        output_dataset_dir=tmp_path,
        variants=("non",),
    )

    assert written_paths == [tmp_path / "endpoint_timeseries_60min_non.parquet"]
    written = pd.read_parquet(written_paths[0])
    bundled = load_table("endpoint_timeseries_60min_non")
    assert_frame_equal(written.reset_index(drop=True), bundled.reset_index(drop=True))
