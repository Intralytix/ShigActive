from __future__ import annotations

from pathlib import Path

import pytest
import xarray as xr

from shigactive.analysis.run_catalog import discover_runs, latest_run


def _write_fit(path: Path, *, attrs: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ds = xr.Dataset({"x": ("obs", [1.0])})
    ds.attrs.update(attrs)
    ds.to_netcdf(path)


def test_discover_runs_filters_and_sorts(tmp_path):
    outputs_dir = tmp_path / "outputs"
    _write_fit(
        outputs_dir / "stan_results" / "a" / "timeseries_glm_fit.nc",
        attrs={
            "model": "timeseries_glm",
            "action": "fit",
            "task_family": "model_fit",
            "run_timestamp": "20260101010101",
            "fit_uuid": "fit-a",
            "run_group_uuid": "group-1",
        },
    )
    _write_fit(
        outputs_dir / "stan_results" / "b" / "timeseries_glm_fit.nc",
        attrs={
            "model": "timeseries_glm",
            "action": "fit",
            "task_family": "model_fit",
            "run_timestamp": "20270101010101",
            "fit_uuid": "fit-b",
            "run_group_uuid": "group-2",
        },
    )
    _write_fit(
        outputs_dir / "stan_results" / "c" / "aggregate_glm_fit.nc",
        attrs={
            "model": "aggregate_glm",
            "action": "fit",
            "task_family": "model_fit",
            "run_timestamp": "20280101010101",
        },
    )

    runs = discover_runs(outputs_dir=outputs_dir, model="timeseries_glm", action="fit")
    assert [run.fit_uuid for run in runs] == ["fit-b", "fit-a"]

    latest = latest_run(outputs_dir=outputs_dir, model="timeseries_glm", action="fit")
    assert latest is not None
    assert latest.fit_uuid == "fit-b"


def test_discover_runs_warns_on_unreadable_netcdf(tmp_path):
    outputs_dir = tmp_path / "outputs"
    corrupt_path = outputs_dir / "stan_results" / "bad" / "timeseries_glm_fit.nc"
    corrupt_path.parent.mkdir(parents=True)
    corrupt_path.write_text("not a NetCDF file", encoding="utf-8")

    with pytest.warns(UserWarning, match="Skipping unreadable NetCDF run artifact") as warnings:
        runs = discover_runs(outputs_dir=outputs_dir)

    assert runs == []
    assert str(corrupt_path) in str(warnings[0].message)
