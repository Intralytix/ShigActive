from __future__ import annotations

import json
from pathlib import Path

from shigactive.analysis.run_catalog import RunRecord
from shigactive.reporting import timeseries_glm_reporting as ts_reporting


def test_comparison_fits_use_catalog_records(monkeypatch):
    records = [
        RunRecord(
            netcdf_path=Path("/tmp/primary/timeseries_glm_fit.nc"),
            model="timeseries_glm",
            action="fit",
            task_family="model_fit",
            fit_uuid="fit-1",
            run_group_uuid="group-1",
            run_timestamp="20270101010101",
            metadata={},
        ),
    ]

    monkeypatch.setattr(ts_reporting, "discover_runs", lambda **kwargs: records)
    monkeypatch.setattr(
        ts_reporting,
        "load_timeseries_glm_fit_bundle",
        lambda **kwargs: {"path": str(kwargs.get("netcdf_path") or kwargs.get("results_subdir"))},
    )

    fits = ts_reporting.load_timeseries_glm_comparison_fits(outputs_dir=Path("/tmp/outputs"))
    assert list(fits) == ["primary"]
    assert fits["primary"]["bundle"]["path"] == "/tmp/primary/timeseries_glm_fit.nc"


def test_comparison_fits_aliases_missing_group(monkeypatch):
    records = [
        RunRecord(
            netcdf_path=Path("/tmp/primary/timeseries_glm_fit.nc"),
            model="timeseries_glm",
            action="fit",
            task_family="model_fit",
            fit_uuid="fit-1",
            run_group_uuid="group-1",
            run_timestamp="20270101010101",
            metadata={},
        )
    ]
    monkeypatch.setattr(ts_reporting, "discover_runs", lambda **kwargs: records)
    monkeypatch.setattr(
        ts_reporting,
        "load_timeseries_glm_fit_bundle",
        lambda **kwargs: {"path": str(kwargs.get("netcdf_path") or kwargs.get("results_subdir"))},
    )

    fits = ts_reporting.load_timeseries_glm_comparison_fits(outputs_dir=Path("/tmp/outputs"))
    assert list(fits) == ["primary"]
    assert fits["primary"]["bundle"]["path"] == "/tmp/primary/timeseries_glm_fit.nc"


def test_validation_fits_prefer_manifest_records(monkeypatch, tmp_path):
    outputs_dir = tmp_path / "outputs"
    run_dir = outputs_dir / "stan_results" / "timeseries_glm_validation"
    run_dir.mkdir(parents=True, exist_ok=True)

    prior_nc = run_dir / "prior_optimistic" / "timeseries_glm_fit.nc"
    lopo_nc = run_dir / "lopo_pid_7" / "timeseries_glm_fit.nc"
    prior_nc.parent.mkdir(parents=True, exist_ok=True)
    lopo_nc.parent.mkdir(parents=True, exist_ok=True)
    prior_nc.write_text("", encoding="utf-8")
    lopo_nc.write_text("", encoding="utf-8")

    manifest_path = run_dir / "validation_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "run_group_uuid": "group-777",
                "records": [
                    {
                        "run_kind": "prior_sensitivity",
                        "run_name": "prior_optimistic",
                        "netcdf_path": "stan_results/timeseries_glm_validation/prior_optimistic/timeseries_glm_fit.nc",
                        "metadata": {"prior_profile": "optimistic"},
                    },
                    {
                        "run_kind": "leave_one_participant_out",
                        "run_name": "lopo_pid_7",
                        "netcdf_path": "stan_results/timeseries_glm_validation/lopo_pid_7/timeseries_glm_fit.nc",
                        "metadata": {"excluded_pid": 7, "prior_profile": "baseline"},
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        ts_reporting,
        "load_timeseries_glm_fit_bundle",
        lambda **kwargs: {"path": str(kwargs.get("netcdf_path"))},
    )

    payload = ts_reporting.load_timeseries_glm_validation_fits(
        outputs_dir=outputs_dir,
        manifest_path=manifest_path,
    )

    assert payload["run_group_uuid"] == "group-777"
    assert payload["manifest_path"] == manifest_path
    assert "prior_optimistic" in payload["fits"]
    assert "lopo_7" in payload["fits"]
    assert payload["fits"]["prior_optimistic"]["bundle"]["path"] == str(prior_nc)
    assert payload["fits"]["lopo_7"]["bundle"]["path"] == str(lopo_nc)


def test_validation_fits_resolve_repo_relative_netcdf_paths(monkeypatch, tmp_path):
    outputs_dir = tmp_path / "outputs"
    validation_root = outputs_dir / "stan_results" / "timeseries_glm_validation"
    validation_root.mkdir(parents=True, exist_ok=True)

    rel_nc = (
        "stan_results/timeseries_glm_validation/"
        "prior_optimistic/timeseries_glm_fit.nc"
    )
    nc_path = outputs_dir / rel_nc
    nc_path.parent.mkdir(parents=True, exist_ok=True)
    nc_path.write_text("", encoding="utf-8")

    manifest_path = validation_root / "validation_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "run_group_uuid": "group-999",
                "records": [
                    {
                        "run_kind": "prior_sensitivity",
                        "run_name": "prior_optimistic",
                        "netcdf_path": rel_nc,
                        "metadata": {"prior_profile": "optimistic"},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    seen_paths: list[Path] = []

    def _fake_bundle_loader(**kwargs):
        path = Path(kwargs["netcdf_path"]).resolve()
        seen_paths.append(path)
        return {"path": str(path)}

    monkeypatch.setattr(ts_reporting, "load_timeseries_glm_fit_bundle", _fake_bundle_loader)

    payload = ts_reporting.load_timeseries_glm_validation_fits(
        outputs_dir=outputs_dir,
        manifest_path=manifest_path,
    )

    assert payload["record_count"] == 1
    assert payload["loaded_fit_count"] == 1
    assert payload["missing_netcdf_paths"] == []
    assert payload["skipped_load_errors"] == []
    assert "prior_optimistic" in payload["fits"]
    assert seen_paths == [nc_path.resolve()]


def test_validation_fits_reject_absolute_manifest_paths(tmp_path):
    outputs_dir = tmp_path / "outputs"
    validation_root = outputs_dir / "stan_results" / "timeseries_glm_validation"
    validation_root.mkdir(parents=True, exist_ok=True)

    manifest_path = validation_root / "validation_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "run_group_uuid": "group-999",
                "records": [
                    {
                        "run_kind": "prior_sensitivity",
                        "run_name": "prior_optimistic",
                        "netcdf_path": "/tmp/absolute/timeseries_glm_fit.nc",
                        "metadata": {"prior_profile": "optimistic"},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    try:
        ts_reporting.load_timeseries_glm_validation_fits(
            outputs_dir=outputs_dir,
            manifest_path=manifest_path,
        )
    except ValueError as exc:
        assert "relative to outputs_dir" in str(exc)
    else:
        raise AssertionError("Expected absolute manifest path to be rejected")


def test_validation_fits_aggregate_across_batches(monkeypatch, tmp_path):
    outputs_dir = tmp_path / "outputs"
    validation_root = outputs_dir / "stan_results" / "timeseries_glm_validation"
    batch1_lopo = validation_root / "lopo_pid_7" / "timeseries_glm_fit.nc"
    batch2_lopo = validation_root / "lopo_pid_8" / "timeseries_glm_fit.nc"
    batch1_lopo.parent.mkdir(parents=True, exist_ok=True)
    batch2_lopo.parent.mkdir(parents=True, exist_ok=True)
    batch1_lopo.write_text("", encoding="utf-8")
    batch2_lopo.write_text("", encoding="utf-8")

    records = [
        RunRecord(
            netcdf_path=batch2_lopo,
            model="timeseries_glm",
            action="validate",
            task_family="model_validation",
            fit_uuid="fit-8",
            run_group_uuid="group-2",
            run_timestamp="20270102010101",
            metadata={
                "validation_kind": "leave_one_participant_out",
                "excluded_pid": 8,
                "prior_profile": "baseline",
            },
        ),
        RunRecord(
            netcdf_path=batch1_lopo,
            model="timeseries_glm",
            action="validate",
            task_family="model_validation",
            fit_uuid="fit-7",
            run_group_uuid="group-1",
            run_timestamp="20270101010101",
            metadata={
                "validation_kind": "leave_one_participant_out",
                "excluded_pid": 7,
                "prior_profile": "baseline",
            },
        ),
    ]

    monkeypatch.setattr(ts_reporting, "discover_runs", lambda **kwargs: records)
    monkeypatch.setattr(
        ts_reporting,
        "load_timeseries_glm_fit_bundle",
        lambda **kwargs: {"path": str(kwargs.get("netcdf_path"))},
    )

    payload = ts_reporting.load_timeseries_glm_validation_fits(outputs_dir=outputs_dir)

    assert payload["manifest_path"] is None
    assert payload["run_group_uuid"] == "multiple"
    assert payload["record_count"] == 2
    assert payload["loaded_fit_count"] == 2
    assert set(payload["fits"]) == {"lopo_7", "lopo_8"}


def test_validation_fits_prefer_newest_catalog_record_per_key(monkeypatch, tmp_path):
    outputs_dir = tmp_path / "outputs"
    validation_root = outputs_dir / "stan_results" / "timeseries_glm_validation"
    newest_nc = validation_root / "lopo_pid_7_rerun" / "timeseries_glm_fit.nc"
    older_nc = validation_root / "lopo_pid_7" / "timeseries_glm_fit.nc"
    newest_nc.parent.mkdir(parents=True, exist_ok=True)
    older_nc.parent.mkdir(parents=True, exist_ok=True)
    newest_nc.write_text("", encoding="utf-8")
    older_nc.write_text("", encoding="utf-8")

    records = [
        RunRecord(
            netcdf_path=newest_nc,
            model="timeseries_glm",
            action="validate",
            task_family="model_validation",
            fit_uuid="fit-new",
            run_group_uuid="group-2",
            run_timestamp="20270102010101",
            metadata={
                "validation_kind": "leave_one_participant_out",
                "excluded_pid": 7,
                "prior_profile": "baseline",
            },
        ),
        RunRecord(
            netcdf_path=older_nc,
            model="timeseries_glm",
            action="validate",
            task_family="model_validation",
            fit_uuid="fit-old",
            run_group_uuid="group-1",
            run_timestamp="20270101010101",
            metadata={
                "validation_kind": "leave_one_participant_out",
                "excluded_pid": 7,
                "prior_profile": "baseline",
            },
        ),
    ]

    monkeypatch.setattr(ts_reporting, "discover_runs", lambda **kwargs: records)
    monkeypatch.setattr(
        ts_reporting,
        "load_timeseries_glm_fit_bundle",
        lambda **kwargs: {"path": str(kwargs.get("netcdf_path"))},
    )

    payload = ts_reporting.load_timeseries_glm_validation_fits(outputs_dir=outputs_dir)

    assert payload["record_count"] == 1
    assert payload["loaded_fit_count"] == 1
    assert payload["fits"]["lopo_7"]["bundle"]["path"] == str(newest_nc)


def test_validation_fits_filter_catalog_by_run_group_uuid(monkeypatch, tmp_path):
    outputs_dir = tmp_path / "outputs"
    validation_root = outputs_dir / "stan_results" / "timeseries_glm_validation"
    target_nc = validation_root / "lopo_pid_7" / "timeseries_glm_fit.nc"
    other_nc = validation_root / "lopo_pid_8" / "timeseries_glm_fit.nc"
    target_nc.parent.mkdir(parents=True, exist_ok=True)
    other_nc.parent.mkdir(parents=True, exist_ok=True)
    target_nc.write_text("", encoding="utf-8")
    other_nc.write_text("", encoding="utf-8")

    records = [
        RunRecord(
            netcdf_path=other_nc,
            model="timeseries_glm",
            action="validate",
            task_family="model_validation",
            fit_uuid="fit-8",
            run_group_uuid="group-2",
            run_timestamp="20270102010101",
            metadata={
                "validation_kind": "leave_one_participant_out",
                "excluded_pid": 8,
                "prior_profile": "baseline",
            },
        ),
        RunRecord(
            netcdf_path=target_nc,
            model="timeseries_glm",
            action="validate",
            task_family="model_validation",
            fit_uuid="fit-7",
            run_group_uuid="group-1",
            run_timestamp="20270101010101",
            metadata={
                "validation_kind": "leave_one_participant_out",
                "excluded_pid": 7,
                "prior_profile": "baseline",
            },
        ),
    ]

    monkeypatch.setattr(ts_reporting, "discover_runs", lambda **kwargs: records)
    monkeypatch.setattr(
        ts_reporting,
        "load_timeseries_glm_fit_bundle",
        lambda **kwargs: {"path": str(kwargs.get("netcdf_path"))},
    )

    payload = ts_reporting.load_timeseries_glm_validation_fits(
        outputs_dir=outputs_dir,
        run_group_uuid="group-1",
    )

    assert payload["run_group_uuid"] == "group-1"
    assert payload["record_count"] == 1
    assert set(payload["fits"]) == {"lopo_7"}
