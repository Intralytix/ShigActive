from __future__ import annotations

import json
import tarfile
from pathlib import Path

import xarray as xr

from shigactive.release_archives import build_release_archives


def _write_fit(path: Path, *, model: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ds = xr.Dataset({"x": ("obs", [1.0])})
    ds.attrs.update(
        {
            "model": model,
            "action": "fit",
            "task_family": "model_fit",
            "run_timestamp": "20260101010101",
        }
    )
    ds.to_netcdf(path)


def test_build_release_archives_contains_only_model_netcdfs(tmp_path):
    outputs_dir = tmp_path / "outputs"
    _write_fit(
        outputs_dir / "stan_results" / "run-a" / "timeseries_glm_fit.nc",
        model="timeseries_glm",
    )
    extra = outputs_dir / "stan_results" / "run-a" / "timeseries_glm_summary.csv"
    extra.write_text("summary\n", encoding="utf-8")

    archives = build_release_archives(
        outputs_dir=outputs_dir,
        output_dir=tmp_path / "release_dist",
        allow_empty=True,
    )

    assert [archive.model for archive in archives] == ["timeseries_glm"]
    archive = archives[0]
    assert archive.archive_path.name == "timeseries_glm_fits.tar.gz"
    assert archive.checksum_path.name == "timeseries_glm_fits.tar.gz.sha256"
    assert archive.manifest_path.name == "timeseries_glm_fits.tar.gz.manifest.json"

    with tarfile.open(archive.archive_path, "r:gz") as tar:
        assert tar.getnames() == ["stan_results/run-a/timeseries_glm_fit.nc"]

    checksum = archive.checksum_path.read_text(encoding="utf-8")
    assert checksum.endswith("  timeseries_glm_fits.tar.gz\n")

    manifest = json.loads(archive.manifest_path.read_text(encoding="utf-8"))
    assert manifest["archive"] == "timeseries_glm_fits.tar.gz"
    assert manifest["model"] == "timeseries_glm"
    assert [file["path"] for file in manifest["files"]] == [
        "stan_results/run-a/timeseries_glm_fit.nc"
    ]


def test_build_release_archives_includes_metadata_and_csv_only_artifacts(tmp_path):
    outputs_dir = tmp_path / "outputs"
    timeseries_dir = outputs_dir / "stan_results" / "timeseries_glm"
    endpoint_dir = outputs_dir / "stan_results" / "endpoint_cut_model_appendix_e_any"
    cfu_dir = outputs_dir / "stan_results" / "cfu_estimator"
    aggregate_dir = outputs_dir / "stan_results" / "aggregate_glm"

    _write_fit(timeseries_dir / "timeseries_glm_fit.nc", model="timeseries_glm")
    (timeseries_dir / "timeseries_glm_summary.csv").write_text("summary\n", encoding="utf-8")
    (timeseries_dir / "timeseries_glm_diagnose.txt").write_text("ok\n", encoding="utf-8")
    (timeseries_dir / "validation_manifest.json").write_text("{}\n", encoding="utf-8")

    endpoint_dir.mkdir(parents=True)
    (endpoint_dir / "cut_manifest_combined.json").write_text("{}\n", encoding="utf-8")
    (endpoint_dir / "cut_duration_summary.json").write_text("{}\n", encoding="utf-8")
    (endpoint_dir / "cut_duration_working_manifest.json").write_text("{}\n", encoding="utf-8")
    aux_dir = endpoint_dir / "cut_draw_0001"
    aux_dir.mkdir()
    (aux_dir / "endpoint_cut_model_fit.metadata.json").write_text("{}\n", encoding="utf-8")
    (aux_dir / "endpoint_cut_model-20260101010101_1.csv").write_text("aux\n", encoding="utf-8")

    cfu_dir.mkdir(parents=True)
    (cfu_dir / "cfu_estimator-20260101010101_1.csv").write_text("draws\n", encoding="utf-8")
    (cfu_dir / "cfu_estimator_summary.csv").write_text("summary\n", encoding="utf-8")
    (cfu_dir / "cfu_estimator_diagnose.txt").write_text("ok\n", encoding="utf-8")

    _write_fit(aggregate_dir / "aggregate_glm_fit.nc", model="aggregate_glm")

    archives = build_release_archives(
        outputs_dir=outputs_dir,
        output_dir=tmp_path / "release_dist",
        allow_empty=True,
    )

    by_model = {archive.model: archive for archive in archives}

    with tarfile.open(by_model["timeseries_glm"].archive_path, "r:gz") as tar:
        assert tar.getnames() == [
            "stan_results/timeseries_glm/timeseries_glm_diagnose.txt",
            "stan_results/timeseries_glm/timeseries_glm_fit.nc",
            "stan_results/timeseries_glm/timeseries_glm_summary.csv",
            "stan_results/timeseries_glm/validation_manifest.json",
        ]

    with tarfile.open(by_model["endpoint_cut_model"].archive_path, "r:gz") as tar:
        names = tar.getnames()
    assert names == [
        "stan_results/endpoint_cut_model_appendix_e_any/cut_duration_summary.json",
        "stan_results/endpoint_cut_model_appendix_e_any/cut_duration_working_manifest.json",
        "stan_results/endpoint_cut_model_appendix_e_any/cut_manifest_combined.json",
    ]
    assert not any("cut_draw_0001" in name for name in names)

    with tarfile.open(by_model["cfu_estimator"].archive_path, "r:gz") as tar:
        assert tar.getnames() == [
            "stan_results/cfu_estimator/cfu_estimator-20260101010101_1.csv",
            "stan_results/cfu_estimator/cfu_estimator_diagnose.txt",
            "stan_results/cfu_estimator/cfu_estimator_summary.csv",
        ]

    cfu_manifest = json.loads(by_model["cfu_estimator"].manifest_path.read_text(encoding="utf-8"))
    assert cfu_manifest["model"] == "cfu_estimator"
    assert [file["path"] for file in cfu_manifest["files"]] == [
        "stan_results/cfu_estimator/cfu_estimator-20260101010101_1.csv",
        "stan_results/cfu_estimator/cfu_estimator_diagnose.txt",
        "stan_results/cfu_estimator/cfu_estimator_summary.csv",
    ]


def test_build_release_archives_splits_timeseries_lopo_runs(tmp_path):
    outputs_dir = tmp_path / "outputs"
    timeseries_dir = outputs_dir / "stan_results" / "timeseries_glm"
    validation_dir = outputs_dir / "stan_results" / "timeseries_glm_validation"

    _write_fit(timeseries_dir / "timeseries_glm_fit.nc", model="timeseries_glm")
    (validation_dir / "validation_manifest.json").parent.mkdir(parents=True)
    (validation_dir / "validation_manifest.json").write_text("{}\n", encoding="utf-8")
    for pid in [1, 2]:
        lopo_dir = validation_dir / f"lopo_pid_{pid}"
        _write_fit(lopo_dir / "timeseries_glm_fit.nc", model="timeseries_glm")
        (lopo_dir / "timeseries_glm_summary.csv").write_text("summary\n", encoding="utf-8")

    archives = build_release_archives(
        outputs_dir=outputs_dir,
        output_dir=tmp_path / "release_dist",
        allow_empty=True,
    )

    by_name = {archive.archive_path.name: archive for archive in archives}
    assert sorted(by_name) == [
        "timeseries_glm_fits.tar.gz",
        "timeseries_glm_validation_lopo_pid_1.tar.gz",
        "timeseries_glm_validation_lopo_pid_2.tar.gz",
    ]

    with tarfile.open(by_name["timeseries_glm_fits.tar.gz"].archive_path, "r:gz") as tar:
        assert tar.getnames() == [
            "stan_results/timeseries_glm/timeseries_glm_fit.nc",
            "stan_results/timeseries_glm_validation/validation_manifest.json",
        ]

    with tarfile.open(
        by_name["timeseries_glm_validation_lopo_pid_1.tar.gz"].archive_path, "r:gz"
    ) as tar:
        assert tar.getnames() == [
            "stan_results/timeseries_glm_validation/lopo_pid_1/timeseries_glm_fit.nc",
            "stan_results/timeseries_glm_validation/lopo_pid_1/timeseries_glm_summary.csv",
        ]
