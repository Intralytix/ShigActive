from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import xarray as xr


@dataclass(frozen=True)
class RunRecord:
    netcdf_path: Path
    model: str
    action: str
    task_family: str
    fit_uuid: str
    run_group_uuid: str
    run_timestamp: str
    metadata: dict[str, Any] = field(default_factory=dict)


def _normalize_str(value: Any, default: str = "") -> str:
    if value is None:
        return default
    text = str(value).strip()
    return text if text else default


def _run_timestamp_sort_key(value: str) -> tuple[int, str]:
    ts = value.strip()
    if ts.isdigit() and len(ts) == 14:
        return (1, ts)
    return (0, ts)


def _build_record(netcdf_path: Path, attrs: dict[str, Any]) -> RunRecord:
    model = _normalize_str(attrs.get("model"), netcdf_path.stem.removesuffix("_fit"))
    metadata = dict(attrs)
    return RunRecord(
        netcdf_path=netcdf_path,
        model=model,
        action=_normalize_str(attrs.get("action"), "fit"),
        task_family=_normalize_str(attrs.get("task_family"), "model_fit"),
        fit_uuid=_normalize_str(attrs.get("fit_uuid"), ""),
        run_group_uuid=_normalize_str(attrs.get("run_group_uuid"), ""),
        run_timestamp=_normalize_str(attrs.get("run_timestamp"), ""),
        metadata=metadata,
    )


def _read_netcdf_attrs(path: Path) -> dict[str, Any]:
    with xr.open_dataset(path, decode_cf=False, engine="h5netcdf") as dataset:
        return dict(dataset.attrs)


def discover_runs(
    *,
    outputs_dir: Path,
    model: str | None = None,
    action: str | None = None,
    task_family: str | None = None,
) -> list[RunRecord]:
    stan_results_dir = outputs_dir / "stan_results"
    if not stan_results_dir.exists():
        return []

    records: list[RunRecord] = []
    for netcdf_path in stan_results_dir.glob("**/*_fit.nc"):
        try:
            attrs = _read_netcdf_attrs(netcdf_path)
        except Exception as exc:
            warnings.warn(
                "Skipping unreadable NetCDF run artifact: "
                f"{netcdf_path} ({type(exc).__name__}: {exc})",
                stacklevel=2,
            )
            continue
        record = _build_record(netcdf_path, attrs)
        if model is not None and record.model != model:
            continue
        if action is not None and record.action != action:
            continue
        if task_family is not None and record.task_family != task_family:
            continue
        records.append(record)

    records.sort(
        key=lambda rec: (
            _run_timestamp_sort_key(rec.run_timestamp),
            rec.netcdf_path.stat().st_mtime,
        ),
        reverse=True,
    )
    return records


def latest_run(
    *,
    outputs_dir: Path,
    model: str,
    action: str | None = None,
    task_family: str | None = None,
) -> RunRecord | None:
    runs = discover_runs(
        outputs_dir=outputs_dir,
        model=model,
        action=action,
        task_family=task_family,
    )
    if not runs:
        return None
    return runs[0]
