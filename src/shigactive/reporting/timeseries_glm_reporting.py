"""Timeseries GLM specific reporting helpers.

Contains data loading, posterior summarization, validation summary builders,
and ArviZ / matplotlib helpers used by the publication .qmd files (observed
data overview, methods, and results). These functions are the bridge between
fitted NetCDF artifacts and the numbers/figures that appear in the committed
HTML reports.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import arviz as az
import arviz_base
import arviz_plots as azp
import numpy as np
import pandas as pd
import xarray as xr

from shigactive.analysis.timeseries_glm import TimeseriesGlmModel
from shigactive.analysis.run_catalog import RunRecord, discover_runs
from shigactive.study.dataset import load_shigactive_study_dataset
from shigactive.study.settings import TimeseriesGlmSettings
from shigactive.study.slices import LeaveClinicalParticipantOut


FIT_DISPLAY: dict[str, dict[str, str]] = {
    "primary": {
        "label": "Primary ITT",
        "color": "#2ca02c",
    },
}

FEVER_THRESHOLD_F = 100.4
FEVER_HIGH_THRESHOLD_F = 102.2
FEVER_CONFIRM_MIN_GAP_MINUTES = 5
TABLE2_SYMPTOM_LABELS = {
    "Nausea",
    "Abdominal pain",
    "Abdominal cramping",
    "Myalgia (body ache)",
    "Arthralgia (joint pain)",
    "Malaise (general discomfort)",
}
CRAMPING_LABEL = "Abdominal cramping"


def configure_arviz_plot_style() -> None:
    azp.style.use("arviz-variat")
    arviz_base.rcParams["plot.max_subplots"] = 300


def default_dist_plot_kwargs() -> dict[str, Any]:
    return {
        "kind": "hist",
        "backend": "matplotlib",
        "point_estimate": "median",
        "ci_prob": 0.95,
        "visuals": {"title": False},
    }


def _as_bool(value: Any) -> bool:
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "y"}:
            return True
        if lowered in {"0", "false", "no", "n", ""}:
            return False
    return bool(value)


def _as_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def _as_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _decode_slice_from_metadata(metadata: dict[str, Any]) -> Any | None:
    slice_name = str(metadata.get("stan_data__study_slice_name", "")).strip()
    if slice_name != "leave_clinical_participant_out":
        return None
    raw_metadata = str(metadata.get("stan_data__study_slice_metadata_json", "")).strip()
    if not raw_metadata:
        return None
    try:
        payload = json.loads(raw_metadata)
    except json.JSONDecodeError:
        return None
    excluded_pids = payload.get("excluded_pids")
    if not isinstance(excluded_pids, list):
        return None
    return LeaveClinicalParticipantOut(
        excluded_pids=tuple(int(pid) for pid in excluded_pids)
    )


def load_reporting_context(*, outputs_dir: Path) -> dict[str, Any]:
    context_path = outputs_dir / "reports" / "reporting_context.json"
    if not context_path.exists():
        return {}
    try:
        payload = json.loads(context_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}


def load_timeseries_glm_fit_bundle(
    *,
    outputs_dir: Path,
    results_subdir: str | None = None,
    netcdf_path: Path | None = None,
) -> dict[str, Any]:
    if netcdf_path is None and results_subdir is None:
        raise ValueError("Either netcdf_path or results_subdir must be provided")

    if netcdf_path is None:
        assert results_subdir is not None
        results_dir = outputs_dir / "stan_results" / results_subdir
        netcdf_path = results_dir / "timeseries_glm_fit.nc"
    else:
        results_dir = netcdf_path.parent

    summary_path = results_dir / "timeseries_glm_summary.csv"
    if not netcdf_path.exists():
        raise FileNotFoundError(f"Missing fit file: {netcdf_path}")
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing summary file: {summary_path}")

    idata = az.from_netcdf(netcdf_path, engine="h5netcdf")
    metadata = dict(idata.attrs)
    study_slice = _decode_slice_from_metadata(metadata)
    data = TimeseriesGlmModel().build_data(
        outputs_dir=outputs_dir,
        variant=str(metadata.get("variant", "adjud")),
        model_settings=TimeseriesGlmSettings(
            max_study_day=_as_int(metadata.get("max_study_day", 8), 8),
            moderate_to_severe_definition=str(
                metadata.get("moderate_to_severe_definition", "appendix_e_moderate_to_severe")
            ),
            any_shigellosis_definition=str(
                metadata.get("any_shigellosis_definition", "appendix_e_any")
            ),
            endpoint_bin_width_hours=float(metadata.get("endpoint_bin_width_hours", 8.0)),
        ),
        study_slice=study_slice,
    )

    return {
        "results_dir": results_dir,
        "idata": idata,
        "summary": pd.read_csv(summary_path, index_col=0),
        "metadata": metadata,
        "data": data,
    }


def _discover_timeseries_fit_records(*, outputs_dir: Path) -> dict[str, RunRecord]:
    records = discover_runs(
        outputs_dir=outputs_dir, model="timeseries_glm", action="fit"
    )
    selected: dict[str, RunRecord] = {}
    for record in records:
        selected.setdefault("primary", record)
        break
    return selected


def load_timeseries_glm_comparison_fits(
    *, outputs_dir: Path
) -> dict[str, dict[str, Any]]:
    fits: dict[str, dict[str, Any]] = {}

    selected_records = _discover_timeseries_fit_records(outputs_dir=outputs_dir)
    if selected_records:
        for fit_key, fit_display in FIT_DISPLAY.items():
            if fit_key not in selected_records:
                continue
            fits[fit_key] = {
                "label": fit_display["label"],
                "color": fit_display["color"],
                "bundle": load_timeseries_glm_fit_bundle(
                    outputs_dir=outputs_dir,
                    netcdf_path=selected_records[fit_key].netcdf_path,
                ),
            }
        return fits

    legacy_specs: dict[str, str] = {
        "primary": "timeseries_glm",
    }
    for fit_key, results_subdir in legacy_specs.items():
        fit_display = FIT_DISPLAY[fit_key]
        fits[fit_key] = {
            "label": fit_display["label"],
            "color": fit_display["color"],
            "bundle": load_timeseries_glm_fit_bundle(
                outputs_dir=outputs_dir,
                results_subdir=results_subdir,
            ),
        }
    return fits


def load_primary_timeseries_glm_fit(*, outputs_dir: Path) -> dict[str, Any]:
    selected_records = _discover_timeseries_fit_records(outputs_dir=outputs_dir)
    if "primary" in selected_records:
        return load_timeseries_glm_fit_bundle(
            outputs_dir=outputs_dir,
            netcdf_path=selected_records["primary"].netcdf_path,
        )
    return load_timeseries_glm_fit_bundle(
        outputs_dir=outputs_dir,
        results_subdir="timeseries_glm",
    )


def _records_from_manifest(
    *,
    manifest_payload: dict[str, Any],
) -> list[dict[str, Any]]:
    records = manifest_payload.get("records", [])
    if isinstance(records, list):
        return [record for record in records if isinstance(record, dict)]
    return []


def _resolve_manifest_artifact_path(
    *,
    raw_path: str,
    outputs_dir: Path,
) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        raise ValueError("Manifest artifact paths must be relative to outputs_dir")
    return outputs_dir / path


def _resolve_validation_manifest(
    *,
    outputs_dir: Path,
    manifest_path: Path | None,
    run_group_uuid: str | None,
) -> Path | None:
    if manifest_path is not None:
        return manifest_path if manifest_path.exists() else None

    context = load_reporting_context(outputs_dir=outputs_dir)
    validation_context = context.get("validation", {})
    if isinstance(validation_context, dict):
        manifest_from_context = str(validation_context.get("manifest_path", "")).strip()
        if manifest_from_context:
            candidate = Path(manifest_from_context)
            if candidate.exists():
                return candidate

    target_group_uuid = (run_group_uuid or "").strip()
    if target_group_uuid:
        records = discover_runs(
            outputs_dir=outputs_dir,
            model="timeseries_glm",
            action="validate",
        )
        for record in records:
            if str(record.run_group_uuid).strip() != target_group_uuid:
                continue
            candidate = record.netcdf_path.parent.parent / "validation_manifest.json"
            if candidate.exists():
                return candidate

    fallback = (
        outputs_dir
        / "stan_results"
        / "timeseries_glm_validation"
        / "validation_manifest.json"
    )
    if fallback.exists():
        return fallback
    return None


def _validation_fit_key(*, run_kind: str, run_name: str, metadata: dict[str, Any]) -> str:
    prior_profile = str(metadata.get("prior_profile", "")).strip()
    excluded_pid = str(metadata.get("excluded_pid", "")).strip()
    if run_kind == "leave_one_participant_out":
        return f"lopo_{excluded_pid}"
    if run_kind == "prior_sensitivity":
        return f"prior_{prior_profile}"
    return run_name or ""


def _validation_fit_label(*, run_kind: str, run_name: str, metadata: dict[str, Any]) -> str:
    prior_profile = str(metadata.get("prior_profile", "")).strip()
    excluded_pid = str(metadata.get("excluded_pid", "")).strip()
    if run_kind == "leave_one_participant_out":
        return f"LOPO PID {excluded_pid}"
    if run_kind == "prior_sensitivity":
        return f"Prior Profile: {prior_profile}"
    return run_name or "Validation Run"


def _record_from_catalog_run(record: RunRecord) -> dict[str, Any] | None:
    metadata = record.metadata if isinstance(record.metadata, dict) else {}
    run_kind = str(
        metadata.get("validation_kind", metadata.get("run_kind", ""))
    ).strip()
    run_name = record.netcdf_path.parent.name.strip()
    normalized_metadata = dict(metadata)
    if run_kind == "leave_one_participant_out" and "excluded_pid" not in normalized_metadata:
        run_name_parts = run_name.removeprefix("lopo_pid_")
        if run_name_parts.isdigit():
            normalized_metadata["excluded_pid"] = int(run_name_parts)
    if run_kind == "prior_sensitivity" and "prior_profile" not in normalized_metadata:
        prior_profile = run_name.removeprefix("prior_").strip()
        if prior_profile:
            normalized_metadata["prior_profile"] = prior_profile
    if not run_kind:
        if str(normalized_metadata.get("excluded_pid", "")).strip():
            run_kind = "leave_one_participant_out"
        elif str(normalized_metadata.get("prior_profile", "")).strip():
            run_kind = "prior_sensitivity"
    fit_key = _validation_fit_key(
        run_kind=run_kind,
        run_name=run_name,
        metadata=normalized_metadata,
    )
    if not fit_key:
        return None
    return {
        "run_kind": run_kind,
        "run_name": run_name,
        "output_dir": str(record.netcdf_path.parent),
        "summary_path": str(record.netcdf_path.parent / "timeseries_glm_summary.csv"),
        "diagnose_path": str(record.netcdf_path.parent / "timeseries_glm_diagnose.txt"),
        "netcdf_path": str(record.netcdf_path),
        "fit_uuid": record.fit_uuid,
        "run_group_uuid": record.run_group_uuid,
        "metadata": normalized_metadata,
    }


def _load_validation_fits_from_records(
    *,
    outputs_dir: Path,
    records: list[dict[str, Any]],
    manifest_path: Path | None,
    run_group_uuid: str,
) -> dict[str, Any]:
    fits: dict[str, dict[str, Any]] = {}
    missing_netcdf_paths: list[str] = []
    skipped_load_errors: list[dict[str, str]] = []
    for record in records:
        netcdf_path_raw = str(record.get("netcdf_path", "")).strip()
        if not netcdf_path_raw:
            continue
        if manifest_path is None:
            netcdf_path = Path(netcdf_path_raw)
        else:
            netcdf_path = _resolve_manifest_artifact_path(
                raw_path=netcdf_path_raw,
                outputs_dir=outputs_dir,
            )
        if not netcdf_path.exists():
            missing_netcdf_paths.append(str(netcdf_path))
            continue

        run_kind = str(record.get("run_kind", "")).strip()
        run_name = str(record.get("run_name", "")).strip()
        metadata = record.get("metadata", {})
        if not isinstance(metadata, dict):
            metadata = {}

        key = _validation_fit_key(run_kind=run_kind, run_name=run_name, metadata=metadata)
        if not key or key in fits:
            continue
        label = _validation_fit_label(
            run_kind=run_kind,
            run_name=run_name,
            metadata=metadata,
        )

        try:
            bundle = load_timeseries_glm_fit_bundle(
                outputs_dir=outputs_dir,
                netcdf_path=netcdf_path,
            )
        except Exception as exc:
            skipped_load_errors.append(
                {
                    "run_name": run_name,
                    "netcdf_path": str(netcdf_path),
                    "error": str(exc),
                }
            )
            continue

        fits[key] = {
            "label": label,
            "color": "#1f77b4",
            "run_kind": run_kind,
            "run_name": run_name,
            "metadata": metadata,
            "bundle": bundle,
        }

    return {
        "manifest_path": manifest_path,
        "run_group_uuid": run_group_uuid,
        "records": records,
        "fits": fits,
        "record_count": len(records),
        "loaded_fit_count": len(fits),
        "missing_netcdf_paths": missing_netcdf_paths,
        "skipped_load_errors": skipped_load_errors,
    }


def load_timeseries_glm_validation_fits(
    *,
    outputs_dir: Path,
    manifest_path: Path | None = None,
    run_group_uuid: str | None = None,
) -> dict[str, Any]:
    if manifest_path is not None:
        resolved_manifest_path = _resolve_validation_manifest(
            outputs_dir=outputs_dir,
            manifest_path=manifest_path,
            run_group_uuid=run_group_uuid,
        )
        if resolved_manifest_path is None:
            return {
                "manifest_path": None,
                "run_group_uuid": "",
                "records": [],
                "fits": {},
            }

        payload = json.loads(resolved_manifest_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError(
                f"Validation manifest must be a JSON object: {resolved_manifest_path}"
            )
        records = _records_from_manifest(manifest_payload=payload)
        return _load_validation_fits_from_records(
            outputs_dir=outputs_dir,
            records=records,
            manifest_path=resolved_manifest_path,
            run_group_uuid=str(payload.get("run_group_uuid", "")).strip(),
        )

    target_group_uuid = (run_group_uuid or "").strip()
    catalog_records = discover_runs(
        outputs_dir=outputs_dir,
        model="timeseries_glm",
        action="validate",
    )
    selected_records: list[dict[str, Any]] = []
    for catalog_record in catalog_records:
        if target_group_uuid and str(catalog_record.run_group_uuid).strip() != target_group_uuid:
            continue
        normalized_record = _record_from_catalog_run(catalog_record)
        if normalized_record is None:
            continue
        fit_key = _validation_fit_key(
            run_kind=str(normalized_record.get("run_kind", "")).strip(),
            run_name=str(normalized_record.get("run_name", "")).strip(),
            metadata=normalized_record.get("metadata", {}),
        )
        if not fit_key:
            continue
        if any(
            _validation_fit_key(
                run_kind=str(existing.get("run_kind", "")).strip(),
                run_name=str(existing.get("run_name", "")).strip(),
                metadata=existing.get("metadata", {}),
            )
            == fit_key
            for existing in selected_records
        ):
            continue
        selected_records.append(normalized_record)

    unique_run_groups = {
        str(record.get("run_group_uuid", "")).strip()
        for record in selected_records
        if str(record.get("run_group_uuid", "")).strip()
    }
    resolved_run_group_uuid = target_group_uuid
    if not resolved_run_group_uuid:
        if len(unique_run_groups) == 1:
            resolved_run_group_uuid = next(iter(unique_run_groups))
        elif len(unique_run_groups) > 1:
            resolved_run_group_uuid = "multiple"

    return _load_validation_fits_from_records(
        outputs_dir=outputs_dir,
        records=selected_records,
        manifest_path=None,
        run_group_uuid=resolved_run_group_uuid,
    )


def _validation_summary_paths(*, validation_root: Path) -> dict[str, Path]:
    return {
        "prior_sensitivity": validation_root / "validation_prior_sensitivity_summary.csv",
        "lopo": validation_root / "validation_lopo_summary.csv",
    }


def build_timeseries_glm_validation_summaries(
    *, outputs_dir: Path, manifest_path: Path | None = None, run_group_uuid: str | None = None
) -> dict[str, Any]:
    resolved_manifest_path = _resolve_validation_manifest(
        outputs_dir=outputs_dir,
        manifest_path=manifest_path,
        run_group_uuid=run_group_uuid,
    )
    if resolved_manifest_path is None:
        return {"manifest_path": None, "validation_root": None, "prior_sensitivity": pd.DataFrame(), "lopo": pd.DataFrame()}

    payload = json.loads(resolved_manifest_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Validation manifest must be a JSON object: {resolved_manifest_path}")
    records = _records_from_manifest(manifest_payload=payload)
    validation_root = resolved_manifest_path.parent
    summary_paths = _validation_summary_paths(validation_root=validation_root)

    manifest_mtime = resolved_manifest_path.stat().st_mtime
    if all(path.exists() and path.stat().st_mtime >= manifest_mtime for path in summary_paths.values()):
        return {
            "manifest_path": resolved_manifest_path,
            "validation_root": validation_root,
            "prior_sensitivity": pd.read_csv(summary_paths["prior_sensitivity"]),
            "lopo": pd.read_csv(summary_paths["lopo"]),
        }

    prior_rows: list[dict[str, Any]] = []
    lopo_rows: list[dict[str, Any]] = []
    for record in records:
        run_kind = str(record.get("run_kind", "")).strip()
        netcdf_path_raw = str(record.get("netcdf_path", "")).strip()
        if not netcdf_path_raw:
            continue
        netcdf_path = _resolve_manifest_artifact_path(
            raw_path=netcdf_path_raw,
            outputs_dir=outputs_dir,
        )
        if not netcdf_path.exists():
            continue
        bundle = load_timeseries_glm_fit_bundle(outputs_dir=outputs_dir, netcdf_path=netcdf_path)
        idata = bundle["idata"]
        metadata = record.get("metadata", {})
        if not isinstance(metadata, dict):
            metadata = {}
        fit_te = np.asarray(idata.posterior["treatment_effects_full"].values, dtype=float)
        fit_te = fit_te.reshape(-1, fit_te.shape[-1])
        if run_kind == "prior_sensitivity":
            prior_profile = str(metadata.get("prior_profile", ""))
            prior_mean = bundle["metadata"].get(
                "stan_data__prior_treatment_effect_mean",
                bundle["metadata"].get("prior_treatment_effect_mean", ""),
            )
            day_labels = np.asarray(bundle["data"]["day_raw_values"], dtype=int)
            for day_idx, day_label in enumerate(day_labels.tolist()):
                day_draws = fit_te[:, day_idx]
                prior_rows.append(
                    {
                        "run_name": str(record.get("run_name", "")),
                        "prior_profile": prior_profile,
                        "prior_treatment_effect_mean": float(prior_mean),
                        "study_day": int(day_label),
                        "mean": float(np.mean(day_draws)),
                        "q025": float(np.quantile(day_draws, 0.025)),
                        "q975": float(np.quantile(day_draws, 0.975)),
                    }
                )
        elif run_kind == "leave_one_participant_out":
            fit_draws = fit_te[:, 2:].mean(axis=1) if fit_te.shape[1] > 2 else fit_te.mean(axis=1)
            excluded_pid = metadata.get("excluded_pid", "")
            lopo_rows.append(
                {
                    "excluded_pid": int(excluded_pid),
                    "mean": float(np.mean(fit_draws)),
                    "q025": float(np.quantile(fit_draws, 0.025)),
                    "q975": float(np.quantile(fit_draws, 0.975)),
                }
            )

    prior_df = pd.DataFrame(prior_rows)
    lopo_df = pd.DataFrame(lopo_rows)
    prior_df.to_csv(summary_paths["prior_sensitivity"], index=False)
    lopo_df.to_csv(summary_paths["lopo"], index=False)
    return {
        "manifest_path": resolved_manifest_path,
        "validation_root": validation_root,
        "prior_sensitivity": prior_df,
        "lopo": lopo_df,
    }


def posterior_2d(idata: Any, var_name: str) -> np.ndarray:
    vals = np.asarray(idata.posterior[var_name].values)
    return vals.reshape(-1, vals.shape[-1])


def posterior_nd(idata: Any, var_name: str) -> np.ndarray:
    vals = np.asarray(idata.posterior[var_name].values)
    if vals.ndim < 2:
        return vals
    return vals.reshape(-1, *vals.shape[2:])


def _load_exported_severity_draws(
    *,
    idata: Any,
    var_name: str,
    n_days: int,
    n_participants: int,
) -> np.ndarray | None:
    if var_name not in idata.posterior:
        return None
    draws = np.asarray(posterior_nd(idata, var_name), dtype=float)
    if draws.ndim != 3 or draws.shape[1:] != (n_days, n_participants):
        raise ValueError(
            f"Unexpected {var_name} shape {draws.shape}; expected "
            f"(draws, {n_days}, {n_participants})"
        )
    return draws


def _assemble_day_effect_draws(
    *,
    idata: Any,
    draws_n: int,
    t_days: int,
    n_control: int,
    n_treatment: int,
    control_var_name: str,
    treatment_var_name: str,
) -> np.ndarray:
    z_day = np.zeros((draws_n, t_days, n_control + n_treatment), dtype=float)
    if t_days <= 0:
        return z_day

    z_day_control = np.asarray(posterior_nd(idata, control_var_name), dtype=float)
    z_day_treatment = np.asarray(posterior_nd(idata, treatment_var_name), dtype=float)

    if z_day_control.shape == (draws_n, t_days, n_control):
        z_day_control_tn = z_day_control
    elif z_day_control.shape == (draws_n, n_control, t_days):
        z_day_control_tn = np.transpose(z_day_control, (0, 2, 1))
    else:
        raise ValueError(f"Unexpected {control_var_name} shape")

    if z_day_treatment.shape == (draws_n, t_days, n_treatment):
        z_day_treatment_tn = z_day_treatment
    elif z_day_treatment.shape == (draws_n, n_treatment, t_days):
        z_day_treatment_tn = np.transpose(z_day_treatment, (0, 2, 1))
    else:
        raise ValueError(f"Unexpected {treatment_var_name} shape")

    z_day[:, :, :n_control] = z_day_control_tn
    z_day[:, :, n_control:] = z_day_treatment_tn
    return z_day


def _reconstruct_latent_process_draws(
    *,
    idata: Any,
    data: dict[str, Any],
    mean_var_name: str,
    treatment_var_name: str,
    participant_sigma_var_name: str,
    day_sigma_var_name: str,
    participant_control_var_name: str,
    participant_treatment_var_name: str,
    day_control_var_name: str,
    day_treatment_var_name: str,
) -> np.ndarray:
    n_participants = int(data["N"])
    n_days = int(data["D"])
    t_days = max(n_days - 2, 0)
    n_control = int(data.get("N_control", 0))
    n_treatment = int(data.get("N_treatment", 0))
    treatment = np.asarray(data["treatment"], dtype=int)
    treatment_centered = treatment.astype(float) - 0.5

    mean_draws = np.asarray(posterior_nd(idata, mean_var_name), dtype=float)
    treatment_effect_raw = np.asarray(posterior_nd(idata, treatment_var_name), dtype=float)
    participant_sigma_draws = np.asarray(
        posterior_nd(idata, participant_sigma_var_name), dtype=float
    ).reshape(-1)
    day_sigma_draws = np.asarray(
        posterior_nd(idata, day_sigma_var_name), dtype=float
    ).reshape(-1)

    draws_n = int(mean_draws.shape[0])
    if mean_draws.shape[1] != n_days:
        raise ValueError(f"{mean_var_name} day dimension does not match data D")
    if treatment_effect_raw.ndim == 1:
        treatment_effect_draws = np.repeat(treatment_effect_raw[:, None], n_days, axis=1)
    else:
        treatment_effect_draws = treatment_effect_raw
    if treatment_effect_draws.shape != mean_draws.shape:
        raise ValueError(f"{treatment_var_name} shape must match {mean_var_name}")

    z_participant_control = np.asarray(
        posterior_nd(idata, participant_control_var_name), dtype=float
    )
    z_participant_treatment = np.asarray(
        posterior_nd(idata, participant_treatment_var_name), dtype=float
    )
    if z_participant_control.shape != (draws_n, n_control):
        raise ValueError(f"Unexpected {participant_control_var_name} shape")
    if z_participant_treatment.shape != (draws_n, n_treatment):
        raise ValueError(f"Unexpected {participant_treatment_var_name} shape")

    z_participant = np.zeros((draws_n, n_participants), dtype=float)
    z_participant[:, :n_control] = z_participant_control
    z_participant[:, n_control:] = z_participant_treatment

    z_day = _assemble_day_effect_draws(
        idata=idata,
        draws_n=draws_n,
        t_days=t_days,
        n_control=n_control,
        n_treatment=n_treatment,
        control_var_name=day_control_var_name,
        treatment_var_name=day_treatment_var_name,
    )

    participant_draws = np.zeros((draws_n, n_days, n_participants), dtype=float)
    for day_pos in range(n_days):
        day_draws = (
            mean_draws[:, day_pos][:, None]
            + treatment_effect_draws[:, day_pos][:, None] * treatment_centered[None, :]
        )

        if day_pos >= 2 and t_days > 0:
            day_draws = (
                day_draws
                + participant_sigma_draws[:, None] * z_participant
                + day_sigma_draws[:, None] * z_day[:, day_pos - 2, :]
            )
        participant_draws[:, day_pos, :] = day_draws

    return participant_draws


def _arm_mean_draws_from_centered_treatment(
    *,
    idata: Any,
    mean_var_name: str,
    treatment_var_name: str,
    n_days: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean_draws = np.asarray(posterior_nd(idata, mean_var_name), dtype=float)
    treatment_effect_raw = np.asarray(posterior_nd(idata, treatment_var_name), dtype=float)
    if mean_draws.shape[1] != n_days:
        raise ValueError(f"{mean_var_name} day dimension does not match data D")
    if treatment_effect_raw.ndim == 1:
        treatment_effect_draws = np.repeat(treatment_effect_raw[:, None], n_days, axis=1)
    else:
        treatment_effect_draws = treatment_effect_raw
    if treatment_effect_draws.shape != mean_draws.shape:
        raise ValueError(f"{treatment_var_name} shape must match {mean_var_name}")

    control_mean_draws = mean_draws - 0.5 * treatment_effect_draws
    treatment_mean_draws = mean_draws + 0.5 * treatment_effect_draws
    return control_mean_draws, treatment_mean_draws, treatment_effect_draws


def build_severity_participant_draws(
    *, idata: Any, data: dict[str, Any]
) -> dict[str, Any]:
    n_participants = int(data["N"])
    n_days = int(data["D"])
    n_control = int(data.get("N_control", 0))
    n_treatment = int(data.get("N_treatment", 0))
    if n_control + n_treatment != n_participants:
        raise ValueError(
            "N_control + N_treatment must equal N for severity reconstruction"
        )

    treatment = np.asarray(data["treatment"], dtype=int)
    if treatment.shape[0] != n_participants:
        raise ValueError("treatment vector length does not match N")
    severity_control_mean_draws, severity_treatment_mean_draws, treatment_effect_draws = (
        _arm_mean_draws_from_centered_treatment(
            idata=idata,
            mean_var_name="severity_mean",
            treatment_var_name="treatment_effects_full",
            n_days=n_days,
        )
    )
    severity_participant_draws = _load_exported_severity_draws(
        idata=idata,
        var_name="severity",
        n_days=n_days,
        n_participants=n_participants,
    )
    if severity_participant_draws is None:
        severity_participant_draws = _reconstruct_latent_process_draws(
            idata=idata,
            data=data,
            mean_var_name="severity_mean",
            treatment_var_name="treatment_effects_full",
            participant_sigma_var_name="severity_sigma",
            day_sigma_var_name="day_residual_sigma",
            participant_control_var_name="z_participant_control_raw",
            participant_treatment_var_name="z_participant_treatment_raw",
            day_control_var_name="z_day_control_raw",
            day_treatment_var_name="z_day_treatment_raw",
        )
    draws_n = int(severity_participant_draws.shape[0])
    severity_control_gcomp_participant_draws = _load_exported_severity_draws(
        idata=idata,
        var_name="severity_control_gcomp",
        n_days=n_days,
        n_participants=n_participants,
    )
    severity_treatment_gcomp_participant_draws = _load_exported_severity_draws(
        idata=idata,
        var_name="severity_treatment_gcomp",
        n_days=n_days,
        n_participants=n_participants,
    )

    fever_severity_participant_draws: np.ndarray | None = None
    fever_required_vars = {
        "fever_severity_mean",
        "fever_treatment_effects_full",
        "fever_severity_sigma",
        "fever_day_residual_sigma",
        "z_fever_participant_control_raw",
        "z_fever_participant_treatment_raw",
        "z_fever_day_control_raw",
        "z_fever_day_treatment_raw",
    }
    if all(var_name in idata.posterior for var_name in fever_required_vars):
        fever_severity_participant_draws = _reconstruct_latent_process_draws(
            idata=idata,
            data=data,
            mean_var_name="fever_severity_mean",
            treatment_var_name="fever_treatment_effects_full",
            participant_sigma_var_name="fever_severity_sigma",
            day_sigma_var_name="fever_day_residual_sigma",
            participant_control_var_name="z_fever_participant_control_raw",
            participant_treatment_var_name="z_fever_participant_treatment_raw",
            day_control_var_name="z_fever_day_control_raw",
            day_treatment_var_name="z_fever_day_treatment_raw",
        )

    day_raw_values = np.asarray(data.get("day_raw_values", []), dtype=int)
    if day_raw_values.shape[0] == n_days:
        day_labels = day_raw_values
    else:
        day_labels = np.arange(1, n_days + 1)

    return {
        "severity_participant_draws": severity_participant_draws,
        "severity_control_mean_draws": severity_control_mean_draws,
        "severity_treatment_mean_draws": severity_treatment_mean_draws,
        "severity_treatment_effect_draws": treatment_effect_draws,
        "severity_control_gcomp_participant_draws": severity_control_gcomp_participant_draws,
        "severity_treatment_gcomp_participant_draws": severity_treatment_gcomp_participant_draws,
        "fever_severity_participant_draws": fever_severity_participant_draws,
        "day_labels": day_labels,
        "treatment": treatment,
        "draws_n": draws_n,
        "n_days": n_days,
        "n_participants": n_participants,
    }


def posterior_predictive_1d(idata: Any, var_name: str) -> np.ndarray:
    vals = np.asarray(_predictive_values(idata, var_name))
    return vals.reshape(-1)


def posterior_predictive_2d(idata: Any, var_name: str) -> np.ndarray:
    vals = np.asarray(_predictive_values(idata, var_name))
    return vals.reshape(-1, vals.shape[-1])


def _predictive_values(idata: Any, var_name: str) -> Any:
    candidate_names = [var_name]
    if var_name.endswith("_rep"):
        candidate_names.append(var_name.removesuffix("_rep"))
    else:
        candidate_names.append(f"{var_name}_rep")

    if hasattr(idata, "posterior_predictive"):
        for candidate in candidate_names:
            if candidate in idata.posterior_predictive:
                return idata.posterior_predictive[candidate].values
    if hasattr(idata, "posterior"):
        for candidate in candidate_names:
            if candidate in idata.posterior:
                return idata.posterior[candidate].values
    raise KeyError(
        f"Variable '{var_name}' not found in posterior_predictive or posterior."
    )


def scalar_draws_dataset(
    draws: np.ndarray, *, var_name: str = "contrast"
) -> xr.Dataset:
    flat = np.asarray(draws).reshape(-1)
    return xr.Dataset({var_name: xr.DataArray(flat[None, :], dims=("chain", "draw"))})


def summarize_draws(draws: np.ndarray) -> dict[str, float]:
    flat = np.asarray(draws).reshape(-1)
    p_negative = float((flat < 0).mean())
    return {
        "mean": float(np.mean(flat)),
        "median": float(np.median(flat)),
        "q025": float(np.quantile(flat, 0.025)),
        "q975": float(np.quantile(flat, 0.975)),
        "pd": max(p_negative, 1.0 - p_negative),
    }


def observed_endpoint_duration_table(
    data_dict: dict[str, Any], endpoint_prefix: str
) -> pd.DataFrame:
    participant_count = int(data_dict.get("N", 0))
    durations = np.zeros(participant_count, dtype=float)
    chunk_count = int(data_dict.get(f"C_{endpoint_prefix}", 0))
    if participant_count <= 0:
        return pd.DataFrame()
    if chunk_count <= 0:
        return pd.DataFrame(
            {
                "participant_id": data_dict.get(
                    "participant_pid_values", np.arange(1, participant_count + 1)
                ),
                "observed_duration_hours": durations,
            }
        )

    chunk_pid = np.asarray(data_dict.get(f"{endpoint_prefix}_chunk_pid", []), dtype=int)
    chunk_width = np.asarray(
        data_dict.get(f"{endpoint_prefix}_chunk_width_hours", []),
        dtype=float,
    )
    if chunk_pid.shape[0] != chunk_count:
        return pd.DataFrame(
            {
                "participant_id": data_dict.get(
                    "participant_pid_values", np.arange(1, participant_count + 1)
                ),
                "observed_duration_hours": durations,
            }
        )
    if chunk_width.shape[0] != chunk_count:
        chunk_width = np.ones(chunk_count, dtype=float)

    onset_idx = set(
        int(v) for v in data_dict.get(f"{endpoint_prefix}_on_event_idx", [])
    )
    offset_idx = set(
        int(v) for v in data_dict.get(f"{endpoint_prefix}_off_event_idx", [])
    )

    previous_pid = int(chunk_pid[0])
    endpoint_state = 0
    for c in range(chunk_count):
        chunk_id_1_based = c + 1
        pid = int(chunk_pid[c])
        if pid != previous_pid:
            endpoint_state = 0
            previous_pid = pid
        if endpoint_state == 0 and chunk_id_1_based in onset_idx:
            endpoint_state = 1
        elif endpoint_state == 1 and chunk_id_1_based in offset_idx:
            endpoint_state = 0
        if 1 <= pid <= participant_count:
            durations[pid - 1] += float(endpoint_state) * float(chunk_width[c])

    participant_pid_values = data_dict.get("participant_pid_values")
    if (
        participant_pid_values is None
        or len(participant_pid_values) != participant_count
    ):
        participant_pid_values = np.arange(1, participant_count + 1)

    return pd.DataFrame(
        {
            "participant_id": np.asarray(participant_pid_values, dtype=int),
            "observed_duration_hours": durations,
        }
    )


def build_canonical_observed_durations(
    *,
    outputs_dir: Path,
    variant: str,
    participant_ids: np.ndarray,
    treatment_assignment: dict[int, int],
) -> dict[str, pd.DataFrame]:
    dataset = load_shigactive_study_dataset(outputs_dir=outputs_dir, variant=variant)
    endpoint_df = dataset.endpoint_dataframe.copy()

    bin_width_hours = 1.0

    pid_to_idx = {int(pid): idx for idx, pid in enumerate(participant_ids.tolist())}
    endpoint_df["pid"] = (
        pd.to_numeric(endpoint_df["pid"], errors="coerce").fillna(0).astype(int)
    )
    endpoint_df = endpoint_df[endpoint_df["pid"].isin(pid_to_idx)].copy()

    participant_table = (
        endpoint_df.groupby("pid", as_index=False)
        .agg(
            observed_modsev_hours=(
                "appendix_e_moderate_to_severe",
                lambda x: int(x.sum()) * bin_width_hours,
            ),
            observed_any_hours=(
                "appendix_e_any",
                lambda x: int(x.sum()) * bin_width_hours,
            ),
        )
        .rename(columns={"pid": "participant_id"})
    )

    missing_pids = set(participant_ids.tolist()) - set(
        participant_table["participant_id"].tolist()
    )
    if missing_pids:
        missing_df = pd.DataFrame(
            {
                "participant_id": list(missing_pids),
                "observed_modsev_hours": 0.0,
                "observed_any_hours": 0.0,
            }
        )
        participant_table = pd.concat(
            [participant_table, missing_df], ignore_index=True
        )

    participant_table["arm"] = [
        int(treatment_assignment[int(pid)])
        for pid in participant_table["participant_id"].tolist()
    ]
    participant_table = participant_table.sort_values("participant_id").reset_index(
        drop=True
    )

    arm_table = participant_table.groupby("arm", as_index=False).agg(
        observed_modsev_hours=("observed_modsev_hours", "mean"),
        observed_any_hours=("observed_any_hours", "mean"),
    )
    return {
        "participant": participant_table,
        "modsev": participant_table[["participant_id", "observed_modsev_hours"]].rename(
            columns={"observed_modsev_hours": "observed_duration_hours"}
        ),
        "any": participant_table[["participant_id", "observed_any_hours"]].rename(
            columns={"observed_any_hours": "observed_duration_hours"}
        ),
        "arm": arm_table,
    }


def simulation_arm_draws_by_endpoint(
    arm_df: pd.DataFrame, column_name: str
) -> pd.DataFrame:
    if arm_df.empty:
        return pd.DataFrame()
    wide = (
        arm_df[["draw", "arm", column_name]]
        .pivot(index="draw", columns="arm", values=column_name)
        .rename(columns={0: "placebo", 1: "treatment"})
        .reset_index()
    )
    if {"placebo", "treatment"}.issubset(wide.columns):
        wide["contrast_treatment_minus_placebo"] = wide["treatment"] - wide["placebo"]
    return wide


def build_simulation_contrast_summary(
    modsev_arm_draws: pd.DataFrame,
    any_arm_draws: pd.DataFrame,
    observed_modsev_df: pd.DataFrame | None = None,
    observed_any_df: pd.DataFrame | None = None,
    treatment_assignment: dict[int, int] | None = None,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    def get_obs_mean(obs_df: pd.DataFrame, arm_val: int | None) -> float:
        if obs_df is None or obs_df.empty or treatment_assignment is None:
            return np.nan
        df = obs_df.copy()
        df["arm"] = df["participant_id"].map(treatment_assignment)
        if arm_val is not None:
            df = df[df["arm"] == arm_val]
        return float(df["observed_duration_hours"].mean()) if not df.empty else np.nan

    for endpoint_label, draw_df, obs_df in [
        ("Appendix E moderate/severe duration", modsev_arm_draws, observed_modsev_df),
        ("Appendix E any duration", any_arm_draws, observed_any_df),
    ]:
        if draw_df.empty:
            continue

        obs_placebo = get_obs_mean(obs_df, 0)
        obs_treatment = get_obs_mean(obs_df, 1)
        obs_contrast = (
            (obs_treatment - obs_placebo)
            if not (np.isnan(obs_treatment) or np.isnan(obs_placebo))
            else np.nan
        )

        for quantity_label, column_name, obs_val in [
            ("Placebo", "placebo", obs_placebo),
            ("Treatment", "treatment", obs_treatment),
            ("Treatment - Placebo", "contrast_treatment_minus_placebo", obs_contrast),
        ]:
            if column_name not in draw_df:
                continue
            draws = draw_df[column_name].to_numpy(dtype=float)
            stats = summarize_draws(draws)
            row = {
                "endpoint": endpoint_label,
                "quantity": quantity_label,
                "observed_hours": obs_val,
                "posterior_mean": stats["mean"],
                "posterior_median": stats["median"],
                "posterior_q025": stats["q025"],
                "posterior_q975": stats["q975"],
                "p_lt_zero": np.nan,
                "p_gt_zero": np.nan,
            }
            if column_name == "contrast_treatment_minus_placebo":
                row["p_lt_zero"] = float(np.mean(draws < 0.0))
                row["p_gt_zero"] = float(np.mean(draws > 0.0))
            rows.append(row)
    summary = pd.DataFrame(rows)
    if not summary.empty:
        numeric_cols = [
            "observed_hours",
            "posterior_mean",
            "posterior_median",
            "posterior_q025",
            "posterior_q975",
            "p_lt_zero",
            "p_gt_zero",
        ]
        summary[numeric_cols] = summary[numeric_cols].round(3)
    return summary


def build_simulation_participant_duration_comparison(
    participant_df: pd.DataFrame,
    observed_df: pd.DataFrame,
) -> pd.DataFrame:
    if participant_df.empty:
        return pd.DataFrame()
    participant_sim_summary = participant_df.groupby(
        ["participant_id", "arm"], as_index=False
    ).agg(
        sim_modsev_mean=(
            "duration_appendix_e_moderate_to_severe_mean_hours",
            "mean",
        ),
        sim_modsev_q025=(
            "duration_appendix_e_moderate_to_severe_mean_hours",
            lambda x: float(np.quantile(x, 0.025)),
        ),
        sim_modsev_q975=(
            "duration_appendix_e_moderate_to_severe_mean_hours",
            lambda x: float(np.quantile(x, 0.975)),
        ),
        sim_any_mean=("duration_appendix_e_any_mean_hours", "mean"),
        sim_any_q025=(
            "duration_appendix_e_any_mean_hours",
            lambda x: float(np.quantile(x, 0.025)),
        ),
        sim_any_q975=(
            "duration_appendix_e_any_mean_hours",
            lambda x: float(np.quantile(x, 0.975)),
        ),
    )
    observed_duration_df = observed_df.copy()
    comparison = participant_sim_summary.merge(
        observed_duration_df,
        on="participant_id",
        how="left",
    )
    comparison["arm_label"] = (
        comparison["arm_x"].map({0: "Placebo", 1: "Treatment"})
        if "arm_x" in comparison.columns
        else comparison["arm"].map({0: "Placebo", 1: "Treatment"})
    )

    if "arm_x" in comparison.columns:
        comparison = comparison.drop(columns=["arm_y", "arm_x"])
    else:
        comparison = comparison.drop(columns=["arm"])

    comparison = comparison[
        [
            "participant_id",
            "arm_label",
            "observed_modsev_hours",
            "sim_modsev_mean",
            "sim_modsev_q025",
            "sim_modsev_q975",
            "observed_any_hours",
            "sim_any_mean",
            "sim_any_q025",
            "sim_any_q975",
        ]
    ].sort_values(["arm_label", "participant_id"], kind="stable")
    numeric_cols = [
        "observed_modsev_hours",
        "sim_modsev_mean",
        "sim_modsev_q025",
        "sim_modsev_q975",
        "observed_any_hours",
        "sim_any_mean",
        "sim_any_q025",
        "sim_any_q975",
    ]
    comparison[numeric_cols] = comparison[numeric_cols].round(3)
    return comparison


def load_latest_timeseries_glm_simulation(*, outputs_dir: Path) -> dict[str, Any]:
    sim_root = outputs_dir / "stan_results" / "timeseries_glm_simulation"
    if not sim_root.exists():
        return {
            "manifest_path": "",
            "manifest": {},
            "tables": {},
        }

    manifests = sorted(sim_root.glob("sim-*/simulation_manifest.json"), reverse=True)
    if not manifests:
        return {
            "manifest_path": "",
            "manifest": {},
            "tables": {},
        }

    manifest_path = manifests[0]
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    artifacts = payload.get("artifacts", {}) if isinstance(payload, dict) else {}
    if not isinstance(artifacts, dict):
        artifacts = {}

    tables: dict[str, pd.DataFrame] = {}
    for key in [
        "simulated_participant_draw_summary",
        "simulated_arm_draw_summary",
        "observed_participant_duration_summary",
    ]:
        raw_path = str(artifacts.get(key, "")).strip()
        if not raw_path:
            continue
        candidate = _resolve_manifest_artifact_path(
            raw_path=raw_path,
            outputs_dir=outputs_dir,
        )
        if candidate.exists():
            tables[key] = pd.read_parquet(candidate)

    return {
        "manifest_path": str(manifest_path),
        "manifest": payload,
        "tables": tables,
    }
