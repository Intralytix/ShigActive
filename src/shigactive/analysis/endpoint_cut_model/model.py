from __future__ import annotations

import concurrent.futures
import json
from pathlib import Path
import re
import shutil
from typing import Any
import uuid

import arviz as az
import numpy as np
import pandas as pd
import xarray as xr

from shigactive.analysis.base import ShigActiveModel
from shigactive.analysis.posterior_thinning import (
    PreparedPosteriorSource,
    posterior_csv_files_from_metadata,
    prepare_posterior_source,
    select_positions_from_source,
    select_posterior_draw_positions,
)
from shigactive.analysis.stan import (
    RunArtifacts,
    posterior_predictive_vars,
    run_stan_sampling,
    sanitize_netcdf_attrs,
    split_constant_data_and_attrs,
    write_netcdf_compressed,
)
from shigactive.munging.endpoint_process import resolve_endpoint_column
from shigactive.munging.endpoint_time_fraction import (
    build_confirmed_fever39_48h_day_matrix,
    build_exact_endpoint_day_matrices,
)
from shigactive.munging.stool_tables import raise_if_day_zero
from shigactive.study.dataset import ShigActiveStudyDataset, load_shigactive_study_dataset
from shigactive.workflow import ActionResult, ModelExecutionContext


class EndpointCutModel(ShigActiveModel):
    """Orchestrator for the endpoint_cut_model cut-posterior duration model."""

    name = "endpoint_cut_model"
    settings_key = "endpoint_cut_model"
    DURATION_SIM_EPS = 1e-9
    DEFAULT_PRIORS: dict[str, float] = {
        "prior_alpha_on_mean": -4.0,
        "prior_alpha_on_sd": 2.0,
        "prior_alpha_on_treatment_sd": 0.5,
        "prior_beta_on_mean": 0.0,
        "prior_beta_on_sd": 1.5,
        "prior_alpha_off_mean": -3.0,
        "prior_alpha_off_sd": 2.0,
        "prior_alpha_off_treatment_sd": 0.5,
        "prior_beta_off_mean": 0.0,
        "prior_beta_off_sd": 1.5,
    }

    @classmethod
    def posterior_stan_file(cls) -> Path:
        return cls.stan_path("endpoint_cut_model.stan")

    @staticmethod
    def _artifacts_to_paths(artifacts: RunArtifacts) -> list[Path]:
        paths: list[Path] = []
        if artifacts.netcdf_path is not None:
            paths.append(artifacts.netcdf_path)
        if artifacts.summary_path is not None:
            paths.append(artifacts.summary_path)
        if artifacts.diagnose_path is not None:
            paths.append(artifacts.diagnose_path)
        if artifacts.prior_diagnose_path is not None:
            paths.append(artifacts.prior_diagnose_path)
        paths.extend(artifacts.profile_summary_paths)
        return paths

    @staticmethod
    def _endpoint_token(endpoint_definition: str) -> str:
        token = "".join(
            character if character.isalnum() else "_"
            for character in endpoint_definition.strip().lower()
        ).strip("_")
        return token or "endpoint"

    @staticmethod
    def _definition_root(
        *,
        outputs_dir: Path,
        endpoint_definition: str,
        output_tag: str = "",
    ) -> Path:
        tag = str(output_tag).strip().lower()
        if tag:
            tag_token = "".join(
                character if character.isalnum() else "_" for character in tag
            ).strip("_")
            prefix = f"endpoint_cut_model_{tag_token}"
        else:
            prefix = "endpoint_cut_model"
        return (
            outputs_dir
            / "stan_results"
            / f"{prefix}_{EndpointCutModel._endpoint_token(endpoint_definition)}"
        )

    @classmethod
    def definition_root(
        cls,
        *,
        outputs_dir: Path,
        endpoint_definition: str,
        output_tag: str = "",
    ) -> Path:
        return cls._definition_root(
            outputs_dir=outputs_dir,
            endpoint_definition=endpoint_definition,
            output_tag=output_tag,
        )

    @classmethod
    def load_latest_duration_bundle(
        cls,
        *,
        outputs_dir: Path,
        endpoint_definition: str,
        output_suffix: str = "_gcomp",
    ) -> dict[str, Any]:
        token = cls._endpoint_token(endpoint_definition)
        manifest_paths = sorted(
            (outputs_dir / "stan_results").glob(
                f"endpoint_cut_model*_{token}/cut_manifest_combined.json"
            ),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        if not manifest_paths:
            raise FileNotFoundError(
                "Could not find endpoint_cut_model combined manifest for "
                f"endpoint_definition={endpoint_definition!r}"
            )

        manifest_path = manifest_paths[0]
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise ValueError(f"Invalid combined manifest at {manifest_path}")

        definition_root = manifest_path.parent
        suffix = str(output_suffix)
        duration_csv_path = definition_root / f"cut_duration_working_posterior{suffix}.csv"
        duration_summary_path = definition_root / f"cut_duration_summary{suffix}.json"
        posterior_summary_path = definition_root / "cut_posterior_full_summary.json"
        provenance_path = definition_root / "cut_posterior_full_provenance.csv"

        if not duration_csv_path.exists():
            raise FileNotFoundError(f"Missing duration posterior CSV: {duration_csv_path}")
        if not duration_summary_path.exists():
            raise FileNotFoundError(f"Missing duration summary JSON: {duration_summary_path}")

        duration_summary = json.loads(duration_summary_path.read_text(encoding="utf-8"))
        if not isinstance(duration_summary, dict):
            raise ValueError(f"Invalid duration summary at {duration_summary_path}")

        posterior_summary: dict[str, Any] = {}
        if posterior_summary_path.exists():
            loaded_summary = json.loads(posterior_summary_path.read_text(encoding="utf-8"))
            if isinstance(loaded_summary, dict):
                posterior_summary = loaded_summary

        provenance = pd.DataFrame()
        if provenance_path.exists():
            provenance = pd.read_csv(provenance_path)

        return {
            "definition_root": definition_root,
            "manifest_path": str(manifest_path),
            "manifest": manifest,
            "duration_draws": pd.read_csv(duration_csv_path),
            "duration_summary": duration_summary,
            "posterior_summary": posterior_summary,
            "provenance": provenance,
            "output_suffix": suffix,
        }

    @staticmethod
    def _k_sensitivity_experiment_root(
        *,
        evaluation_root: Path,
        method: str,
        k: int,
    ) -> Path:
        return evaluation_root / f"method_{method}_k_{int(k):03d}"

    @staticmethod
    def _reset_definition_root(definition_root: Path) -> None:
        if definition_root.exists():
            shutil.rmtree(definition_root)
        definition_root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _prior_data_from_settings(model_settings: Any) -> dict[str, float]:
        return {
            "prior_alpha_on_mean": float(model_settings.prior_log_lambda_on_mean),
            "prior_alpha_on_sd": float(model_settings.prior_log_lambda_on_sd),
            "prior_alpha_on_treatment_sd": float(
                model_settings.prior_alpha_on_treatment_sd
            ),
            "prior_beta_on_treatment_sd": float(
                model_settings.prior_beta_on_treatment_sd
            ),
            "prior_beta_fever_on_sd": float(model_settings.prior_beta_fever_on_sd),
            "prior_sigma_on_participant_sd": float(
                model_settings.prior_sigma_on_participant_sd
            ),
            "prior_alpha_off_mean": float(model_settings.prior_log_lambda_off_mean),
            "prior_alpha_off_sd": float(model_settings.prior_log_lambda_off_sd),
            "prior_alpha_off_treatment_sd": float(
                model_settings.prior_alpha_off_treatment_sd
            ),
            "prior_beta_off_treatment_sd": float(
                model_settings.prior_beta_off_treatment_sd
            ),
            "prior_beta_fever_off_sd": float(model_settings.prior_beta_fever_off_sd),
            "prior_sigma_off_participant_sd": float(
                model_settings.prior_sigma_off_participant_sd
            ),
            "prior_beta_on_mean": float(model_settings.prior_beta_on_mean),
            "prior_beta_on_sd": float(model_settings.prior_beta_on_sd),
            "prior_beta_off_mean": float(model_settings.prior_beta_off_mean),
            "prior_beta_off_sd": float(model_settings.prior_beta_off_sd),
        }

    @staticmethod
    def _sorted_participants(*, dataset: ShigActiveStudyDataset) -> pd.DataFrame:
        participants = dataset.participants.copy()
        participants = participants.sort_values(["treatment", "pid"], kind="stable").copy()
        participant_pid_values = participants["pid"].astype(int).tolist()
        if len(set(participant_pid_values)) != len(participant_pid_values):
            raise ValueError("participants contains duplicate pid values")
        treatment = participants["treatment"].astype(int).tolist()
        if any(arm not in (0, 1) for arm in treatment):
            raise ValueError("participants.treatment must be binary (0/1)")
        return participants

    def build_observed_process_data(
        self,
        *,
        outputs_dir: Path | None = None,
        variant: str = "adjud",
        endpoint_definition: str = "appendix_e_moderate_to_severe",
        max_study_day: int = 9,
        endpoint_bin_width_hours: float = 6.0,
        participant_pid_values: list[int] | None = None,
        day_raw_values: list[int] | None = None,
    ) -> dict[str, Any]:
        from shigactive.config import resolve_outputs_dir

        outputs_dir = resolve_outputs_dir(outputs_dir)

        if max_study_day < -1:
            raise ValueError(f"max_study_day must be >= {-1}, got {max_study_day}")
        if endpoint_bin_width_hours <= 0:
            raise ValueError(
                f"endpoint_bin_width_hours must be > 0, got {endpoint_bin_width_hours}"
            )
        endpoint_bin_width_rounded = int(round(endpoint_bin_width_hours))
        if not np.isclose(endpoint_bin_width_hours, float(endpoint_bin_width_rounded)):
            raise ValueError(
                "endpoint_bin_width_hours must be an integer number of hours, got "
                f"{endpoint_bin_width_hours}"
            )
        if 24 % endpoint_bin_width_rounded != 0:
            raise ValueError(
                "endpoint_bin_width_hours must divide 24 exactly, got "
                f"{endpoint_bin_width_hours}"
            )

        dataset = load_shigactive_study_dataset(outputs_dir=outputs_dir, variant=variant)
        participants = self._sorted_participants(dataset=dataset)
        participant_table_pid_values = participants["pid"].astype(int).tolist()
        pid_to_stan = {
            int(pid): index + 1 for index, pid in enumerate(participant_table_pid_values)
        }

        if participant_pid_values is None:
            participant_pid_values = participant_table_pid_values
        elif participant_pid_values != participant_table_pid_values:
            raise ValueError(
                "participant_pid_values must match timeseries_glm participant ordering"
            )

        if day_raw_values is None:
            stool_daily = dataset.stool_daily.copy()
            raise_if_day_zero(stool_daily["day_raw"], "stool_daily.day_raw")
            stool_daily = stool_daily[stool_daily["day_raw"].between(-1, max_study_day)].copy()
            day_raw_values = sorted(stool_daily["day_raw"].astype(int).unique().tolist())
        else:
            day_raw_values = [
                int(day_raw)
                for day_raw in day_raw_values
                if -1 <= int(day_raw) <= max_study_day
            ]

        if not day_raw_values:
            raise ValueError("No study days available for endpoint Markov data build")

        n_participants = len(participant_pid_values)
        n_days = len(day_raw_values)

        endpoint_dataframe = dataset.endpoint_dataframe.copy()
        endpoint_column = resolve_endpoint_column(endpoint_dataframe, endpoint_definition)
        if endpoint_column not in endpoint_dataframe.columns:
            available_definitions = sorted(
                column_name
                for column_name in endpoint_dataframe.columns
                if column_name.startswith("def")
                or column_name.startswith("any3")
                or column_name.startswith("appendix_e")
            )
            raise ValueError(
                "Requested endpoint definition is missing from endpoint indicator table: "
                f"{endpoint_definition}. Available definitions: {available_definitions}"
            )

        exact_day_matrices = build_exact_endpoint_day_matrices(
            outputs_dir=outputs_dir,
            variant=variant,
            endpoint_definition=endpoint_definition,
            participant_pid_values=participant_pid_values,
            day_raw_values=day_raw_values,
        )
        fever39_confirmed_48h_by_day = build_confirmed_fever39_48h_day_matrix(
            outputs_dir=outputs_dir,
            variant=variant,
            participant_pid_values=participant_pid_values,
            day_raw_values=day_raw_values,
        )

        return {
            "N": n_participants,
            "D": n_days,
            "treatment": exact_day_matrices["treatment"],
            "participant_pid_values": participant_pid_values,
            "N_control": sum(1 for arm in exact_day_matrices["treatment"] if arm == 0),
            "N_treatment": sum(1 for arm in exact_day_matrices["treatment"] if arm == 1),
            "control_pid_index": [
                index + 1
                for index, arm in enumerate(exact_day_matrices["treatment"])
                if arm == 0
            ],
            "treatment_pid_index": [
                index + 1
                for index, arm in enumerate(exact_day_matrices["treatment"])
                if arm == 1
            ],
            "day_raw_values": day_raw_values,
            "illness_duration_obs_hours": exact_day_matrices["illness_duration_obs_hours"],
            "fever39_confirmed_48h_by_day": fever39_confirmed_48h_by_day,
            "interval_length_hours": exact_day_matrices["interval_length_hours"],
            "unqualified_exposure_hours": exact_day_matrices["unqualified_exposure_hours"],
            "qualified_exposure_hours": exact_day_matrices["qualified_exposure_hours"],
            "number_on_events_by_day": exact_day_matrices["number_on_events_by_day"],
            "number_off_events_by_day": exact_day_matrices["number_off_events_by_day"],
            **self.DEFAULT_PRIORS,
        }

    @staticmethod
    def attach_cut_severity_draw(
        *,
        observed_process_data: dict[str, Any],
        severity_draw_by_day: np.ndarray,
    ) -> dict[str, Any]:
        severity_matrix = np.asarray(severity_draw_by_day, dtype=float)
        if severity_matrix.ndim != 2:
            raise ValueError(
                "severity_draw_by_day must be a 2D array with shape (D, N) or (N, D)"
            )

        n_participants = int(observed_process_data["N"])
        n_days = int(observed_process_data["D"])
        if severity_matrix.shape == (n_days, n_participants):
            severity_matrix = np.transpose(severity_matrix, (1, 0))
        elif severity_matrix.shape == (n_participants, n_days):
            pass
        elif severity_matrix.shape[0] == n_participants and severity_matrix.shape[1] < n_days:
            padded = np.zeros((n_participants, n_days), dtype=float)
            padded[:, : severity_matrix.shape[1]] = severity_matrix
            severity_matrix = padded
        elif severity_matrix.shape[1] == n_participants and severity_matrix.shape[0] < n_days:
            padded = np.zeros((n_participants, n_days), dtype=float)
            transposed = np.transpose(severity_matrix, (1, 0))
            padded[:, : transposed.shape[1]] = transposed
            severity_matrix = padded
        else:
            raise ValueError(
                "severity_draw_by_day shape must match endpoint Markov data; got "
                f"{severity_matrix.shape}, expected {(n_days, n_participants)} or "
                f"{(n_participants, n_days)}"
            )

        data = dict(observed_process_data)
        data["severity_by_day"] = severity_matrix
        return data

    @staticmethod
    def _load_main_fit(*, outputs_dir: Path, model_name: str) -> dict[str, Any]:
        if model_name != "timeseries_glm":
            raise ValueError(
                "endpoint_cut_model cut workflow currently supports only "
                f"cut_main_model_name='timeseries_glm', got {model_name!r}"
            )
        from shigactive.reporting.timeseries_glm_reporting import (
            load_primary_timeseries_glm_fit,
        )

        return load_primary_timeseries_glm_fit(outputs_dir=outputs_dir)

    @staticmethod
    def _build_severity_participant_draws(*, idata: Any, data: dict[str, Any]) -> dict[str, Any]:
        from shigactive.reporting.timeseries_glm_reporting import (
            build_severity_participant_draws,
        )

        return build_severity_participant_draws(idata=idata, data=data)

    @staticmethod
    def _read_json_if_exists(path: Path) -> dict[str, Any]:
        if not path.exists():
            return {}
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else {}

    @staticmethod
    def _read_idata_attrs(path: Path) -> dict[str, Any]:
        idata = az.from_netcdf(path, engine="h5netcdf")
        return dict(idata.attrs)

    @staticmethod
    def _json_safe_value(value: Any) -> Any:
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, (np.integer, np.floating)):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, dict):
            return {str(key): EndpointCutModel._json_safe_value(val) for key, val in value.items()}
        if isinstance(value, (list, tuple)):
            return [EndpointCutModel._json_safe_value(item) for item in value]
        return value

    @staticmethod
    def _fit_metadata_path(output_dir: Path) -> Path:
        return output_dir / "endpoint_cut_model_fit.metadata.json"

    @staticmethod
    def _write_fit_metadata(
        *,
        output_dir: Path,
        data: dict[str, Any],
        run_metadata: dict[str, Any],
    ) -> Path:
        constant_data, extra_attrs = split_constant_data_and_attrs(data)
        attrs = sanitize_netcdf_attrs(extra_attrs)
        attrs.update(sanitize_netcdf_attrs(run_metadata))
        metadata_path = EndpointCutModel._fit_metadata_path(output_dir)
        payload = {
            "attrs": EndpointCutModel._json_safe_value(attrs),
            "constant_data": EndpointCutModel._json_safe_value(constant_data),
        }
        metadata_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        return metadata_path

    @staticmethod
    def _read_fit_metadata(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError(f"Invalid endpoint cut fit metadata at {path}")
        attrs = payload.get("attrs", {})
        constant_data = payload.get("constant_data", {})
        if not isinstance(attrs, dict) or not isinstance(constant_data, dict):
            raise ValueError(f"Invalid endpoint cut fit metadata at {path}")
        return attrs, constant_data

    @staticmethod
    def _record_constant_data(record: dict[str, Any]) -> dict[str, np.ndarray]:
        constant_data = record.get("constant_data")
        if isinstance(constant_data, dict):
            return {str(key): np.asarray(value) for key, value in constant_data.items()}
        netcdf_path = record.get("netcdf_path")
        if netcdf_path is None:
            raise ValueError(f"Fit record is missing constant data: {record.get('output_dir')}")
        idata = az.from_netcdf(netcdf_path, engine="h5netcdf")
        if not hasattr(idata, "constant_data"):
            raise ValueError(f"Fit record is missing constant_data: {netcdf_path}")
        return {
            str(key): np.asarray(value.values)
            for key, value in idata.constant_data.ds.data_vars.items()
        }

    @staticmethod
    def _record_stan_data(record: dict[str, Any]) -> dict[str, Any]:
        constant_data = EndpointCutModel._record_constant_data(record)
        data: dict[str, Any] = {key: value for key, value in constant_data.items()}
        attrs = dict(record.get("attrs", {}))
        for key, value in attrs.items():
            if not str(key).startswith("stan_data__"):
                continue
            raw_key = str(key)[11:]
            if raw_key == "skipped_keys":
                continue
            data[raw_key] = value
        return data

    @staticmethod
    def _posterior_dataset_from_csv(record: dict[str, Any]) -> xr.Dataset:
        source = prepare_posterior_source(
            stan_file=Path(str(record["attrs"].get("stan_file", ""))),
            data_dict=EndpointCutModel._record_stan_data(record),
            posterior_csv_files=record["posterior_csv_files"],
            label=f"endpoint_cut_model_{record.get('main_draw_index', 'unknown')}",
        )
        fit = source.load_cmdstan_fit()
        draws = fit.draws(concat_chains=False)
        column_names = list(getattr(fit, "column_names", []))
        if not column_names:
            raise ValueError(f"CmdStan fit has no column names for {record.get('output_dir')}")
        draws_by_name = {name: draws[:, :, index] for index, name in enumerate(column_names)}

        data_vars: dict[str, tuple[tuple[str, ...], np.ndarray]] = {}
        scalar_names = [
            "alpha_on_control",
            "delta_alpha_on_treatment",
            "beta_on",
            "alpha_off_control",
            "delta_alpha_off_treatment",
            "beta_off",
        ]
        for variable_name in scalar_names:
            if variable_name in draws_by_name:
                data_vars[variable_name] = (("chain", "draw"), np.asarray(draws_by_name[variable_name]).T)

        indexed_pattern = re.compile(r"^expected_duration_hours\[(\d+)\]$")
        indexed_columns = []
        for name, values in draws_by_name.items():
            match = indexed_pattern.match(name)
            if match is not None:
                indexed_columns.append((int(match.group(1)), values))
        if indexed_columns:
            indexed_columns.sort(key=lambda item: item[0])
            expected_duration = np.stack([values.T for _, values in indexed_columns], axis=2)
            participant_coord = np.arange(1, expected_duration.shape[2] + 1, dtype=int)
            data_vars["expected_duration_hours"] = (
                ("chain", "draw", "participant"),
                expected_duration,
            )
        else:
            participant_coord = np.asarray([], dtype=int)

        coords: dict[str, Any] = {
            "chain": np.arange(draws.shape[1], dtype=int),
            "draw": np.arange(draws.shape[0], dtype=int),
        }
        if indexed_columns:
            coords["participant"] = participant_coord
        return xr.Dataset(data_vars=data_vars, coords=coords)

    @staticmethod
    def _posterior_dataset_from_record(record: dict[str, Any]) -> xr.Dataset:
        if record.get("posterior_csv_files"):
            return EndpointCutModel._posterior_dataset_from_csv(record)
        netcdf_path = record.get("netcdf_path")
        if netcdf_path is None:
            raise ValueError(f"Fit record is missing posterior CSV files: {record.get('output_dir')}")
        idata = az.from_netcdf(netcdf_path, engine="h5netcdf")
        return idata.posterior.ds.copy()

    @staticmethod
    def _extract_posterior_samples(record: dict[str, Any]) -> xr.Dataset:
        posterior = EndpointCutModel._posterior_dataset_from_record(record)
        return posterior.stack(sample=("chain", "draw"))

    @staticmethod
    def _normalize_draw_selection_method(method: str) -> str:
        normalized = str(method).strip().lower()
        if normalized != "random":
            raise ValueError(
                "endpoint_cut_model draw selection method must be 'random' in this reduced repo"
            )
        return normalized

    @staticmethod
    def _k_sensitivity_grid(*, model_settings: Any, upper_bound: int) -> list[int]:
        validation_settings = getattr(model_settings, "validation", None)
        raw_grid = list(getattr(validation_settings, "k_grid", []))
        grid = sorted({int(value) for value in raw_grid if int(value) >= 1})
        if not grid:
            raise ValueError("endpoint_cut_model.validation.k_grid must contain at least one positive K")
        if any(value > int(upper_bound) for value in grid):
            raise ValueError(
                "endpoint_cut_model.validation.k_grid contains K larger than available draws "
                f"({upper_bound})"
            )
        return grid

    @staticmethod
    def _validation_compare_methods(model_settings: Any) -> list[str]:
        validation_settings = getattr(model_settings, "validation", None)
        raw_methods = list(getattr(validation_settings, "compare_methods", []))
        normalized = [
            EndpointCutModel._normalize_draw_selection_method(method)
            for method in raw_methods
        ]
        if not normalized:
            raise ValueError(
                "endpoint_cut_model.validation.compare_methods must contain at least one method"
            )
        return list(dict.fromkeys(normalized))

    @staticmethod
    def _main_draw_selection_plans(
        *,
        prepared_main_source: PreparedPosteriorSource,
        total_main_draws: int,
        cut_draw_count: int,
        base_seed: int,
        methods: list[str],
        k_grid: list[int],
    ) -> dict[str, dict[str, Any]]:
        required_count = max([int(cut_draw_count), *[int(value) for value in k_grid]])
        if required_count > int(total_main_draws):
            raise ValueError(
                f"Requested {required_count} main draws from only {total_main_draws} available draws"
            )

        plans: dict[str, dict[str, Any]] = {}
        for method_index, method in enumerate(methods):
            selection = select_positions_from_source(
                source=prepared_main_source,
                method=method,
                m=int(required_count),
                seed=int(base_seed) + method_index * 1000,
            )
            ordered_positions = np.asarray(selection["selected_positions"], dtype=int)
            if np.any(ordered_positions < 0) or np.any(ordered_positions >= int(total_main_draws)):
                raise ValueError("Main draw selection returned out-of-range positions")
            subset_by_k = {
                int(k): [int(value) for value in np.sort(ordered_positions[: int(k)]).tolist()]
                for k in k_grid
            }
            plans[method] = {
                "method": method,
                "ordered_selected_main_draw_indices": [int(value) for value in ordered_positions.tolist()],
                "selected_main_draw_indices": [
                    int(value) for value in np.sort(ordered_positions[: int(cut_draw_count)]).tolist()
                ],
                "selection": selection,
                "k_subsets": subset_by_k,
                "candidate_draw_count": int(selection["candidate_draw_count"]),
                "upar_dimension": selection.get("upar_dimension"),
                "seed": int(base_seed) + method_index * 1000,
            }
        return plans

    @staticmethod
    def _fit_records_for_main_draw_indices(
        *,
        fit_records_by_main_draw_index: dict[int, dict[str, Any]],
        main_draw_indices: list[int],
    ) -> list[dict[str, Any]]:
        missing = [
            int(main_draw_index)
            for main_draw_index in main_draw_indices
            if int(main_draw_index) not in fit_records_by_main_draw_index
        ]
        if missing:
            raise RuntimeError(
                "Missing auxiliary fits for main draw indices: " + ", ".join(str(value) for value in missing)
            )
        return [
            fit_records_by_main_draw_index[int(main_draw_index)]
            for main_draw_index in main_draw_indices
        ]

    @staticmethod
    def _write_k_sensitivity_outputs(
        *,
        definition_root: Path,
        endpoint_definition: str,
        fit_records_by_main_draw_index: dict[int, dict[str, Any]],
        prepared_sources_by_main_draw_index: dict[int, PreparedPosteriorSource],
        base_seed: int,
        working_draw_target: int,
        severity_source_mode: str,
        severity_control_gcomp_draws: np.ndarray | None,
        severity_treatment_gcomp_draws: np.ndarray | None,
        selection_plans: dict[str, dict[str, Any]],
        k_grid: list[int],
        primary_method: str,
        working_draw_selection_method: str,
    ) -> tuple[list[Path], dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        manifest: dict[str, Any] = {
            "endpoint_definition": endpoint_definition,
            "primary_method": primary_method,
            "k_grid": [int(value) for value in k_grid],
            "methods": {},
        }
        artifacts: list[Path] = []

        for method_name, plan in selection_plans.items():
            manifest["methods"][method_name] = {
                "candidate_draw_count": int(plan["candidate_draw_count"]),
                "seed": int(plan["seed"]),
                "ordered_selected_main_draw_indices": [
                    int(value) for value in plan["ordered_selected_main_draw_indices"]
                ],
            }
            for k in k_grid:
                fit_records = EndpointCutModel._fit_records_for_main_draw_indices(
                    fit_records_by_main_draw_index=fit_records_by_main_draw_index,
                    main_draw_indices=plan["k_subsets"][int(k)],
                )
                row: dict[str, Any] = {
                    "method": method_name,
                    "K": int(k),
                    "auxiliary_fit_count": int(len(fit_records)),
                }
                if "main" in EndpointCutModel._severity_mode_variants(severity_source_mode):
                    _, factual_manifest = EndpointCutModel._write_duration_outputs(
                        definition_root=definition_root,
                        endpoint_definition=endpoint_definition,
                        fit_records=fit_records,
                        prepared_sources_by_main_draw_index=prepared_sources_by_main_draw_index,
                        base_seed=int(base_seed) + int(k),
                        working_draw_target=int(working_draw_target),
                        draw_selection_method=working_draw_selection_method,
                        output_suffix=f"_main_{method_name}_k{int(k):03d}",
                    )
                    artifacts.extend(
                        [
                            Path(str(factual_manifest["duration_posterior_csv_path"])),
                            Path(str(factual_manifest["duration_summary_path"])),
                            definition_root / f"cut_duration_working_manifest_main_{method_name}_k{int(k):03d}.json",
                        ]
                    )
                    factual_summary = factual_manifest["duration_summary"]
                    factual_post = factual_summary["duration_posterior_summaries"]
                    row["main_duration_mean_placebo"] = factual_post["duration_mean_placebo"]["mean"]
                    row["main_duration_mean_placebo_mcse"] = factual_post["duration_mean_placebo"]["mcse_mean"]
                    row["main_duration_mean_placebo_q025"] = factual_post["duration_mean_placebo"]["q025"]
                    row["main_duration_mean_placebo_q975"] = factual_post["duration_mean_placebo"]["q975"]
                    row["main_duration_mean_treatment"] = factual_post["duration_mean_treatment"]["mean"]
                    row["main_duration_mean_treatment_mcse"] = factual_post["duration_mean_treatment"]["mcse_mean"]
                    row["main_duration_mean_treatment_q025"] = factual_post["duration_mean_treatment"]["q025"]
                    row["main_duration_mean_treatment_q975"] = factual_post["duration_mean_treatment"]["q975"]
                    row["main_duration_mean_contrast"] = factual_summary["duration_posterior_summaries"][
                        "duration_mean_contrast"
                    ]["mean"]
                    row["main_duration_mean_contrast_mcse"] = factual_summary[
                        "duration_posterior_summaries"
                    ]["duration_mean_contrast"]["mcse_mean"]
                if "gcomp" in EndpointCutModel._severity_mode_variants(severity_source_mode):
                    if severity_control_gcomp_draws is None or severity_treatment_gcomp_draws is None:
                        raise ValueError("gcomp duration outputs requested but gcomp severity draws are missing")
                    control_lookup = EndpointCutModel._gcomp_severity_lookup(
                        severity_draws=severity_control_gcomp_draws,
                        fit_records=fit_records,
                    )
                    treatment_lookup = EndpointCutModel._gcomp_severity_lookup(
                        severity_draws=severity_treatment_gcomp_draws,
                        fit_records=fit_records,
                    )
                    _, gcomp_manifest = EndpointCutModel._write_duration_outputs_gcomp(
                        definition_root=definition_root,
                        endpoint_definition=endpoint_definition,
                        fit_records=fit_records,
                        prepared_sources_by_main_draw_index=prepared_sources_by_main_draw_index,
                        base_seed=int(base_seed) + 500000 + int(k),
                        working_draw_target=int(working_draw_target),
                        severity_control_lookup=control_lookup,
                        severity_treatment_lookup=treatment_lookup,
                        draw_selection_method=working_draw_selection_method,
                        output_suffix=f"_gcomp_{method_name}_k{int(k):03d}",
                    )
                    artifacts.extend(
                        [
                            Path(str(gcomp_manifest["duration_posterior_csv_path"])),
                            Path(str(gcomp_manifest["duration_summary_path"])),
                            definition_root / f"cut_duration_working_manifest_gcomp_{method_name}_k{int(k):03d}.json",
                        ]
                    )
                    gcomp_summary = gcomp_manifest["duration_summary"]
                    gcomp_post = gcomp_summary["duration_posterior_summaries"]
                    row["gcomp_duration_mean_placebo"] = gcomp_post["duration_mean_placebo"]["mean"]
                    row["gcomp_duration_mean_placebo_mcse"] = gcomp_post["duration_mean_placebo"]["mcse_mean"]
                    row["gcomp_duration_mean_placebo_q025"] = gcomp_post["duration_mean_placebo"]["q025"]
                    row["gcomp_duration_mean_placebo_q975"] = gcomp_post["duration_mean_placebo"]["q975"]
                    row["gcomp_duration_mean_treatment"] = gcomp_post["duration_mean_treatment"]["mean"]
                    row["gcomp_duration_mean_treatment_mcse"] = gcomp_post["duration_mean_treatment"]["mcse_mean"]
                    row["gcomp_duration_mean_treatment_q025"] = gcomp_post["duration_mean_treatment"]["q025"]
                    row["gcomp_duration_mean_treatment_q975"] = gcomp_post["duration_mean_treatment"]["q975"]
                    row["gcomp_duration_mean_contrast"] = gcomp_summary["duration_posterior_summaries"][
                        "duration_mean_contrast"
                    ]["mean"]
                    row["gcomp_duration_mean_contrast_mcse"] = gcomp_summary[
                        "duration_posterior_summaries"
                    ]["duration_mean_contrast"]["mcse_mean"]
                    row["gcomp_duration_mean_contrast_q025"] = gcomp_summary[
                        "duration_posterior_summaries"
                    ]["duration_mean_contrast"]["q025"]
                    row["gcomp_duration_mean_contrast_q975"] = gcomp_summary[
                        "duration_posterior_summaries"
                    ]["duration_mean_contrast"]["q975"]
                rows.append(row)

        summary = pd.DataFrame(rows).sort_values(["method", "K"], kind="stable").reset_index(drop=True)
        summary_path = definition_root / "cut_k_sensitivity_summary.csv"
        summary.to_csv(summary_path, index=False)
        comparison_path = definition_root / "cut_k_sensitivity_comparison.csv"
        comparison = pd.DataFrame()
        comparison.to_csv(comparison_path, index=False)
        manifest_path = definition_root / "cut_k_sensitivity_manifest.json"
        manifest["summary_path"] = str(summary_path)
        manifest["comparison_path"] = str(comparison_path)
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
        return [summary_path, comparison_path, manifest_path], {
            "summary_path": str(summary_path),
            "comparison_path": str(comparison_path),
            "manifest_path": str(manifest_path),
            "k_grid": [int(value) for value in k_grid],
            "methods": list(selection_plans.keys()),
        }

    @staticmethod
    def _existing_fit_record(
        *,
        output_dir: Path,
        endpoint_definition: str,
    ) -> dict[str, Any] | None:
        netcdf_path = output_dir / "endpoint_cut_model_fit.nc"
        metadata_path = EndpointCutModel._fit_metadata_path(output_dir)
        summary_path = output_dir / "endpoint_cut_model_summary.csv"
        diagnose_path = output_dir / "endpoint_cut_model_diagnose.txt"
        constant_data: dict[str, Any] = {}
        if metadata_path.exists():
            attrs, constant_data = EndpointCutModel._read_fit_metadata(metadata_path)
        elif netcdf_path.exists():
            attrs = EndpointCutModel._read_idata_attrs(netcdf_path)
        else:
            return None
        fit_endpoint_definition = str(
            attrs.get("cut_endpoint_definition", attrs.get("endpoint_definition", ""))
        ).strip()
        if fit_endpoint_definition != endpoint_definition:
            raise ValueError(
                f"Existing fit {netcdf_path} belongs to endpoint_definition="
                f"{fit_endpoint_definition!r}, expected {endpoint_definition!r}"
            )
        main_draw_index = attrs.get("cut_main_draw_index", "")
        if str(main_draw_index).strip() == "":
            raise ValueError(f"Existing fit {netcdf_path} is missing cut_main_draw_index")
        return {
            "output_dir": output_dir,
            "netcdf_path": netcdf_path if netcdf_path.exists() else None,
            "metadata_path": metadata_path if metadata_path.exists() else None,
            "summary_path": summary_path if summary_path.exists() else None,
            "diagnose_path": diagnose_path if diagnose_path.exists() else None,
            "fit_uuid": str(attrs.get("fit_uuid", "")),
            "main_draw_index": int(main_draw_index),
            "attrs": attrs,
            "constant_data": constant_data,
            "posterior_csv_files": posterior_csv_files_from_metadata(attrs),
        }

    @staticmethod
    def _discover_existing_auxiliary_fits(
        *,
        definition_root: Path,
        endpoint_definition: str,
    ) -> list[dict[str, Any]]:
        discovered: list[dict[str, Any]] = []
        for output_dir in sorted(definition_root.glob("cut_draw_*")):
            if not output_dir.is_dir():
                continue
            record = EndpointCutModel._existing_fit_record(
                output_dir=output_dir,
                endpoint_definition=endpoint_definition,
            )
            if record is not None:
                discovered.append(record)
        discovered.sort(key=lambda item: (int(item["main_draw_index"]), str(item["output_dir"])))
        return discovered

    @staticmethod
    def _extract_auxiliary_datasets(
        *,
        fit_records: list[dict[str, Any]],
    ) -> tuple[xr.Dataset, xr.Dataset | None, xr.Dataset | None, xr.Dataset | None, pd.DataFrame, dict[str, Any]]:
        combined_posterior_parts: list[xr.Dataset] = []
        combined_sample_stats_parts: list[xr.Dataset] = []
        combined_pp_parts: list[xr.Dataset] = []
        provenance_rows: list[dict[str, Any]] = []
        reference_posterior_signature: dict[str, tuple[str, ...]] | None = None
        reference_sizes: dict[str, int] | None = None
        observed_data: xr.Dataset | None = None
        constant_data: xr.Dataset | None = None
        total_draws_per_fit: int | None = None
        chain_offset = 0

        for fit_index, record in enumerate(fit_records, start=1):
            posterior = EndpointCutModel._posterior_dataset_from_record(record)
            sample_stats = None
            posterior_predictive = None
            if constant_data is None:
                constant_values = EndpointCutModel._record_constant_data(record)
                constant_data = xr.Dataset(
                    {
                        key: (
                            tuple(f"{key}_dim_{index}" for index in range(np.asarray(value).ndim)),
                            np.asarray(value),
                        )
                        for key, value in constant_values.items()
                    }
                )

            posterior_signature = {
                var_name: tuple(dim for dim in posterior[var_name].dims if dim != "chain")
                for var_name in posterior.data_vars
            }
            posterior_sizes = {
                key: int(value)
                for key, value in posterior.sizes.items()
                if key != "chain"
            }
            if reference_posterior_signature is None:
                reference_posterior_signature = posterior_signature
                reference_sizes = posterior_sizes
            else:
                if posterior_signature != reference_posterior_signature:
                    raise ValueError(
                        f"Posterior variable signature mismatch in {record['output_dir']}"
                    )
                if posterior_sizes != reference_sizes:
                    raise ValueError(
                        f"Posterior dimension sizes mismatch in {record['output_dir']}"
                    )

            chains = int(posterior.sizes.get("chain", 0))
            draws = int(posterior.sizes.get("draw", 0))
            fit_draws = chains * draws
            if total_draws_per_fit is None:
                total_draws_per_fit = fit_draws
            elif fit_draws != total_draws_per_fit:
                raise ValueError(
                    "Auxiliary fits do not all have the same posterior draw count; "
                    f"saw {total_draws_per_fit} and {fit_draws}"
                )

            chain_coords = np.arange(chain_offset, chain_offset + chains, dtype=int)
            posterior = posterior.assign_coords(chain=chain_coords)
            combined_posterior_parts.append(posterior)

            if sample_stats is not None:
                sample_stats = sample_stats.assign_coords(chain=chain_coords)
                combined_sample_stats_parts.append(sample_stats)
            if posterior_predictive is not None:
                posterior_predictive = posterior_predictive.assign_coords(chain=chain_coords)
                combined_pp_parts.append(posterior_predictive)

            original_chains = np.asarray(posterior.coords["chain"].values)
            original_draws = np.asarray(posterior.coords["draw"].values)
            for local_chain_position, pooled_chain in enumerate(chain_coords):
                source_chain = int(original_chains[local_chain_position])
                for source_draw in original_draws:
                    provenance_rows.append(
                        {
                            "pooled_chain": int(pooled_chain),
                            "pooled_draw": int(source_draw),
                            "source_fit_index": fit_index,
                            "source_main_draw_index": int(record["main_draw_index"]),
                            "source_fit_uuid": str(record["fit_uuid"]),
                            "source_netcdf_path": "" if record.get("netcdf_path") is None else str(record["netcdf_path"]),
                            "source_metadata_path": "" if record.get("metadata_path") is None else str(record["metadata_path"]),
                            "source_chain": source_chain,
                            "source_draw": int(source_draw),
                        }
                    )
            chain_offset += chains

        if not combined_posterior_parts:
            raise ValueError("No completed auxiliary fits available to combine")

        combined_posterior = xr.concat(
            combined_posterior_parts,
            dim="chain",
            coords="minimal",
            compat="override",
            join="exact",
        )
        combined_sample_stats = None
        if combined_sample_stats_parts:
            combined_sample_stats = xr.concat(
                combined_sample_stats_parts,
                dim="chain",
                coords="minimal",
                compat="override",
                join="exact",
            )
        combined_posterior_predictive = None
        if combined_pp_parts:
            combined_posterior_predictive = xr.concat(
                combined_pp_parts,
                dim="chain",
                coords="minimal",
                compat="override",
                join="exact",
            )

        provenance = pd.DataFrame(provenance_rows)
        details = {
            "draws_per_auxiliary_fit": int(total_draws_per_fit or 0),
            "combined_posterior_draw_count": int(combined_posterior.sizes["chain"] * combined_posterior.sizes["draw"]),
            "auxiliary_fit_count": len(fit_records),
        }
        return (
            combined_posterior,
            combined_sample_stats,
            combined_posterior_predictive,
            observed_data if observed_data is not None else constant_data,
            provenance,
            details,
        )

    @staticmethod
    def _summary_from_posterior_dataset(
        *,
        posterior: xr.Dataset,
        details: dict[str, Any],
    ) -> dict[str, Any]:
        summary: dict[str, Any] = {
            "auxiliary_fit_count": int(details["auxiliary_fit_count"]),
            "draws_per_auxiliary_fit": int(details["draws_per_auxiliary_fit"]),
            "combined_posterior_draw_count": int(details["combined_posterior_draw_count"]),
            "posterior_summaries": {},
        }
        for variable_name, data_array in posterior.data_vars.items():
            if "chain" not in data_array.dims or "draw" not in data_array.dims:
                continue
            remaining_dims = [dim for dim in data_array.dims if dim not in {"chain", "draw"}]
            if remaining_dims:
                continue
            values = np.asarray(data_array.values, dtype=float).reshape(-1)
            summary["posterior_summaries"][variable_name] = {
                "mean": float(np.mean(values)),
                "sd": float(np.std(values, ddof=1)) if values.size > 1 else 0.0,
                "q025": float(np.quantile(values, 0.025)),
                "median": float(np.quantile(values, 0.5)),
                "q975": float(np.quantile(values, 0.975)),
                "probability_direction": float(max(np.mean(values > 0), np.mean(values < 0))),
            }
        return summary

    @staticmethod
    def _observed_process_day_dataframe(
        *,
        observed_process_data: dict[str, Any],
    ) -> pd.DataFrame:
        participant_pid_values = [
            int(pid) for pid in observed_process_data["participant_pid_values"]
        ]
        treatment = np.asarray(observed_process_data["treatment"], dtype=int)
        day_raw_values = [int(day_raw) for day_raw in observed_process_data["day_raw_values"]]
        unqualified_exposure_hours = np.asarray(
            observed_process_data["unqualified_exposure_hours"], dtype=float
        )
        qualified_exposure_hours = np.asarray(
            observed_process_data["qualified_exposure_hours"], dtype=float
        )
        number_on_events_by_day = np.asarray(
            observed_process_data["number_on_events_by_day"], dtype=int
        )
        number_off_events_by_day = np.asarray(
            observed_process_data["number_off_events_by_day"], dtype=int
        )

        rows: list[dict[str, Any]] = []
        for participant_index, pid in enumerate(participant_pid_values):
            for day_index, day_raw in enumerate(day_raw_values):
                rows.append(
                    {
                        "pid": int(pid),
                        "arm": int(treatment[participant_index]),
                        "day_raw": int(day_raw),
                        "onset_risk_duration_hours": float(
                            unqualified_exposure_hours[participant_index, day_index]
                        ),
                        "offset_risk_duration_hours": float(
                            qualified_exposure_hours[participant_index, day_index]
                        ),
                        "number_on_events": int(
                            number_on_events_by_day[participant_index, day_index]
                        ),
                        "number_off_events": int(
                            number_off_events_by_day[participant_index, day_index]
                        ),
                    }
                )
        return pd.DataFrame(rows)

    @staticmethod
    def _participant_observed_summary_dataframe(
        *,
        observed_process_day: pd.DataFrame,
        severity_summary_by_day: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        participant_summary = (
            observed_process_day.groupby(["pid", "arm"], as_index=False)
            .agg(
                onset_risk_duration_hours=("onset_risk_duration_hours", "sum"),
                offset_risk_duration_hours=("offset_risk_duration_hours", "sum"),
                number_on_events=("number_on_events", "sum"),
                number_off_events=("number_off_events", "sum"),
            )
            .sort_values(["arm", "pid"], kind="stable")
            .reset_index(drop=True)
        )
        participant_summary["observed_duration_hours"] = participant_summary[
            "offset_risk_duration_hours"
        ]

        if severity_summary_by_day is None or severity_summary_by_day.empty:
            return participant_summary

        merged = observed_process_day.merge(
            severity_summary_by_day[["pid", "day_raw", "severity_mean"]],
            on=["pid", "day_raw"],
            how="left",
            validate="one_to_one",
        )

        weighted_rows: list[dict[str, Any]] = []
        for pid, participant_days in merged.groupby("pid", sort=False):
            onset_weight = float(participant_days["onset_risk_duration_hours"].sum())
            offset_weight = float(participant_days["offset_risk_duration_hours"].sum())
            onset_weighted_mean = np.nan
            offset_weighted_mean = np.nan
            if onset_weight > 0:
                onset_weighted_mean = float(
                    np.average(
                        participant_days["severity_mean"],
                        weights=participant_days["onset_risk_duration_hours"],
                    )
                )
            if offset_weight > 0:
                offset_weighted_mean = float(
                    np.average(
                        participant_days["severity_mean"],
                        weights=participant_days["offset_risk_duration_hours"],
                    )
                )
            weighted_rows.append(
                {
                    "pid": int(pid),
                    "onset_weighted_severity_mean": onset_weighted_mean,
                    "offset_weighted_severity_mean": offset_weighted_mean,
                }
            )

        weighted_summary = pd.DataFrame(weighted_rows)
        return participant_summary.merge(
            weighted_summary,
            on="pid",
            how="left",
            validate="one_to_one",
        )

    @staticmethod
    def _selected_draw_severity_dataframes(
        *,
        observed_process_data: dict[str, Any],
        severity_draws: np.ndarray,
        selected_main_draw_indices: np.ndarray,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        participant_pid_values = [
            int(pid) for pid in observed_process_data["participant_pid_values"]
        ]
        treatment = np.asarray(observed_process_data["treatment"], dtype=int)
        day_raw_values = [int(day_raw) for day_raw in observed_process_data["day_raw_values"]]

        rows: list[dict[str, Any]] = []
        for main_draw_index in selected_main_draw_indices.tolist():
            conditioned = EndpointCutModel.attach_cut_severity_draw(
                observed_process_data=observed_process_data,
                severity_draw_by_day=severity_draws[int(main_draw_index), :, :],
            )
            severity_matrix = np.asarray(conditioned["severity_by_day"], dtype=float)
            for participant_index, pid in enumerate(participant_pid_values):
                for day_index, day_raw in enumerate(day_raw_values):
                    rows.append(
                        {
                            "main_draw_index": int(main_draw_index),
                            "pid": int(pid),
                            "arm": int(treatment[participant_index]),
                            "day_raw": int(day_raw),
                            "severity": float(severity_matrix[participant_index, day_index]),
                        }
                    )

        severity_by_draw = pd.DataFrame(rows)
        severity_summary = (
            severity_by_draw.groupby(["pid", "arm", "day_raw"], as_index=False)[
                "severity"
            ]
            .agg(
                severity_mean="mean",
                severity_sd=lambda values: float(np.std(values, ddof=1))
                if len(values) > 1
                else 0.0,
                severity_q025=lambda values: float(np.quantile(values, 0.025)),
                severity_median=lambda values: float(np.quantile(values, 0.5)),
                severity_q975=lambda values: float(np.quantile(values, 0.975)),
            )
            .sort_values(["arm", "pid", "day_raw"], kind="stable")
            .reset_index(drop=True)
        )
        return severity_by_draw, severity_summary

    @staticmethod
    def _write_observed_process_diagnostics(
        *,
        definition_root: Path,
        observed_process_data: dict[str, Any],
    ) -> tuple[list[Path], pd.DataFrame, pd.DataFrame]:
        observed_process_day = EndpointCutModel._observed_process_day_dataframe(
            observed_process_data=observed_process_data
        )
        observed_process_participant = (
            EndpointCutModel._participant_observed_summary_dataframe(
                observed_process_day=observed_process_day
            )
        )

        by_day_path = definition_root / "cut_observed_process_by_participant_day.csv"
        by_participant_path = definition_root / "cut_observed_process_by_participant.csv"
        observed_process_day.to_csv(by_day_path, index=False)
        observed_process_participant.to_csv(by_participant_path, index=False)
        return [by_day_path, by_participant_path], observed_process_day, observed_process_participant

    @staticmethod
    def _write_selected_draw_severity_diagnostics(
        *,
        definition_root: Path,
        observed_process_data: dict[str, Any],
        severity_draws: np.ndarray,
        selected_main_draw_indices: np.ndarray,
    ) -> tuple[list[Path], pd.DataFrame]:
        severity_by_draw, severity_summary = (
            EndpointCutModel._selected_draw_severity_dataframes(
                observed_process_data=observed_process_data,
                severity_draws=severity_draws,
                selected_main_draw_indices=selected_main_draw_indices,
            )
        )
        by_draw_path = definition_root / "cut_selected_main_draw_severity_by_participant_day.csv"
        summary_path = (
            definition_root / "cut_selected_main_draw_severity_summary_by_participant_day.csv"
        )
        severity_by_draw.to_csv(by_draw_path, index=False)
        severity_summary.to_csv(summary_path, index=False)
        return [by_draw_path, summary_path], severity_summary

    @staticmethod
    def _write_pooled_duration_diagnostics(
        *,
        definition_root: Path,
        posterior: xr.Dataset,
        observed_process_day: pd.DataFrame,
        severity_summary_by_day: pd.DataFrame,
    ) -> list[Path]:
        expected_duration = np.asarray(posterior["expected_duration_hours"].values, dtype=float)
        expected_duration = expected_duration.reshape(-1, expected_duration.shape[-1])

        participant_summary = EndpointCutModel._participant_observed_summary_dataframe(
            observed_process_day=observed_process_day,
            severity_summary_by_day=severity_summary_by_day,
        )
        participant_summary["model_mean_expected_duration_hours"] = expected_duration.mean(axis=0)
        participant_summary["model_sd_expected_duration_hours"] = (
            np.std(expected_duration, axis=0, ddof=1)
            if expected_duration.shape[0] > 1
            else np.zeros(expected_duration.shape[1], dtype=float)
        )
        participant_summary["model_q025_expected_duration_hours"] = np.quantile(
            expected_duration, 0.025, axis=0
        )
        participant_summary["model_median_expected_duration_hours"] = np.quantile(
            expected_duration, 0.5, axis=0
        )
        participant_summary["model_q975_expected_duration_hours"] = np.quantile(
            expected_duration, 0.975, axis=0
        )
        participant_summary["duration_gap_hours"] = (
            participant_summary["model_mean_expected_duration_hours"]
            - participant_summary["observed_duration_hours"]
        )

        summary_by_day = observed_process_day.merge(
            severity_summary_by_day,
            on=["pid", "arm", "day_raw"],
            how="left",
            validate="one_to_one",
        )

        duration_path = definition_root / "cut_duration_by_participant.csv"
        observed_vs_severity_path = (
            definition_root / "cut_observed_vs_severity_by_participant_day.csv"
        )
        participant_summary.to_csv(duration_path, index=False)
        summary_by_day.to_csv(observed_vs_severity_path, index=False)
        return [duration_path, observed_vs_severity_path]

    @staticmethod
    def _allocate_working_draws(*, fit_count: int, target_draws: int) -> list[int]:
        if fit_count <= 0:
            raise ValueError("fit_count must be >= 1")
        if target_draws <= 0:
            raise ValueError("target_draws must be >= 1")
        base = target_draws // fit_count
        remainder = target_draws % fit_count
        allocation = [base] * fit_count
        for index in range(remainder):
            allocation[index] += 1
        if any(count <= 0 for count in allocation):
            raise ValueError(
                f"target_draws={target_draws} is too small for fit_count={fit_count}"
            )
        return allocation

    @staticmethod
    def _simulate_event_time_weibull_piecewise_vectorized(
        *,
        log_lambda: float,
        rho: float,
        beta: float,
        severity: float,
        time_scale_start_hours: np.ndarray,
        time_scale_end_hours: np.ndarray,
        random_generator: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        start = np.asarray(time_scale_start_hours, dtype=float)
        end = np.asarray(time_scale_end_hours, dtype=float)
        valid = end > start + EndpointCutModel.DURATION_SIM_EPS
        occurred = np.zeros(start.shape, dtype=bool)
        event_time = np.full(start.shape, np.nan, dtype=float)
        if not np.any(valid):
            return occurred, event_time

        scale = float(np.exp(log_lambda + beta * severity))
        cumulative_hazard = np.zeros(start.shape, dtype=float)
        cumulative_hazard[valid] = scale * (
            np.power(end[valid], rho) - np.power(start[valid], rho)
        )
        event_probability = np.zeros(start.shape, dtype=float)
        event_probability[valid] = 1.0 - np.exp(-cumulative_hazard[valid])
        event_draw = random_generator.random(start.shape)
        occurred = valid & (event_draw < event_probability)
        if not np.any(occurred):
            return occurred, event_time

        exponential_draw = -np.log(
            np.clip(random_generator.random(int(np.sum(occurred))), 1e-12, 1.0)
        )
        occurred_indices = np.flatnonzero(occurred)
        event_time_power = np.power(start[occurred], rho) + exponential_draw / scale
        max_power = np.finfo(float).max
        event_time_power = np.clip(event_time_power, 0.0, max_power)
        with np.errstate(over="ignore", invalid="ignore"):
            event_time_candidate = np.power(event_time_power, 1.0 / rho)
        event_time_candidate = np.where(
            np.isfinite(event_time_candidate),
            event_time_candidate,
            end[occurred],
        )
        event_time_candidate = np.clip(
            event_time_candidate,
            start[occurred] + EndpointCutModel.DURATION_SIM_EPS,
            end[occurred],
        )
        valid_event = event_time_candidate < (
            end[occurred] - EndpointCutModel.DURATION_SIM_EPS
        )
        occurred[:] = False
        valid_indices = occurred_indices[valid_event]
        occurred[valid_indices] = True
        event_time[valid_indices] = event_time_candidate[valid_event]
        return occurred, event_time

    @staticmethod
    def _simulate_duration_for_participant_reps(
        *,
        severity_by_day_for_participant: np.ndarray,
        log_lambda_on: float,
        rho_on: float,
        beta_on: float,
        log_lambda_off: float,
        rho_off: float,
        beta_off: float,
        study_end_time_hours: float,
        repetitions: int,
        random_generator: np.random.Generator,
    ) -> np.ndarray:
        number_of_days = int(len(severity_by_day_for_participant))
        current_time_hours = np.zeros(repetitions, dtype=float)
        total_duration_hours = np.zeros(repetitions, dtype=float)
        is_qualified = np.zeros(repetitions, dtype=bool)
        current_onset_time_hours = np.full(repetitions, np.nan, dtype=float)

        for calendar_day_index in range(number_of_days):
            segment_end_hours = min(
                24.0 * float(calendar_day_index + 1),
                float(study_end_time_hours),
            )
            if segment_end_hours <= 24.0 * float(calendar_day_index):
                continue
            severity = float(severity_by_day_for_participant[calendar_day_index])

            active = current_time_hours < (segment_end_hours - EndpointCutModel.DURATION_SIM_EPS)
            while np.any(active):
                unqualified_mask = (~is_qualified) & active
                if np.any(unqualified_mask):
                    occurred, event_time = EndpointCutModel._simulate_event_time_weibull_piecewise_vectorized(
                        log_lambda=log_lambda_on,
                        rho=rho_on,
                        beta=beta_on,
                        severity=severity,
                        time_scale_start_hours=current_time_hours[unqualified_mask],
                        time_scale_end_hours=np.full(np.sum(unqualified_mask), segment_end_hours, dtype=float),
                        random_generator=random_generator,
                    )
                    unqualified_indices = np.flatnonzero(unqualified_mask)
                    event_indices = unqualified_indices[occurred]
                    no_event_indices = unqualified_indices[~occurred]
                    if event_indices.size > 0:
                        current_time_hours[event_indices] = event_time[occurred]
                        is_qualified[event_indices] = True
                        current_onset_time_hours[event_indices] = event_time[occurred]
                    if no_event_indices.size > 0:
                        current_time_hours[no_event_indices] = segment_end_hours

                qualified_mask = is_qualified & (
                    current_time_hours < (segment_end_hours - EndpointCutModel.DURATION_SIM_EPS)
                )
                if np.any(qualified_mask):
                    qualified_indices = np.flatnonzero(qualified_mask)
                    age_start_hours = (
                        current_time_hours[qualified_indices]
                        - current_onset_time_hours[qualified_indices]
                    )
                    age_end_hours = segment_end_hours - current_onset_time_hours[qualified_indices]
                    occurred, event_age_hours = EndpointCutModel._simulate_event_time_weibull_piecewise_vectorized(
                        log_lambda=log_lambda_off,
                        rho=rho_off,
                        beta=beta_off,
                        severity=severity,
                        time_scale_start_hours=age_start_hours,
                        time_scale_end_hours=age_end_hours,
                        random_generator=random_generator,
                    )
                    event_indices = qualified_indices[occurred]
                    no_event_indices = qualified_indices[~occurred]
                    if event_indices.size > 0:
                        event_time_hours = (
                            current_onset_time_hours[event_indices]
                            + event_age_hours[occurred]
                        )
                        total_duration_hours[event_indices] += (
                            event_time_hours - current_time_hours[event_indices]
                        )
                        current_time_hours[event_indices] = event_time_hours
                        is_qualified[event_indices] = False
                        current_onset_time_hours[event_indices] = np.nan
                    if no_event_indices.size > 0:
                        total_duration_hours[no_event_indices] += (
                            segment_end_hours - current_time_hours[no_event_indices]
                        )
                        current_time_hours[no_event_indices] = segment_end_hours

                active = current_time_hours < (segment_end_hours - EndpointCutModel.DURATION_SIM_EPS)
                if np.any(active):
                    # Numerical escape hatch if an event lands on a boundary.
                    current_time_hours[active] = segment_end_hours

        return total_duration_hours

    @staticmethod
    def _duration_summary_from_dataframe(duration_draws: pd.DataFrame) -> dict[str, Any]:
        summary: dict[str, Any] = {
            "working_draw_count": int(len(duration_draws)),
            "duration_posterior_summaries": {},
        }
        for column_name in [
            "duration_mean_placebo",
            "duration_mean_treatment",
            "duration_mean_contrast",
        ]:
            values = duration_draws[column_name].to_numpy(dtype=float)
            mcse_mean = 0.0
            if values.size > 1:
                mcse_mean = float(np.std(values, ddof=1) / np.sqrt(values.size))
            summary["duration_posterior_summaries"][column_name] = {
                "mean": float(np.mean(values)),
                "sd": float(np.std(values, ddof=1)) if values.size > 1 else 0.0,
                "mcse_mean": mcse_mean,
                "q025": float(np.quantile(values, 0.025)),
                "median": float(np.quantile(values, 0.5)),
                "q975": float(np.quantile(values, 0.975)),
                "probability_direction": float(max(np.mean(values > 0), np.mean(values < 0))),
            }
        return summary

    @staticmethod
    def _scalar_summary(values: np.ndarray) -> dict[str, float]:
        vector = np.asarray(values, dtype=float).reshape(-1)
        if vector.size == 0:
            raise ValueError("Cannot summarize an empty vector")
        sd = float(np.std(vector, ddof=1)) if vector.size > 1 else 0.0
        mcse_mean = float(sd / np.sqrt(vector.size)) if vector.size > 1 else 0.0
        return {
            "mean": float(np.mean(vector)),
            "sd": sd,
            "mcse_mean": mcse_mean,
            "q025": float(np.quantile(vector, 0.025)),
            "median": float(np.quantile(vector, 0.5)),
            "q975": float(np.quantile(vector, 0.975)),
        }

    @staticmethod
    def _working_posterior_summary_from_fit_records(
        *,
        fit_records: list[dict[str, Any]],
        selected_positions_by_main_draw_index: dict[int, np.ndarray],
    ) -> dict[str, Any]:
        scalar_variables = [
            "alpha_on_control",
            "delta_alpha_on_treatment",
            "beta_on",
            "alpha_off_control",
            "delta_alpha_off_treatment",
            "beta_off",
        ]
        collected: dict[str, list[np.ndarray]] = {name: [] for name in scalar_variables}
        expected_duration_placebo_parts: list[np.ndarray] = []
        expected_duration_treatment_parts: list[np.ndarray] = []
        expected_duration_contrast_parts: list[np.ndarray] = []
        working_draw_count = 0

        for record in fit_records:
            posterior_dataset = EndpointCutModel._extract_posterior_samples(record)
            selected_positions = np.asarray(
                selected_positions_by_main_draw_index[int(record["main_draw_index"])],
                dtype=int,
            )
            working_draw_count += int(selected_positions.size)
            for variable_name in scalar_variables:
                if variable_name in posterior_dataset:
                    collected[variable_name].append(
                        np.asarray(posterior_dataset[variable_name].values[selected_positions], dtype=float)
                    )

            if "expected_duration_hours" in posterior_dataset:
                duration_array = posterior_dataset["expected_duration_hours"]
                duration_values = np.asarray(duration_array.values, dtype=float)
                if "sample" not in duration_array.dims:
                    raise ValueError(
                        "expected_duration_hours is missing sample dimension in pooled summary"
                    )
                sample_axis = duration_array.dims.index("sample")
                if sample_axis != 0:
                    duration_values = np.moveaxis(duration_values, sample_axis, 0)
                duration_values = duration_values[selected_positions, :]
                constant_data = EndpointCutModel._record_constant_data(record)
                treatment = np.asarray(constant_data["treatment"], dtype=int)
                placebo_mask = treatment == 0
                treatment_mask = treatment == 1
                if np.any(placebo_mask):
                    placebo_means = duration_values[:, placebo_mask].mean(axis=1)
                    expected_duration_placebo_parts.append(placebo_means)
                if np.any(treatment_mask):
                    treatment_means = duration_values[:, treatment_mask].mean(axis=1)
                    expected_duration_treatment_parts.append(treatment_means)
                if np.any(placebo_mask) and np.any(treatment_mask):
                    expected_duration_contrast_parts.append(treatment_means - placebo_means)

        summary: dict[str, Any] = {
            "working_draw_count": int(working_draw_count),
            "posterior_summaries": {},
        }
        for variable_name, parts in collected.items():
            if not parts:
                continue
            summary["posterior_summaries"][variable_name] = EndpointCutModel._scalar_summary(
                np.concatenate(parts)
            )
        if expected_duration_placebo_parts:
            summary["posterior_summaries"]["expected_duration_mean_placebo"] = (
                EndpointCutModel._scalar_summary(
                    np.concatenate(expected_duration_placebo_parts)
                )
            )
        if expected_duration_treatment_parts:
            summary["posterior_summaries"]["expected_duration_mean_treatment"] = (
                EndpointCutModel._scalar_summary(
                    np.concatenate(expected_duration_treatment_parts)
                )
            )
        if expected_duration_contrast_parts:
            summary["posterior_summaries"]["expected_duration_mean_contrast"] = (
                EndpointCutModel._scalar_summary(
                    np.concatenate(expected_duration_contrast_parts)
                )
            )
        return summary

    @staticmethod
    def _write_working_posterior_k_sensitivity_outputs(
        *,
        definition_root: Path,
        endpoint_definition: str,
        experiment_rows: list[dict[str, Any]],
        experiment_manifests: list[dict[str, Any]],
        k_grid: list[int],
        compare_methods: list[str],
    ) -> tuple[list[Path], dict[str, Any]]:
        manifest: dict[str, Any] = {
            "endpoint_definition": endpoint_definition,
            "k_grid": [int(value) for value in k_grid],
            "methods": [str(method_name) for method_name in compare_methods],
            "experiments": experiment_manifests,
        }
        summary = pd.DataFrame(experiment_rows).sort_values(["method", "K"], kind="stable").reset_index(
            drop=True
        )
        summary_path = definition_root / "cut_k_sensitivity_summary.csv"
        summary.to_csv(summary_path, index=False)
        comparison_path = definition_root / "cut_k_sensitivity_comparison.csv"
        comparison = pd.DataFrame()
        comparison.to_csv(comparison_path, index=False)
        manifest_path = definition_root / "cut_k_sensitivity_manifest.json"
        manifest["summary_path"] = str(summary_path)
        manifest["comparison_path"] = str(comparison_path)
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
        return [summary_path, comparison_path, manifest_path], {
            "summary_path": str(summary_path),
            "comparison_path": str(comparison_path),
            "manifest_path": str(manifest_path),
            "k_grid": [int(value) for value in k_grid],
            "methods": [str(method_name) for method_name in compare_methods],
            "experiment_count": int(len(experiment_manifests)),
        }

    @staticmethod
    def _coerce_severity_matrix(
        *,
        severity_draw_by_day: np.ndarray,
        n_participants: int,
        n_days: int,
    ) -> np.ndarray:
        severity_matrix = np.asarray(severity_draw_by_day, dtype=float)
        if severity_matrix.ndim != 2:
            raise ValueError(
                "severity_draw_by_day must be a 2D array with shape (D, N) or (N, D)"
            )
        if severity_matrix.shape == (n_days, n_participants):
            severity_matrix = np.transpose(severity_matrix, (1, 0))
        elif severity_matrix.shape == (n_participants, n_days):
            pass
        elif severity_matrix.shape[0] == n_participants and severity_matrix.shape[1] < n_days:
            padded = np.zeros((n_participants, n_days), dtype=float)
            padded[:, : severity_matrix.shape[1]] = severity_matrix
            severity_matrix = padded
        elif severity_matrix.shape[1] == n_participants and severity_matrix.shape[0] < n_days:
            padded = np.zeros((n_participants, n_days), dtype=float)
            transposed = np.transpose(severity_matrix, (1, 0))
            padded[:, : transposed.shape[1]] = transposed
            severity_matrix = padded
        else:
            raise ValueError(
                "severity_draw_by_day shape must match endpoint Markov data; got "
                f"{severity_matrix.shape}, expected {(n_days, n_participants)} or "
                f"{(n_participants, n_days)}"
            )
        return severity_matrix

    @staticmethod
    def _expected_duration_hours_analytic(
        *,
        severity_by_day: np.ndarray,
        treatment: np.ndarray,
        interval_length_hours: np.ndarray,
        alpha_on_control: float,
        delta_alpha_on_treatment: float,
        beta_on: float,
        alpha_off_control: float,
        delta_alpha_off_treatment: float,
        beta_off: float,
    ) -> np.ndarray:
        treatment_centered = np.asarray(treatment, dtype=float) - 0.5
        severity_matrix = np.asarray(severity_by_day, dtype=float)
        interval_lengths = np.asarray(interval_length_hours, dtype=float)
        n_participants, n_days = severity_matrix.shape
        if interval_lengths.shape[0] != n_days:
            raise ValueError("interval_length_hours length does not match severity_by_day")

        probability_qualified_start = np.zeros(n_participants, dtype=float)
        total_expected_duration = np.zeros(n_participants, dtype=float)

        for day_index in range(n_days):
            severity_today = severity_matrix[:, day_index]
            hazard_on = np.exp(
                float(alpha_on_control)
                + float(delta_alpha_on_treatment) * treatment_centered
                + float(beta_on) * severity_today
            )
            hazard_off = np.exp(
                float(alpha_off_control)
                + float(delta_alpha_off_treatment) * treatment_centered
                + float(beta_off) * severity_today
            )
            total_hazard = hazard_on + hazard_off
            stationary_probability = hazard_on / total_hazard
            survival_factor = np.exp(-total_hazard * float(interval_lengths[day_index]))
            expected_qualified_time = (
                stationary_probability * float(interval_lengths[day_index])
                + (probability_qualified_start - stationary_probability)
                * (1.0 - survival_factor)
                / total_hazard
            )
            probability_qualified_end = stationary_probability + (
                probability_qualified_start - stationary_probability
            ) * survival_factor
            total_expected_duration += expected_qualified_time
            probability_qualified_start = probability_qualified_end

        return total_expected_duration

    @staticmethod
    def _write_duration_outputs(
        *,
        definition_root: Path,
        endpoint_definition: str,
        fit_records: list[dict[str, Any]],
        prepared_sources_by_main_draw_index: dict[int, PreparedPosteriorSource] | None = None,
        base_seed: int,
        working_draw_target: int,
        draw_selection_method: str,
        output_suffix: str = "",
        severity_draw_lookup: dict[int, np.ndarray] | None = None,
    ) -> tuple[list[Path], dict[str, Any]]:
        fit_count = len(fit_records)
        allocation = EndpointCutModel._allocate_working_draws(
            fit_count=fit_count,
            target_draws=int(working_draw_target),
        )
        working_rows: list[dict[str, Any]] = []
        working_draw_index = 0
        placebo_key = "duration_mean_placebo"
        treatment_key = "duration_mean_treatment"
        contrast_key = "duration_mean_contrast"

        print(
            f"Running analytic duration post-processing for {endpoint_definition}{output_suffix} "
            f"with {int(working_draw_target)} working draws"
        )
        for fit_index, (record, draw_count) in enumerate(zip(fit_records, allocation, strict=False), start=1):
            print(f"  duration source [{fit_index}/{fit_count}] main_draw={record['main_draw_index']} draws={draw_count}")
            posterior_dataset = EndpointCutModel._extract_posterior_samples(record)
            total_draws = int(posterior_dataset.sizes["sample"])
            if draw_count > total_draws:
                raise ValueError(
                    f"Requested {draw_count} working draws from fit {record['output_dir']} with only {total_draws} posterior draws"
                )
            source = None
            if prepared_sources_by_main_draw_index is not None:
                source = prepared_sources_by_main_draw_index.get(int(record["main_draw_index"]))
            if source is None:
                source = prepare_posterior_source(
                    stan_file=Path(str(record["attrs"].get("stan_file", ""))),
                    data_dict=EndpointCutModel._record_stan_data(record),
                    posterior_csv_files=record["posterior_csv_files"],
                    label=(
                        f"endpoint_cut_model_{endpoint_definition}_main_draw_"
                        f"{int(record['main_draw_index'])}_duration"
                    ),
                )
            selection = select_positions_from_source(
                source=source,
                method=draw_selection_method,
                m=int(draw_count),
                seed=int(base_seed) + 7000 + fit_index,
            )
            selected_positions = np.asarray(selection["selected_positions"], dtype=int)

            constant_data = EndpointCutModel._record_constant_data(record)
            treatment = np.asarray(constant_data["treatment"], dtype=int)
            interval_length_hours = np.asarray(
                constant_data["interval_length_hours"], dtype=float
            ).reshape(-1)
            n_participants = int(treatment.shape[0])
            n_days = int(interval_length_hours.shape[0])
            if severity_draw_lookup is None:
                severity_by_day = np.asarray(
                    constant_data["severity_by_day"], dtype=float
                )
            else:
                severity_draw = severity_draw_lookup[int(record["main_draw_index"])]
                severity_by_day = EndpointCutModel._coerce_severity_matrix(
                    severity_draw_by_day=severity_draw,
                    n_participants=n_participants,
                    n_days=n_days,
                )
            treatment = np.asarray(constant_data["treatment"], dtype=int)
            placebo_mask = treatment == 0
            treatment_mask = treatment == 1
            sample_chain = np.asarray(posterior_dataset.coords["chain"].values)
            sample_draw = np.asarray(posterior_dataset.coords["draw"].values)

            for sample_position in selected_positions:
                alpha_on_control = float(
                    posterior_dataset["alpha_on_control"].values[sample_position]
                )
                delta_alpha_on_treatment = float(
                    posterior_dataset["delta_alpha_on_treatment"].values[sample_position]
                )
                beta_on = float(posterior_dataset["beta_on"].values[sample_position])
                alpha_off_control = float(
                    posterior_dataset["alpha_off_control"].values[sample_position]
                )
                delta_alpha_off_treatment = float(
                    posterior_dataset["delta_alpha_off_treatment"].values[sample_position]
                )
                beta_off = float(posterior_dataset["beta_off"].values[sample_position])

                expected_duration_by_participant = (
                    EndpointCutModel._expected_duration_hours_analytic(
                        severity_by_day=severity_by_day,
                        treatment=treatment,
                        interval_length_hours=interval_length_hours,
                        alpha_on_control=alpha_on_control,
                        delta_alpha_on_treatment=delta_alpha_on_treatment,
                        beta_on=beta_on,
                        alpha_off_control=alpha_off_control,
                        delta_alpha_off_treatment=delta_alpha_off_treatment,
                        beta_off=beta_off,
                    )
                )
                mean_duration_placebo = float(expected_duration_by_participant[placebo_mask].mean())
                mean_duration_treatment = float(expected_duration_by_participant[treatment_mask].mean())
                working_rows.append(
                    {
                        "working_draw_index": int(working_draw_index),
                        "source_fit_index": int(fit_index),
                        "source_main_draw_index": int(record["main_draw_index"]),
                        "source_fit_uuid": str(record["fit_uuid"]),
                        "source_netcdf_path": "" if record.get("netcdf_path") is None else str(record["netcdf_path"]),
                        "source_metadata_path": "" if record.get("metadata_path") is None else str(record["metadata_path"]),
                        "source_chain": int(sample_chain[sample_position]),
                        "source_draw": int(sample_draw[sample_position]),
                        placebo_key: mean_duration_placebo,
                        treatment_key: mean_duration_treatment,
                        contrast_key: mean_duration_treatment - mean_duration_placebo,
                    }
                )
                working_draw_index += 1

        duration_draws = pd.DataFrame(working_rows)
        suffix = str(output_suffix)
        duration_csv_path = definition_root / f"cut_duration_working_posterior{suffix}.csv"
        duration_summary_path = definition_root / f"cut_duration_summary{suffix}.json"
        duration_manifest_path = definition_root / f"cut_duration_working_manifest{suffix}.json"
        duration_draws.to_csv(duration_csv_path, index=False)
        duration_summary = EndpointCutModel._duration_summary_from_dataframe(duration_draws)
        duration_summary_path.write_text(
            json.dumps(duration_summary, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        duration_manifest = {
            "endpoint_definition": endpoint_definition,
            "working_draw_target": int(working_draw_target),
            "working_draw_count": int(len(duration_draws)),
            "auxiliary_fit_count": fit_count,
            "draw_allocation_by_fit": allocation,
            "draw_selection_method": draw_selection_method,
            "duration_posterior_csv_path": str(duration_csv_path),
            "duration_summary_path": str(duration_summary_path),
            "duration_summary": duration_summary,
            "duration_output_suffix": suffix,
        }
        duration_manifest_path.write_text(
            json.dumps(duration_manifest, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        return [duration_csv_path, duration_summary_path, duration_manifest_path], duration_manifest

    @staticmethod
    def _write_duration_outputs_gcomp(
        *,
        definition_root: Path,
        endpoint_definition: str,
        fit_records: list[dict[str, Any]],
        prepared_sources_by_main_draw_index: dict[int, PreparedPosteriorSource] | None = None,
        base_seed: int,
        working_draw_target: int,
        severity_control_lookup: dict[int, np.ndarray],
        severity_treatment_lookup: dict[int, np.ndarray],
        draw_selection_method: str,
        output_suffix: str = "_gcomp",
    ) -> tuple[list[Path], dict[str, Any]]:
        fit_count = len(fit_records)
        allocation = EndpointCutModel._allocate_working_draws(
            fit_count=fit_count,
            target_draws=int(working_draw_target),
        )
        working_rows: list[dict[str, Any]] = []
        working_draw_index = 0
        placebo_key = "duration_mean_placebo"
        treatment_key = "duration_mean_treatment"
        contrast_key = "duration_mean_contrast"

        print(
            f"Running analytic g-comp duration post-processing for {endpoint_definition} "
            f"with {int(working_draw_target)} working draws"
        )
        for fit_index, (record, draw_count) in enumerate(zip(fit_records, allocation, strict=False), start=1):
            print(f"  g-comp duration source [{fit_index}/{fit_count}] main_draw={record['main_draw_index']} draws={draw_count}")
            posterior_dataset = EndpointCutModel._extract_posterior_samples(record)
            total_draws = int(posterior_dataset.sizes["sample"])
            if draw_count > total_draws:
                raise ValueError(
                    f"Requested {draw_count} working draws from fit {record['output_dir']} with only {total_draws} posterior draws"
                )
            source = None
            if prepared_sources_by_main_draw_index is not None:
                source = prepared_sources_by_main_draw_index.get(int(record["main_draw_index"]))
            if source is None:
                source = prepare_posterior_source(
                    stan_file=Path(str(record["attrs"].get("stan_file", ""))),
                    data_dict=EndpointCutModel._record_stan_data(record),
                    posterior_csv_files=record["posterior_csv_files"],
                    label=(
                        f"endpoint_cut_model_{endpoint_definition}_main_draw_"
                        f"{int(record['main_draw_index'])}_gcomp_duration"
                    ),
                )
            selection = select_positions_from_source(
                source=source,
                method=draw_selection_method,
                m=int(draw_count),
                seed=int(base_seed) + 7000 + fit_index,
            )
            selected_positions = np.asarray(selection["selected_positions"], dtype=int)

            constant_data = EndpointCutModel._record_constant_data(record)
            interval_length_hours = np.asarray(
                constant_data["interval_length_hours"], dtype=float
            ).reshape(-1)
            n_days = int(interval_length_hours.shape[0])
            n_participants = int(np.asarray(constant_data["treatment"]).shape[0])
            severity_control = EndpointCutModel._coerce_severity_matrix(
                severity_draw_by_day=severity_control_lookup[int(record["main_draw_index"])],
                n_participants=n_participants,
                n_days=n_days,
            )
            severity_treatment = EndpointCutModel._coerce_severity_matrix(
                severity_draw_by_day=severity_treatment_lookup[int(record["main_draw_index"])],
                n_participants=n_participants,
                n_days=n_days,
            )
            treatment_all_placebo = np.zeros(n_participants, dtype=int)
            treatment_all_treatment = np.ones(n_participants, dtype=int)
            sample_chain = np.asarray(posterior_dataset.coords["chain"].values)
            sample_draw = np.asarray(posterior_dataset.coords["draw"].values)

            for sample_position in selected_positions:
                alpha_on_control = float(
                    posterior_dataset["alpha_on_control"].values[sample_position]
                )
                delta_alpha_on_treatment = float(
                    posterior_dataset["delta_alpha_on_treatment"].values[sample_position]
                )
                beta_on = float(posterior_dataset["beta_on"].values[sample_position])
                alpha_off_control = float(
                    posterior_dataset["alpha_off_control"].values[sample_position]
                )
                delta_alpha_off_treatment = float(
                    posterior_dataset["delta_alpha_off_treatment"].values[sample_position]
                )
                beta_off = float(posterior_dataset["beta_off"].values[sample_position])

                expected_duration_placebo = EndpointCutModel._expected_duration_hours_analytic(
                    severity_by_day=severity_control,
                    treatment=treatment_all_placebo,
                    interval_length_hours=interval_length_hours,
                    alpha_on_control=alpha_on_control,
                    delta_alpha_on_treatment=delta_alpha_on_treatment,
                    beta_on=beta_on,
                    alpha_off_control=alpha_off_control,
                    delta_alpha_off_treatment=delta_alpha_off_treatment,
                    beta_off=beta_off,
                )
                expected_duration_treatment = EndpointCutModel._expected_duration_hours_analytic(
                    severity_by_day=severity_treatment,
                    treatment=treatment_all_treatment,
                    interval_length_hours=interval_length_hours,
                    alpha_on_control=alpha_on_control,
                    delta_alpha_on_treatment=delta_alpha_on_treatment,
                    beta_on=beta_on,
                    alpha_off_control=alpha_off_control,
                    delta_alpha_off_treatment=delta_alpha_off_treatment,
                    beta_off=beta_off,
                )
                mean_duration_placebo = float(expected_duration_placebo.mean())
                mean_duration_treatment = float(expected_duration_treatment.mean())
                working_rows.append(
                    {
                        "working_draw_index": int(working_draw_index),
                        "source_fit_index": int(fit_index),
                        "source_main_draw_index": int(record["main_draw_index"]),
                        "source_fit_uuid": str(record["fit_uuid"]),
                        "source_netcdf_path": "" if record.get("netcdf_path") is None else str(record["netcdf_path"]),
                        "source_metadata_path": "" if record.get("metadata_path") is None else str(record["metadata_path"]),
                        "source_chain": int(sample_chain[sample_position]),
                        "source_draw": int(sample_draw[sample_position]),
                        placebo_key: mean_duration_placebo,
                        treatment_key: mean_duration_treatment,
                        contrast_key: mean_duration_treatment - mean_duration_placebo,
                    }
                )
                working_draw_index += 1

        duration_draws = pd.DataFrame(working_rows)
        duration_csv_path = definition_root / f"cut_duration_working_posterior{output_suffix}.csv"
        duration_summary_path = definition_root / f"cut_duration_summary{output_suffix}.json"
        duration_manifest_path = definition_root / f"cut_duration_working_manifest{output_suffix}.json"
        duration_draws.to_csv(duration_csv_path, index=False)
        duration_summary = EndpointCutModel._duration_summary_from_dataframe(duration_draws)
        duration_summary_path.write_text(
            json.dumps(duration_summary, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        duration_manifest = {
            "endpoint_definition": endpoint_definition,
            "working_draw_target": int(working_draw_target),
            "working_draw_count": int(len(duration_draws)),
            "auxiliary_fit_count": fit_count,
            "draw_allocation_by_fit": allocation,
            "draw_selection_method": draw_selection_method,
            "duration_posterior_csv_path": str(duration_csv_path),
            "duration_summary_path": str(duration_summary_path),
            "duration_summary": duration_summary,
            "duration_output_suffix": output_suffix,
        }
        duration_manifest_path.write_text(
            json.dumps(duration_manifest, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        return [duration_csv_path, duration_summary_path, duration_manifest_path], duration_manifest

    @staticmethod
    def _severity_mode_variants(severity_source_mode: str) -> list[str]:
        normalized = str(severity_source_mode).strip().lower()
        if normalized == "main":
            return ["main"]
        if normalized == "gcomp":
            return ["gcomp"]
        if normalized == "both":
            return ["main", "gcomp"]
        raise ValueError(
            "endpoint_cut_model.severity_source_mode must be one of "
            "{'main', 'gcomp', 'both'}"
        )

    @staticmethod
    def _gcomp_severity_lookup(
        *,
        severity_draws: np.ndarray,
        fit_records: list[dict[str, Any]],
    ) -> dict[int, np.ndarray]:
        lookup: dict[int, np.ndarray] = {}
        total_draws = int(severity_draws.shape[0])
        for record in fit_records:
            main_draw_index = int(record["main_draw_index"])
            if main_draw_index < 0 or main_draw_index >= total_draws:
                raise ValueError(
                    f"main_draw_index={main_draw_index} is outside available gcomp severity draws"
                )
            lookup[main_draw_index] = np.asarray(
                severity_draws[main_draw_index, :, :], dtype=float
            )
        return lookup

    @staticmethod
    def _write_combined_outputs(
        *,
        definition_root: Path,
        endpoint_definition: str,
        fit_records: list[dict[str, Any]],
        fit_records_by_main_draw_index: dict[int, dict[str, Any]],
        prepared_sources_by_main_draw_index: dict[int, PreparedPosteriorSource] | None = None,
        base_seed: int,
        working_draw_target: int,
        severity_source_mode: str,
        main_draw_selection_method: str,
        working_draw_selection_method: str,
        selection_plans: dict[str, dict[str, Any]] | None = None,
        k_grid: list[int] | None = None,
        severity_control_gcomp_draws: np.ndarray | None = None,
        severity_treatment_gcomp_draws: np.ndarray | None = None,
        observed_process_day: pd.DataFrame | None = None,
        severity_summary_by_day: pd.DataFrame | None = None,
    ) -> tuple[list[Path], dict[str, Any]]:
        print(f"Found {len(fit_records)} completed auxiliary fits for {endpoint_definition}")
        (
            combined_posterior,
            _combined_sample_stats,
            _combined_posterior_predictive,
            _observed_or_constant,
            provenance,
            details,
        ) = EndpointCutModel._extract_auxiliary_datasets(fit_records=fit_records)
        print(
            f"Validated consistent posterior draw count: {details['draws_per_auxiliary_fit']} per fit"
        )
        print(
            "Building equal-weight pooled posterior with "
            f"{details['combined_posterior_draw_count']} draws"
        )

        provenance_path = definition_root / "cut_posterior_full_provenance.csv"
        summary_path = definition_root / "cut_posterior_full_summary.json"
        manifest_path = definition_root / "cut_manifest_combined.json"

        provenance.to_csv(provenance_path, index=False)
        summary = EndpointCutModel._summary_from_posterior_dataset(
            posterior=combined_posterior,
            details=details,
        )
        summary_path.write_text(
            json.dumps(summary, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        duration_artifacts: list[Path] = []
        combined_duration_manifest: dict[str, Any] = {}
        variants = EndpointCutModel._severity_mode_variants(severity_source_mode)
        if "main" in variants:
            factual_artifacts, factual_manifest = EndpointCutModel._write_duration_outputs(
                definition_root=definition_root,
                endpoint_definition=endpoint_definition,
                fit_records=fit_records,
                prepared_sources_by_main_draw_index=prepared_sources_by_main_draw_index,
                base_seed=int(base_seed),
                working_draw_target=int(working_draw_target),
                draw_selection_method=working_draw_selection_method,
                output_suffix="",
            )
            duration_artifacts.extend(factual_artifacts)
            combined_duration_manifest["main_duration_manifest"] = factual_manifest
        if "gcomp" in variants:
            if severity_control_gcomp_draws is None or severity_treatment_gcomp_draws is None:
                raise ValueError(
                    "gcomp duration outputs requested but counterfactual severity draws are missing"
                )
            control_lookup = EndpointCutModel._gcomp_severity_lookup(
                severity_draws=severity_control_gcomp_draws,
                fit_records=fit_records,
            )
            treatment_lookup = EndpointCutModel._gcomp_severity_lookup(
                severity_draws=severity_treatment_gcomp_draws,
                fit_records=fit_records,
            )
            gcomp_artifacts, gcomp_manifest = (
                EndpointCutModel._write_duration_outputs_gcomp(
                    definition_root=definition_root,
                    endpoint_definition=endpoint_definition,
                    fit_records=fit_records,
                    prepared_sources_by_main_draw_index=prepared_sources_by_main_draw_index,
                    base_seed=int(base_seed) + 500000,
                    working_draw_target=int(working_draw_target),
                    severity_control_lookup=control_lookup,
                    severity_treatment_lookup=treatment_lookup,
                    draw_selection_method=working_draw_selection_method,
                    output_suffix="_gcomp",
                )
            )
            duration_artifacts.extend(gcomp_artifacts)
            combined_duration_manifest["gcomp_duration_manifest"] = gcomp_manifest
        k_sensitivity_artifacts: list[Path] = []
        k_sensitivity_manifest: dict[str, Any] | None = None
        if selection_plans is not None and k_grid is not None:
            k_sensitivity_artifacts, k_sensitivity_manifest = (
                EndpointCutModel._write_k_sensitivity_outputs(
                    definition_root=definition_root,
                    endpoint_definition=endpoint_definition,
                    fit_records_by_main_draw_index=fit_records_by_main_draw_index,
                    prepared_sources_by_main_draw_index=(
                        prepared_sources_by_main_draw_index or {}
                    ),
                    base_seed=base_seed,
                    working_draw_target=working_draw_target,
                    severity_source_mode=severity_source_mode,
                    severity_control_gcomp_draws=severity_control_gcomp_draws,
                    severity_treatment_gcomp_draws=severity_treatment_gcomp_draws,
                    selection_plans=selection_plans,
                    k_grid=k_grid,
                    primary_method=main_draw_selection_method,
                    working_draw_selection_method=working_draw_selection_method,
                )
            )
        duration_diagnostic_artifacts: list[Path] = []
        if observed_process_day is not None and severity_summary_by_day is not None:
            duration_diagnostic_artifacts = (
                EndpointCutModel._write_pooled_duration_diagnostics(
                    definition_root=definition_root,
                    posterior=combined_posterior,
                    observed_process_day=observed_process_day,
                    severity_summary_by_day=severity_summary_by_day,
                )
            )

        base_manifest = EndpointCutModel._read_json_if_exists(
            definition_root / "cut_manifest.json"
        )
        combined_manifest = dict(base_manifest)
        combined_manifest.update(
            {
                "endpoint_definition": endpoint_definition,
                "auxiliary_fit_count": int(details["auxiliary_fit_count"]),
                "draws_per_auxiliary_fit": int(details["draws_per_auxiliary_fit"]),
                "combined_posterior_draw_count": int(details["combined_posterior_draw_count"]),
                "cut_posterior_full_provenance_path": str(provenance_path),
                "cut_posterior_full_summary_path": str(summary_path),
                "cut_pooling_method": "equal_weight_concatenation",
                "severity_source_mode": severity_source_mode,
                "main_draw_selection_method": main_draw_selection_method,
                "working_draw_selection_method": working_draw_selection_method,
                "auxiliary_fit_uuids": [str(record["fit_uuid"]) for record in fit_records],
                "auxiliary_fit_netcdf_paths": [
                    "" if record.get("netcdf_path") is None else str(record["netcdf_path"])
                    for record in fit_records
                ],
                "auxiliary_fit_metadata_paths": [
                    "" if record.get("metadata_path") is None else str(record["metadata_path"])
                    for record in fit_records
                ],
                "selected_main_draw_indices": [int(record["main_draw_index"]) for record in fit_records],
            }
        )
        if selection_plans is not None:
            combined_manifest["main_draw_selection_plans"] = {
                method_name: {
                    "candidate_draw_count": int(plan["candidate_draw_count"]),
                    "seed": int(plan["seed"]),
                    "selected_main_draw_indices": [
                        int(value) for value in plan["selected_main_draw_indices"]
                    ],
                    "ordered_selected_main_draw_indices": [
                        int(value) for value in plan["ordered_selected_main_draw_indices"]
                    ],
                    "k_subsets": {
                        str(key): [int(value) for value in values]
                        for key, values in plan["k_subsets"].items()
                    },
                }
                for method_name, plan in selection_plans.items()
            }
        if k_grid is not None:
            combined_manifest["cut_k_sensitivity_grid"] = [int(value) for value in k_grid]
        combined_manifest.update(combined_duration_manifest)
        if k_sensitivity_manifest is not None:
            combined_manifest["k_sensitivity_manifest"] = k_sensitivity_manifest
        manifest_path.write_text(
            json.dumps(combined_manifest, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        print(f"Completed pooled posterior for {endpoint_definition}")
        return [
            provenance_path,
            summary_path,
            manifest_path,
            *duration_artifacts,
            *k_sensitivity_artifacts,
            *duration_diagnostic_artifacts,
        ], combined_manifest

    def _export_inference(
        self,
        *,
        posterior_fit: Any,
        prior_fit: Any | None,
        data: dict[str, Any],
        output_dir: Path,
        run_metadata: dict[str, Any],
    ) -> Path:
        if data.get("compute_gq", 1) == 0:
            posterior_rep = []
            prior_rep = []
        else:
            posterior_rep, prior_rep = posterior_predictive_vars(
                posterior_fit,
                prior_fit=prior_fit,
            )
        constant_data, extra_attrs = split_constant_data_and_attrs(data)

        observed_data: dict[str, Any] = {}
        for rep_name in posterior_rep:
            base = rep_name.removesuffix("_rep")
            if base not in data:
                continue
            try:
                observed_data[base] = np.asarray(data[base])
            except Exception:
                continue

        from_cmdstan_kwargs: dict[str, Any] = {
            "posterior": posterior_fit,
            "posterior_predictive": posterior_rep,
            "observed_data": observed_data,
            "constant_data": constant_data,
            "save_warmup": False,
            "dims": {},
        }
        if prior_fit is not None:
            from_cmdstan_kwargs["prior"] = prior_fit
            from_cmdstan_kwargs["prior_predictive"] = prior_rep

        idata = az.from_cmdstanpy(**from_cmdstan_kwargs)
        idata.attrs.update(sanitize_netcdf_attrs(extra_attrs))
        idata.attrs.update(sanitize_netcdf_attrs(run_metadata))

        netcdf_path = output_dir / f"{self.name}_fit.nc"
        write_netcdf_compressed(idata, netcdf_path)
        return netcdf_path

    def _run_fit(
        self,
        *,
        context: ModelExecutionContext,
        outputs_dir: Path,
        output_dir: Path,
        runner: Any,
        data: dict[str, Any],
        seed: int | None,
        extra_metadata: dict[str, Any],
        action: str,
        task_family: str,
        export_netcdf: bool = True,
    ) -> RunArtifacts:
        result = run_stan_sampling(
            model_name=self.name,
            stan_file=self.posterior_stan_file(),
            data=data,
            data_path=outputs_dir,
            output_dir=output_dir,
            chains=runner.chains,
            iter_warmup=runner.warmup,
            iter_sampling=runner.sampling,
            parallel_chains=runner.parallel_chains,
            seed=seed,
            sig_figs=runner.sig_figs,
            show_console=runner.show_console,
            action=action,
            task_family=task_family,
            extra_metadata={
                "study": context.study_context.study_name,
                "config_path": str(context.study_context.config_path),
                **extra_metadata,
            },
        )
        if result.posterior_fit is None:
            return result.artifacts
        EndpointCutModel._write_fit_metadata(
            output_dir=output_dir,
            data=result.data,
            run_metadata=result.artifacts.run_metadata,
        )
        if export_netcdf:
            result.artifacts.netcdf_path = self._export_inference(
                posterior_fit=result.posterior_fit,
                prior_fit=result.prior_fit,
                data=result.data,
                output_dir=output_dir,
                run_metadata=result.artifacts.run_metadata,
            )
        return result.artifacts

    def _reuse_or_run_auxiliary_fit(
        self,
        *,
        context: ModelExecutionContext,
        outputs_dir: Path,
        endpoint_definition: str,
        draw_output_dir: Path,
        main_draw_index: int,
        draw_seed: int | None,
        conditional_data: dict[str, Any],
        runner: Any,
        model_settings: Any,
        main_fit_uuid: str,
        main_variant: str,
        allow_new_fits: bool,
    ) -> tuple[dict[str, Any], list[Path]]:
        existing_record = None
        if draw_output_dir.exists():
            existing_record = EndpointCutModel._existing_fit_record(
                output_dir=draw_output_dir,
                endpoint_definition=endpoint_definition,
            )
            if existing_record is not None:
                if int(existing_record["main_draw_index"]) != int(main_draw_index):
                    raise ValueError(
                        f"Existing fit in {draw_output_dir} is for main_draw_index="
                        f"{existing_record['main_draw_index']}, expected {main_draw_index}"
                    )
                print(
                    f"  reusing existing fit main_draw={main_draw_index} at {draw_output_dir.name}"
                )
                artifacts = [
                    path
                    for path in [
                        existing_record["netcdf_path"],
                        existing_record["metadata_path"],
                        existing_record["summary_path"],
                        existing_record["diagnose_path"],
                    ]
                    if path is not None
                ]
                return existing_record, artifacts
            if not allow_new_fits:
                raise RuntimeError(
                    f"Existing directory {draw_output_dir} does not contain a completed fit; "
                    "refusing to touch it during combine-only validation"
                )
            raise RuntimeError(
                f"Refusing to write into existing incomplete directory {draw_output_dir}; "
                "this may belong to an ongoing fit"
            )

        if not allow_new_fits:
            raise RuntimeError(
                f"Missing completed auxiliary fit for main_draw={main_draw_index} in {draw_output_dir}"
            )

        print(f"  fitting main_draw={main_draw_index} -> {draw_output_dir.name}")
        artifacts = self._run_fit(
            context=context,
            outputs_dir=outputs_dir,
            output_dir=draw_output_dir,
            runner=runner,
            data=conditional_data,
            seed=None if draw_seed is None else int(draw_seed),
            action="fit",
            task_family="cut_auxiliary_fit",
            export_netcdf=False,
            extra_metadata={
                "variant": main_variant,
                "endpoint_definition": endpoint_definition,
                "max_study_day": int(model_settings.max_study_day),
                "bin_width_hours": float(model_settings.endpoint_bin_width_hours),
                "model_family": self.name,
                "cut_main_model_name": str(model_settings.cut_main_model_name),
                "cut_main_fit_uuid": main_fit_uuid,
                "cut_main_draw_index": int(main_draw_index),
                "cut_endpoint_definition": endpoint_definition,
            },
        )
        fit_record = EndpointCutModel._existing_fit_record(
            output_dir=draw_output_dir,
            endpoint_definition=endpoint_definition,
        )
        if fit_record is None:
            raise RuntimeError(f"Completed fit could not be rediscovered in {draw_output_dir}")
        print(f"  completed fit main_draw={main_draw_index} fit_uuid={fit_record['fit_uuid']}")
        artifact_paths = EndpointCutModel._artifacts_to_paths(artifacts)
        if fit_record.get("metadata_path") is not None:
            artifact_paths.append(fit_record["metadata_path"])
        return fit_record, artifact_paths

    def fit(self, context: ModelExecutionContext, settings: Any) -> ActionResult:
        """Run the endpoint_cut_model cut-posterior duration workflow.

        Performs the main model fit + cut-posterior sampling over selected
        main-model draws, then assembles per-endpoint duration fits.
        Records artifacts and metadata for the ActionResult.
        """
        model_settings = settings.models.endpoint_cut_model
        runner = model_settings.runner
        prior_data = self._prior_data_from_settings(model_settings)
        severity_source_mode = str(getattr(model_settings, "severity_source_mode", "both"))
        endpoint_definitions = [
            str(defn).strip() for defn in model_settings.endpoint_definitions
        ]
        endpoint_definitions = [defn for defn in endpoint_definitions if defn]
        if not endpoint_definitions:
            raise ValueError("endpoint_cut_model.endpoint_definitions must not be empty")

        outputs_dir = Path(settings.study.outputs_dir).resolve()
        print(f"Loading main fit: {model_settings.cut_main_model_name}")
        main_fit_bundle = self._load_main_fit(
            outputs_dir=outputs_dir,
            model_name=str(model_settings.cut_main_model_name),
        )
        main_idata = main_fit_bundle["idata"]
        main_data = main_fit_bundle["data"]
        severity_bundle = self._build_severity_participant_draws(
            idata=main_idata, data=main_data
        )
        severity_draws = np.asarray(
            severity_bundle["severity_participant_draws"],
            dtype=float,
        )
        severity_day_labels = np.asarray(severity_bundle["day_labels"], dtype=int)

        requested_day_values = [
            int(day_raw)
            for day_raw in main_data.get("day_raw_values", severity_day_labels.tolist())
            if int(day_raw) <= int(model_settings.max_study_day)
        ]
        day_positions = [
            int(np.where(severity_day_labels == day_raw)[0][0])
            for day_raw in requested_day_values
            if np.any(severity_day_labels == day_raw)
        ]
        if not day_positions:
            raise ValueError("No overlapping timeseries_glm day labels for endpoint_cut_model")

        severity_draws = severity_draws[:, day_positions, :]
        severity_control_gcomp_draws = severity_bundle.get(
            "severity_control_gcomp_participant_draws"
        )
        severity_treatment_gcomp_draws = severity_bundle.get(
            "severity_treatment_gcomp_participant_draws"
        )
        if severity_control_gcomp_draws is not None:
            severity_control_gcomp_draws = np.asarray(
                severity_control_gcomp_draws, dtype=float
            )[:, day_positions, :]
        if severity_treatment_gcomp_draws is not None:
            severity_treatment_gcomp_draws = np.asarray(
                severity_treatment_gcomp_draws, dtype=float
            )[:, day_positions, :]
        if "gcomp" in EndpointCutModel._severity_mode_variants(severity_source_mode):
            if severity_control_gcomp_draws is None or severity_treatment_gcomp_draws is None:
                raise ValueError(
                    "severity_source_mode requests gcomp outputs, but the latest timeseries_glm fit "
                    "is missing severity_control_gcomp or severity_treatment_gcomp"
                )
        selected_day_values = [int(severity_day_labels[pos]) for pos in day_positions]
        endpoint_day_values = list(selected_day_values)
        endpoint_eval_day_end = int(model_settings.max_study_day) + 2
        for extra_day in range(int(model_settings.max_study_day) + 1, endpoint_eval_day_end + 1):
            if extra_day not in endpoint_day_values:
                endpoint_day_values.append(int(extra_day))
        participant_pid_values = [int(pid) for pid in main_data.get("participant_pid_values", [])]
        if not participant_pid_values:
            raise ValueError("timeseries_glm fit is missing participant_pid_values")

        total_main_draws = int(severity_draws.shape[0])
        cut_draw_count = min(int(model_settings.cut_posterior_draw_count), total_main_draws)
        if cut_draw_count <= 0:
            raise ValueError("cut_posterior_draw_count must be >= 1")
        prepared_main_source = prepare_posterior_source(
            stan_file=Path(str(main_fit_bundle["metadata"].get("stan_file", ""))),
            data_dict=main_data,
            posterior_csv_files=posterior_csv_files_from_metadata(main_fit_bundle["metadata"]),
            label="timeseries_glm_main_fit",
        )
        main_draw_selection_method = self._normalize_draw_selection_method(
            str(getattr(model_settings, "cut_main_draw_selection_method", "random"))
        )
        working_draw_selection_method = self._normalize_draw_selection_method(
            str(getattr(model_settings, "cut_working_draw_selection_method", "random"))
        )

        base_seed = (
            int(runner.seed)
            if runner.seed is not None
            else int(np.random.SeedSequence().generate_state(1, dtype=np.uint32)[0])
        )
        selection_plans = self._main_draw_selection_plans(
            prepared_main_source=prepared_main_source,
            total_main_draws=total_main_draws,
            cut_draw_count=cut_draw_count,
            base_seed=base_seed,
            methods=[main_draw_selection_method],
            k_grid=[int(cut_draw_count)],
        )
        selected_main_draw_indices = np.asarray(
            selection_plans[main_draw_selection_method]["selected_main_draw_indices"],
            dtype=int,
        )
        all_required_main_draw_indices = sorted(
            {
                int(value)
                for plan in selection_plans.values()
                for value in plan["ordered_selected_main_draw_indices"]
            }
        )
        print(
            f"Selected K={len(selected_main_draw_indices)} main posterior draws from N={total_main_draws}"
        )

        all_artifacts: list[Path] = []
        manifests_by_definition: dict[str, str] = {}
        output_dirs_by_definition: dict[str, str] = {}
        fits_by_definition: dict[str, list[str]] = {}
        main_fit_uuid = str(main_fit_bundle["metadata"].get("fit_uuid", ""))
        main_variant = str(main_fit_bundle["metadata"].get("variant", settings.study.variant))

        for idx, endpoint_definition in enumerate(endpoint_definitions, start=1):
            print(f"[{idx}/{len(endpoint_definitions)}] endpoint_definition={endpoint_definition}")
            definition_root = self._definition_root(
                outputs_dir=outputs_dir,
                endpoint_definition=endpoint_definition,
                output_tag=str(getattr(model_settings, "cut_output_tag", "")),
            )
            print(f"Overwriting existing endpoint_cut_model outputs in {definition_root}")
            self._reset_definition_root(definition_root)
            output_dirs_by_definition[endpoint_definition] = str(definition_root)
            print("Building observed process data")
            observed_process_data = self.build_observed_process_data(
                outputs_dir=outputs_dir,
                variant=main_variant,
                endpoint_definition=endpoint_definition,
                max_study_day=int(model_settings.max_study_day),
                endpoint_bin_width_hours=float(model_settings.endpoint_bin_width_hours),
                participant_pid_values=participant_pid_values,
                day_raw_values=endpoint_day_values,
            )
            observed_artifacts, observed_process_day, _ = (
                self._write_observed_process_diagnostics(
                    definition_root=definition_root,
                    observed_process_data=observed_process_data,
                )
            )
            all_artifacts.extend(observed_artifacts)
            severity_artifacts, severity_summary_by_day = (
                self._write_selected_draw_severity_diagnostics(
                    definition_root=definition_root,
                    observed_process_data=observed_process_data,
                    severity_draws=severity_draws,
                    selected_main_draw_indices=selected_main_draw_indices,
                )
            )
            all_artifacts.extend(severity_artifacts)
            observed_process_data.update(prior_data)

            fit_records_by_main_draw_index: dict[int, dict[str, Any]] = {}
            fit_ids: list[str] = []
            print(
                f"Submitting {len(all_required_main_draw_indices)} auxiliary fits with "
                f"max_workers={int(model_settings.cut_fit_concurrency)}"
            )

            def _run_single_draw(payload: tuple[int, int]) -> tuple[int, dict[str, Any], list[Path]]:
                draw_offset, main_draw_index = payload
                severity_draw = severity_draws[int(main_draw_index), :, :]
                conditional_data = EndpointCutModel.attach_cut_severity_draw(
                    observed_process_data=observed_process_data,
                    severity_draw_by_day=severity_draw,
                )
                draw_output_dir = definition_root / f"cut_draw_{int(main_draw_index):04d}"
                draw_seed = base_seed + idx * 100000 + draw_offset
                print(
                    f"  submitted [{draw_offset}/{len(all_required_main_draw_indices)}] "
                    f"main_draw={int(main_draw_index)}"
                )
                fit_record, fit_artifacts = self._reuse_or_run_auxiliary_fit(
                    context=context,
                    outputs_dir=outputs_dir,
                    endpoint_definition=endpoint_definition,
                    draw_output_dir=draw_output_dir,
                    main_draw_index=int(main_draw_index),
                    draw_seed=draw_seed,
                    conditional_data=conditional_data,
                    runner=runner,
                    model_settings=model_settings,
                    main_fit_uuid=main_fit_uuid,
                    main_variant=main_variant,
                    allow_new_fits=True,
                )
                return draw_offset, fit_record, fit_artifacts

            draw_payloads = [
                (draw_offset, int(main_draw_index))
                for draw_offset, main_draw_index in enumerate(all_required_main_draw_indices, start=1)
            ]
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=int(model_settings.cut_fit_concurrency)
            ) as executor:
                for draw_offset, fit_record, fit_artifacts in executor.map(
                    _run_single_draw, draw_payloads
                ):
                    print(
                        f"  completed [{draw_offset}/{len(all_required_main_draw_indices)}] "
                        f"fit_uuid={fit_record['fit_uuid']}"
                    )
                    fit_records_by_main_draw_index[int(fit_record["main_draw_index"])] = fit_record
                    fit_ids.append(str(fit_record["fit_uuid"]))
                    all_artifacts.extend(fit_artifacts)

            fit_records = self._fit_records_for_main_draw_indices(
                fit_records_by_main_draw_index=fit_records_by_main_draw_index,
                main_draw_indices=selection_plans[main_draw_selection_method][
                    "selected_main_draw_indices"
                ],
            )

            fits_by_definition[endpoint_definition] = fit_ids
            combined_artifacts, combined_manifest = self._write_combined_outputs(
                definition_root=definition_root,
                endpoint_definition=endpoint_definition,
                fit_records=fit_records,
                fit_records_by_main_draw_index=fit_records_by_main_draw_index,
                prepared_sources_by_main_draw_index=None,
                base_seed=base_seed,
                working_draw_target=int(model_settings.cut_duration_working_draws),
                severity_source_mode=severity_source_mode,
                main_draw_selection_method=main_draw_selection_method,
                working_draw_selection_method=working_draw_selection_method,
                severity_control_gcomp_draws=severity_control_gcomp_draws,
                severity_treatment_gcomp_draws=severity_treatment_gcomp_draws,
                observed_process_day=observed_process_day,
                severity_summary_by_day=severity_summary_by_day,
            )
            manifests_by_definition[endpoint_definition] = str(
                definition_root / "cut_manifest_combined.json"
            )
            all_artifacts.extend(combined_artifacts)

        return ActionResult(
            action="fit",
            study=context.study_context.study_name,
            model=self.name,
            message=(
                "cut auxiliary fits completed for endpoint definitions: "
                + ", ".join(endpoint_definitions)
            ),
            artifacts=all_artifacts,
            metadata={
                "fit_count": len(endpoint_definitions),
                "endpoint_definitions": endpoint_definitions,
                "main_fit_uuid": main_fit_uuid,
                "selected_main_draw_indices": [int(draw_index) for draw_index in selected_main_draw_indices.tolist()],
                "main_draw_selection_method": main_draw_selection_method,
                "working_draw_selection_method": working_draw_selection_method,
                "fits_by_definition": fits_by_definition,
                "output_dirs_by_definition": output_dirs_by_definition,
                "manifests_by_definition": manifests_by_definition,
            },
        )

    def validate(self, context: ModelExecutionContext, settings: Any) -> ActionResult:
        """Run validation / sensitivity for the cut-posterior model.

        By default this evaluates k-sensitivity (different numbers of
        duration bins). Can reuse existing auxiliary fits when the
        corresponding validation flag is set.
        """
        model_settings = settings.models.endpoint_cut_model
        runner = model_settings.runner
        validation_settings = getattr(model_settings, "validation", None)
        allow_fit_reuse = bool(
            getattr(validation_settings, "use_existing_auxiliary_fits", False)
        )
        if not allow_fit_reuse:
            return self.evaluate_k_sensitivity(context, settings)
        severity_source_mode = str(getattr(model_settings, "severity_source_mode", "both"))
        endpoint_definitions = [
            str(defn).strip() for defn in model_settings.endpoint_definitions
        ]
        endpoint_definitions = [defn for defn in endpoint_definitions if defn]
        if not endpoint_definitions:
            raise ValueError("endpoint_cut_model.endpoint_definitions must not be empty")

        outputs_dir = Path(settings.study.outputs_dir).resolve()
        all_artifacts: list[Path] = []
        manifests_by_definition: dict[str, str] = {}
        summary_by_definition: dict[str, Any] = {}
        base_seed = int(runner.seed) if runner.seed is not None else 123
        main_draw_selection_method = self._normalize_draw_selection_method(
            str(getattr(model_settings, "cut_main_draw_selection_method", "random"))
        )
        working_draw_selection_method = self._normalize_draw_selection_method(
            str(getattr(model_settings, "cut_working_draw_selection_method", "random"))
        )
        compare_methods = self._validation_compare_methods(model_settings)
        severity_control_gcomp_draws: np.ndarray | None = None
        severity_treatment_gcomp_draws: np.ndarray | None = None
        print(f"Loading main fit: {model_settings.cut_main_model_name}")
        main_fit_bundle = self._load_main_fit(
            outputs_dir=outputs_dir,
            model_name=str(model_settings.cut_main_model_name),
        )
        main_idata = main_fit_bundle["idata"]
        main_data = main_fit_bundle["data"]
        severity_bundle = self._build_severity_participant_draws(
            idata=main_idata, data=main_data
        )
        severity_day_labels = np.asarray(severity_bundle["day_labels"], dtype=int)
        requested_day_values = [
            int(day_raw)
            for day_raw in main_data.get("day_raw_values", severity_day_labels.tolist())
            if int(day_raw) <= int(model_settings.max_study_day)
        ]
        day_positions = [
            int(np.where(severity_day_labels == day_raw)[0][0])
            for day_raw in requested_day_values
            if np.any(severity_day_labels == day_raw)
        ]
        if not day_positions:
            raise ValueError("No overlapping timeseries_glm day labels for endpoint_cut_model")
        total_main_draws = int(np.asarray(severity_bundle["severity_participant_draws"]).shape[0])
        cut_draw_count = min(int(model_settings.cut_posterior_draw_count), total_main_draws)
        k_grid = self._k_sensitivity_grid(model_settings=model_settings, upper_bound=total_main_draws)
        prepared_main_source = prepare_posterior_source(
            stan_file=Path(str(main_fit_bundle["metadata"].get("stan_file", ""))),
            data_dict=main_data,
            posterior_csv_files=posterior_csv_files_from_metadata(main_fit_bundle["metadata"]),
            label="timeseries_glm_main_fit",
        )
        selection_plans = self._main_draw_selection_plans(
            prepared_main_source=prepared_main_source,
            total_main_draws=total_main_draws,
            cut_draw_count=cut_draw_count,
            base_seed=base_seed,
            methods=compare_methods,
            k_grid=k_grid,
        )
        if "gcomp" in EndpointCutModel._severity_mode_variants(severity_source_mode):
            severity_day_labels = np.asarray(severity_bundle["day_labels"], dtype=int)
            severity_control_gcomp_draws = np.asarray(
                severity_bundle["severity_control_gcomp_participant_draws"], dtype=float
            )[:, day_positions, :]
            severity_treatment_gcomp_draws = np.asarray(
                severity_bundle["severity_treatment_gcomp_participant_draws"], dtype=float
            )[:, day_positions, :]

        print("Combine-only validation: reusing completed endpoint_cut_model auxiliary fits")
        for idx, endpoint_definition in enumerate(endpoint_definitions, start=1):
            definition_root = self._definition_root(
                outputs_dir=outputs_dir,
                endpoint_definition=endpoint_definition,
                output_tag=str(getattr(model_settings, "cut_output_tag", "")),
            )
            print(f"[{idx}/{len(endpoint_definitions)}] Scanning existing auxiliary fits for {endpoint_definition}")
            fit_records = self._discover_existing_auxiliary_fits(
                definition_root=definition_root,
                endpoint_definition=endpoint_definition,
            )
            if not fit_records:
                raise RuntimeError(
                    f"No completed auxiliary fits found for endpoint_definition={endpoint_definition}"
                )
            fit_records_by_main_draw_index = {
                int(record["main_draw_index"]): record for record in fit_records
            }
            primary_fit_records = self._fit_records_for_main_draw_indices(
                fit_records_by_main_draw_index=fit_records_by_main_draw_index,
                main_draw_indices=selection_plans[main_draw_selection_method][
                    "selected_main_draw_indices"
                ],
            )
            combined_artifacts, combined_manifest = self._write_combined_outputs(
                definition_root=definition_root,
                endpoint_definition=endpoint_definition,
                fit_records=primary_fit_records,
                fit_records_by_main_draw_index=fit_records_by_main_draw_index,
                prepared_sources_by_main_draw_index=None,
                base_seed=base_seed,
                working_draw_target=int(model_settings.cut_duration_working_draws),
                severity_source_mode=severity_source_mode,
                main_draw_selection_method=main_draw_selection_method,
                working_draw_selection_method=working_draw_selection_method,
                selection_plans=selection_plans,
                k_grid=k_grid,
                severity_control_gcomp_draws=severity_control_gcomp_draws,
                severity_treatment_gcomp_draws=severity_treatment_gcomp_draws,
            )
            all_artifacts.extend(combined_artifacts)
            manifests_by_definition[endpoint_definition] = str(
                definition_root / "cut_manifest_combined.json"
            )
            summary_by_definition[endpoint_definition] = {
                "auxiliary_fit_count": combined_manifest.get("auxiliary_fit_count", 0),
                "draws_per_auxiliary_fit": combined_manifest.get("draws_per_auxiliary_fit", 0),
                "combined_posterior_draw_count": combined_manifest.get(
                    "combined_posterior_draw_count", 0
                ),
                "k_sensitivity_manifest": combined_manifest.get("k_sensitivity_manifest", {}),
            }
        return ActionResult(
            action="validate",
            study=context.study_context.study_name,
            model=self.name,
            message=(
                "k-grid validation written for endpoint definitions: "
                + ", ".join(endpoint_definitions)
            ),
            artifacts=all_artifacts,
            metadata={
                "endpoint_definitions": endpoint_definitions,
                "compare_methods": compare_methods,
                "cut_k_sensitivity_grid": [int(value) for value in k_grid],
                "manifests_by_definition": manifests_by_definition,
                "summary_by_definition": summary_by_definition,
            },
        )

    def evaluate_k_sensitivity(self, context: ModelExecutionContext, settings: Any) -> ActionResult:
        model_settings = settings.models.endpoint_cut_model
        runner = model_settings.runner
        validation_settings = getattr(model_settings, "validation", None)
        allow_fit_reuse = bool(
            getattr(validation_settings, "use_existing_auxiliary_fits", False)
        )
        prior_data = self._prior_data_from_settings(model_settings)
        severity_source_mode = str(getattr(model_settings, "severity_source_mode", "both"))
        endpoint_definitions = [
            str(defn).strip() for defn in model_settings.endpoint_definitions
        ]
        endpoint_definitions = [defn for defn in endpoint_definitions if defn]
        if not endpoint_definitions:
            raise ValueError("endpoint_cut_model.endpoint_definitions must not be empty")

        outputs_dir = Path(settings.study.outputs_dir).resolve()
        print(f"Loading main fit: {model_settings.cut_main_model_name}")
        main_fit_bundle = self._load_main_fit(
            outputs_dir=outputs_dir,
            model_name=str(model_settings.cut_main_model_name),
        )
        main_idata = main_fit_bundle["idata"]
        main_data = main_fit_bundle["data"]
        severity_bundle = self._build_severity_participant_draws(
            idata=main_idata, data=main_data
        )
        severity_draws = np.asarray(
            severity_bundle["severity_participant_draws"],
            dtype=float,
        )
        severity_day_labels = np.asarray(severity_bundle["day_labels"], dtype=int)

        requested_day_values = [
            int(day_raw)
            for day_raw in main_data.get("day_raw_values", severity_day_labels.tolist())
            if int(day_raw) <= int(model_settings.max_study_day)
        ]
        day_positions = [
            int(np.where(severity_day_labels == day_raw)[0][0])
            for day_raw in requested_day_values
            if np.any(severity_day_labels == day_raw)
        ]
        if not day_positions:
            raise ValueError("No overlapping timeseries_glm day labels for endpoint_cut_model")

        severity_draws = severity_draws[:, day_positions, :]
        severity_control_gcomp_draws: np.ndarray | None = None
        severity_treatment_gcomp_draws: np.ndarray | None = None
        if "gcomp" in EndpointCutModel._severity_mode_variants(severity_source_mode):
            severity_control_gcomp_draws = np.asarray(
                severity_bundle["severity_control_gcomp_participant_draws"], dtype=float
            )[:, day_positions, :]
            severity_treatment_gcomp_draws = np.asarray(
                severity_bundle["severity_treatment_gcomp_participant_draws"], dtype=float
            )[:, day_positions, :]

        selected_day_values = [int(severity_day_labels[pos]) for pos in day_positions]
        endpoint_day_values = list(selected_day_values)
        endpoint_eval_day_end = int(model_settings.max_study_day) + 2
        for extra_day in range(int(model_settings.max_study_day) + 1, endpoint_eval_day_end + 1):
            if extra_day not in endpoint_day_values:
                endpoint_day_values.append(int(extra_day))
        participant_pid_values = [int(pid) for pid in main_data.get("participant_pid_values", [])]
        if not participant_pid_values:
            raise ValueError("timeseries_glm fit is missing participant_pid_values")

        total_main_draws = int(severity_draws.shape[0])
        prepared_main_source = prepare_posterior_source(
            stan_file=Path(str(main_fit_bundle["metadata"].get("stan_file", ""))),
            data_dict=main_data,
            posterior_csv_files=posterior_csv_files_from_metadata(main_fit_bundle["metadata"]),
            label="timeseries_glm_main_fit",
        )

        compare_methods = self._validation_compare_methods(model_settings)
        k_grid = self._k_sensitivity_grid(model_settings=model_settings, upper_bound=total_main_draws)

        all_artifacts: list[Path] = []
        manifests_by_definition: dict[str, str] = {}
        summary_by_definition: dict[str, Any] = {}
        main_fit_uuid = str(main_fit_bundle["metadata"].get("fit_uuid", ""))
        main_variant = str(main_fit_bundle["metadata"].get("variant", settings.study.variant))
        working_draw_target = int(model_settings.cut_duration_working_draws)
        if working_draw_target <= 0:
            raise ValueError("cut_duration_working_draws must be >= 1")

        for idx, endpoint_definition in enumerate(endpoint_definitions, start=1):
            base_root = self._definition_root(
                outputs_dir=outputs_dir,
                endpoint_definition=endpoint_definition,
                output_tag=str(getattr(model_settings, "cut_output_tag", "")),
            )
            if allow_fit_reuse:
                definition_root = base_root / "k_sensitivity_eval" / "reuse_enabled"
            else:
                definition_root = (
                    base_root / "k_sensitivity_eval" / f"run_{uuid.uuid4().hex[:12]}"
                )
            definition_root.mkdir(parents=True, exist_ok=True)
            print(f"[{idx}/{len(endpoint_definitions)}] endpoint_definition={endpoint_definition}")
            observed_process_data = self.build_observed_process_data(
                outputs_dir=outputs_dir,
                variant=main_variant,
                endpoint_definition=endpoint_definition,
                max_study_day=int(model_settings.max_study_day),
                endpoint_bin_width_hours=float(model_settings.endpoint_bin_width_hours),
                participant_pid_values=participant_pid_values,
                day_raw_values=endpoint_day_values,
            )
            observed_process_data.update(prior_data)

            experiment_rows: list[dict[str, Any]] = []
            experiment_manifests: list[dict[str, Any]] = []
            for method_name in compare_methods:
                for k in k_grid:
                    experiment_root = self._k_sensitivity_experiment_root(
                        evaluation_root=definition_root,
                        method=method_name,
                        k=int(k),
                    )
                    experiment_root.mkdir(parents=True, exist_ok=True)
                    main_selection = select_positions_from_source(
                        source=prepared_main_source,
                        method=method_name,
                        m=int(k),
                    )
                    selected_main_draw_indices = sorted(
                        int(value) for value in np.asarray(main_selection["selected_positions"], dtype=int)
                    )
                    if any(
                        main_draw_index < 0 or main_draw_index >= total_main_draws
                        for main_draw_index in selected_main_draw_indices
                    ):
                        raise ValueError("Main draw selection returned out-of-range positions")

                    fit_records_by_main_draw_index: dict[int, dict[str, Any]] = {}
                    prepared_sources_by_main_draw_index: dict[int, PreparedPosteriorSource] = {}

                    def _run_single_draw(
                        main_draw_index: int,
                    ) -> tuple[dict[str, Any], PreparedPosteriorSource, list[Path]]:
                        severity_draw = severity_draws[int(main_draw_index), :, :]
                        conditional_data = EndpointCutModel.attach_cut_severity_draw(
                            observed_process_data=observed_process_data,
                            severity_draw_by_day=severity_draw,
                        )
                        draw_output_dir = experiment_root / f"cut_draw_{int(main_draw_index):04d}"
                        fit_record, fit_artifacts = self._reuse_or_run_auxiliary_fit(
                            context=context,
                            outputs_dir=outputs_dir,
                            endpoint_definition=endpoint_definition,
                            draw_output_dir=draw_output_dir,
                            main_draw_index=int(main_draw_index),
                            draw_seed=None,
                            conditional_data=conditional_data,
                            runner=runner,
                            model_settings=model_settings,
                            main_fit_uuid=main_fit_uuid,
                            main_variant=main_variant,
                            allow_new_fits=True,
                        )
                        source = prepare_posterior_source(
                            stan_file=Path(str(fit_record["attrs"].get("stan_file", ""))),
                            data_dict=conditional_data,
                            posterior_csv_files=fit_record["posterior_csv_files"],
                            label=(
                                f"endpoint_cut_model_{endpoint_definition}_{method_name}_k{int(k):03d}_"
                                f"main_draw_{int(main_draw_index)}"
                            ),
                        )
                        return fit_record, source, fit_artifacts

                    print(
                        f"Running independent experiment endpoint_definition={endpoint_definition} "
                        f"method={method_name} K={int(k)} with {len(selected_main_draw_indices)} auxiliary fits"
                    )
                    with concurrent.futures.ThreadPoolExecutor(
                        max_workers=int(model_settings.cut_fit_concurrency)
                    ) as executor:
                        for fit_record, source, fit_artifacts in executor.map(
                            _run_single_draw,
                            selected_main_draw_indices,
                        ):
                            fit_records_by_main_draw_index[int(fit_record["main_draw_index"])] = fit_record
                            prepared_sources_by_main_draw_index[int(fit_record["main_draw_index"])] = source
                            all_artifacts.extend(fit_artifacts)

                    selected_positions_by_main_draw_index: dict[int, np.ndarray] = {}
                    prepared_source_stats_by_main_draw_index: dict[str, dict[str, float | int]] = {}
                    draw_allocation = self._allocate_working_draws(
                        fit_count=len(selected_main_draw_indices),
                        target_draws=working_draw_target,
                    )
                    for main_draw_index in selected_main_draw_indices:
                        source = prepared_sources_by_main_draw_index[int(main_draw_index)]
                        draw_count = int(draw_allocation[len(selected_positions_by_main_draw_index)])
                        selection = select_positions_from_source(
                            source=source,
                            method=method_name,
                            m=draw_count,
                        )
                        selected_positions_by_main_draw_index[int(main_draw_index)] = np.asarray(
                            selection["selected_positions"],
                            dtype=int,
                        )
                        prepared_source_stats_by_main_draw_index[str(int(main_draw_index))] = dict(
                            source.stats
                        )

                    fit_records = self._fit_records_for_main_draw_indices(
                        fit_records_by_main_draw_index=fit_records_by_main_draw_index,
                        main_draw_indices=selected_main_draw_indices,
                    )
                    pooled_summary = self._working_posterior_summary_from_fit_records(
                        fit_records=fit_records,
                        selected_positions_by_main_draw_index=selected_positions_by_main_draw_index,
                    )
                    row: dict[str, Any] = {
                        "endpoint_definition": endpoint_definition,
                        "method": method_name,
                        "K": int(k),
                        "auxiliary_fit_count": int(len(fit_records)),
                        "working_draw_count": int(pooled_summary["working_draw_count"]),
                        "experiment_root": str(experiment_root),
                        "working_draw_target": int(working_draw_target),
                        "min_working_draws_per_fit": int(min(draw_allocation)),
                        "max_working_draws_per_fit": int(max(draw_allocation)),
                    }
                    for variable_name, stats in pooled_summary["posterior_summaries"].items():
                        row[f"{variable_name}_mean"] = stats["mean"]
                        row[f"{variable_name}_mcse"] = stats["mcse_mean"]
                        row[f"{variable_name}_q025"] = stats["q025"]
                        row[f"{variable_name}_q975"] = stats["q975"]
                    experiment_rows.append(row)

                    experiment_manifest = {
                        "endpoint_definition": endpoint_definition,
                        "method": method_name,
                        "K": int(k),
                        "allow_fit_reuse": allow_fit_reuse,
                        "experiment_root": str(experiment_root),
                        "selected_main_draw_indices": [
                            int(main_draw_index) for main_draw_index in selected_main_draw_indices
                        ],
                        "main_selection": {
                            "method": method_name,
                            "candidate_draw_count": int(main_selection["candidate_draw_count"]),
                            "upar_dimension": main_selection.get("upar_dimension"),
                            "selected_positions": [
                                int(value)
                                for value in np.asarray(
                                    main_selection["selected_positions"],
                                    dtype=int,
                                ).tolist()
                            ],
                        },
                        "working_selection_method": method_name,
                        "working_draw_target": int(working_draw_target),
                        "working_draw_count": int(pooled_summary["working_draw_count"]),
                        "draw_allocation_by_fit": draw_allocation,
                        "prepared_source_stats_by_main_draw_index": (
                            prepared_source_stats_by_main_draw_index
                        ),
                        "pooled_summary": pooled_summary,
                    }
                    experiment_manifest_path = (
                        experiment_root / "cut_k_sensitivity_experiment_manifest.json"
                    )
                    experiment_manifest_path.write_text(
                        json.dumps(experiment_manifest, indent=2, sort_keys=True),
                        encoding="utf-8",
                    )
                    all_artifacts.append(experiment_manifest_path)
                    experiment_manifests.append(
                        {
                            "endpoint_definition": endpoint_definition,
                            "method": method_name,
                            "K": int(k),
                            "experiment_root": str(experiment_root),
                            "manifest_path": str(experiment_manifest_path),
                        }
                    )

            k_artifacts, k_manifest = self._write_working_posterior_k_sensitivity_outputs(
                definition_root=definition_root,
                endpoint_definition=endpoint_definition,
                experiment_rows=experiment_rows,
                experiment_manifests=experiment_manifests,
                k_grid=k_grid,
                compare_methods=compare_methods,
            )
            all_artifacts.extend(k_artifacts)
            manifests_by_definition[endpoint_definition] = str(
                definition_root / "cut_k_sensitivity_manifest.json"
            )
            summary_by_definition[endpoint_definition] = k_manifest
            summary_by_definition[endpoint_definition]["allow_fit_reuse"] = allow_fit_reuse
            summary_by_definition[endpoint_definition]["evaluation_root"] = str(definition_root)
            summary_by_definition[endpoint_definition]["main_prepared_source_stats"] = dict(
                prepared_main_source.stats
            )

        return ActionResult(
            action="evaluate_k_sensitivity",
            study=context.study_context.study_name,
            model=self.name,
            message=(
                "k-sensitivity evaluation written for endpoint definitions: "
                + ", ".join(endpoint_definitions)
            ),
            artifacts=all_artifacts,
            metadata={
                "endpoint_definitions": endpoint_definitions,
                "compare_methods": compare_methods,
                "k_grid": [int(value) for value in k_grid],
                "allow_fit_reuse": allow_fit_reuse,
                "manifests_by_definition": manifests_by_definition,
                "summary_by_definition": summary_by_definition,
            },
        )
