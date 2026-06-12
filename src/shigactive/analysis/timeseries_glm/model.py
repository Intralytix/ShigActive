from __future__ import annotations

import concurrent.futures
import csv
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import NormalDist
from typing import Any
import uuid

import arviz as az
import numpy as np
import pandas as pd

from shigactive.analysis.base import ShigActiveModel
from shigactive.analysis.timeseries_glm.scenarios import (
    default_timeseries_glm_prior_profiles,
)
from shigactive.config import DEFAULT_OUTPUTS_DIR
from shigactive.munging.cfu_tables import prepare_cfu_measurement_tables_from_dataframes
from shigactive.munging.endpoint_process import resolve_endpoint_column
from shigactive.munging.stool_tables import raise_if_day_zero
from shigactive.analysis.stan import (
    RunArtifacts,
    posterior_predictive_vars,
    run_stan_sampling,
    sanitize_netcdf_attrs,
    split_constant_data_and_attrs,
    write_netcdf_compressed,
)
from shigactive.study.dataset import ShigActiveStudyDataset, load_shigactive_study_dataset
from shigactive.study.settings import ShigActiveSettings, TimeseriesGlmSettings
from shigactive.study.slices import IdentityStudySlice, LeaveClinicalParticipantOut
from shigactive.workflow import ActionResult, ModelExecutionContext


@dataclass(frozen=True)
class ValidationRunRecord:
    run_kind: str
    run_name: str
    output_dir: str
    summary_path: str | None
    diagnose_path: str | None
    netcdf_path: str | None
    fit_uuid: str
    run_group_uuid: str
    metadata: dict[str, Any]


class TimeseriesGlmModel(ShigActiveModel):
    """Orchestrator for the primary timeseries_glm Stan model."""

    name = "timeseries_glm"
    settings_key = "timeseries_glm"
    DEFAULT_PRIORS: dict[str, float] = {
        "stool_count_intercept_prior_mean": -5.0,
        "stool_count_intercept_prior_sd": 5.0,
        "severity_smoothing_sd": 1.0,
        "severity_smoothing_mean": 1.0,
        "prior_treatment_effect_mean": 0.0,
        "prior_treatment_effect_sd": 2.0,
        "prior_severity_sigma_sd": 1.0,
        "prior_day_residual_sigma_sd": 1.0,
        "average_human_temp_f": 98.6,
        "fever_severity_smoothing_sd": 1.0,
        "prior_fever_loading_sd": 2.0,
        "prior_fever_treatment_effect_sd": 1.5,
        "prior_fever_severity_sigma_sd": 1.0,
        "prior_fever_day_residual_sigma_sd": 1.0,
        "prior_sigma_fever_rate": 0.5,
        "rho_prior_mean": 0.9,
        "rho_prior_sd": 0.05,
        "prior_cutpoints_sd": 3.0,
        "prior_categorical_stool_loading_sd": 3.0,
        "prior_phi_cnt_rate": 3.0,
        "prior_dysentery_intercept_mean": -5.0,
        "prior_dysentery_intercept_sd": 3.0,
        "prior_dysentery_loading_sd": 3.0,
        "prior_w_int_mean": 0.0,
        "prior_w_int_sd": 5.0,
        "prior_w_load_sd": 3.0,
        "prior_w_shape_rate": 0.5,
        "prior_cfu_int_sd": 3.0,
        "prior_cfu_load_mean": 0.0,
        "prior_cfu_load_sd": 3.0,
        "prior_cfu_sample_sigma_rate": 0.5,
        "prior_conversion_factor_mean": 0.0,
        "prior_conversion_factor_sd": 1.0,
        "prior_alpha_direct_sd": 2.0,
        "prior_alpha_enrich_sd": 2.0,
        "prior_beta_direct_mean": 0.0,
        "prior_beta_direct_sd": 1.0,
        "prior_beta_enrich_mean": 0.0,
        "prior_beta_enrich_sd": 1.0,
        "prior_sev_on_intercept_sd": 10.0,
        "prior_sev_off_intercept_sd": 10.0,
        "prior_sev_on_loading_sd": 7.0,
        "prior_sev_off_loading_sd": 7.0,
        "prior_sev_softmax_temp_sd": 5.0,
        "prior_any_on_intercept_sd": 10.0,
        "prior_any_off_intercept_sd": 10.0,
        "prior_any_on_max_loading_sd": 7.0,
        "prior_any_off_max_loading_sd": 7.0,
    }

    @classmethod
    def posterior_stan_file(cls) -> Path:
        return cls.stan_path("timeseries_glm.stan")

    @classmethod
    def prior_stan_file(cls) -> Path:
        return cls.stan_path("timeseries_glm_prior.stan")

    @staticmethod
    def _artifact_path_for_manifest(path: Path | None, *, outputs_dir: Path) -> str | None:
        if path is None:
            return None
        return str(path.relative_to(outputs_dir))

    @staticmethod
    def _set_gq_mode(
        data: dict[str, Any],
        *,
        compute_log_lik: bool,
        compute_posterior_predictive: bool,
        compute_prior_predictive: bool,
        compute_expected_values: bool,
        compute_gcomp: bool,
        gcomp_reps: int,
    ) -> None:
        data["compute_log_lik"] = int(compute_log_lik)
        data["compute_posterior_predictive"] = int(compute_posterior_predictive)
        data["compute_prior_predictive"] = int(compute_prior_predictive)
        data["compute_expected_values"] = int(compute_expected_values)
        data["compute_gcomp"] = int(compute_gcomp)
        data["gcomp_reps"] = (
            int(max(gcomp_reps, 1)) if compute_gcomp else int(max(gcomp_reps, 0))
        )
        data["compute_gq"] = int(
            compute_log_lik
            or compute_posterior_predictive
            or compute_prior_predictive
            or compute_expected_values
            or compute_gcomp
        )

    @staticmethod
    def _sum_of_squares_upto(maximum_integer: int) -> float:
        if maximum_integer <= 0:
            return 0.0
        return float(maximum_integer * (maximum_integer + 1) * (2 * maximum_integer + 1) / 6)

    @classmethod
    def _chunk_coefficients(cls, hour_start: int, hour_end: int) -> tuple[float, float, float]:
        number_of_hours = float(hour_end - hour_start + 1)
        hour_sum = float((hour_start + hour_end) * (hour_end - hour_start + 1) / 2)
        hour_sum_of_squares = cls._sum_of_squares_upto(hour_end) - cls._sum_of_squares_upto(hour_start - 1)
        coefficient_day_minus_2 = number_of_hours / 2.0 - hour_sum / 24.0 + hour_sum_of_squares / 1152.0
        coefficient_day_minus_1 = number_of_hours / 2.0 + hour_sum / 24.0 - hour_sum_of_squares / 576.0
        coefficient_day_current = hour_sum_of_squares / 1152.0
        return (
            coefficient_day_minus_2 / 24,
            coefficient_day_minus_1 / 24,
            coefficient_day_current / 24,
        )

    @staticmethod
    def _logit(probability: float) -> float:
        clipped_probability = min(max(float(probability), 1e-8), 1.0 - 1e-8)
        return float(np.log(clipped_probability / (1.0 - clipped_probability)))

    @staticmethod
    def _linear_interpolation_support(
        *,
        participant_id: int,
        day_position: float,
        n_days: int,
        severity_index_function,
    ) -> tuple[int, int, float]:
        if day_position <= 2.0:
            return 1, 1, 0.0

        clipped_day_position = min(max(float(day_position), 2.0), float(n_days))
        left_day = int(np.floor(clipped_day_position))
        right_day = min(left_day + 1, n_days)
        right_weight = 0.0 if right_day == left_day else float(clipped_day_position - left_day)
        left_index = severity_index_function(participant_id, left_day)
        right_index = severity_index_function(participant_id, right_day)
        return left_index, right_index, right_weight

    @dataclass
    class _EndpointSpellData:
        prior_endpoint_on_intercept_mean: float
        prior_endpoint_off_intercept_mean: float
        endpoint_chunk_severity_idx_dm2: list[int]
        endpoint_chunk_severity_idx_dm1: list[int]
        endpoint_chunk_severity_idx_d: list[int]
        endpoint_chunk_w_dm2: list[float]
        endpoint_chunk_w_dm1: list[float]
        endpoint_chunk_w_d: list[float]
        endpoint_chunk_width_hours: list[float]
        endpoint_center_left_severity_index: list[int]
        endpoint_center_right_severity_index: list[int]
        endpoint_center_weight: list[float]
        endpoint_chunk_state: list[int]
        endpoint_chunk_prev_state: list[int]
        endpoint_chunk_pid: list[int]
        endpoint_no_on_idx: list[int]
        endpoint_on_event_idx: list[int]
        endpoint_no_off_idx: list[int]
        endpoint_off_event_idx: list[int]
        endpoint_max_cand1_left_severity_index: list[int]
        endpoint_max_cand1_right_severity_index: list[int]
        endpoint_max_cand1_weight: list[float]
        endpoint_max_cand2_left_severity_index: list[int]
        endpoint_max_cand2_right_severity_index: list[int]
        endpoint_max_cand2_weight: list[float]
        endpoint_max_cand3_left_severity_index: list[int]
        endpoint_max_cand3_right_severity_index: list[int]
        endpoint_max_cand3_weight: list[float]
        endpoint_max_cand4_left_severity_index: list[int]
        endpoint_max_cand4_right_severity_index: list[int]
        endpoint_max_cand4_weight: list[float]

    def _build_endpoint_spell_data(
        self,
        *,
        endpoint_dataframe: pd.DataFrame,
        endpoint_definition: str,
        n_participants: int,
        n_days: int,
        day_raw_values: list[int],
        day_map: dict[int, int],
        severity_index_function,
        endpoint_bin_width_hours: float,
        max_window_days: float = 1.0,
    ) -> _EndpointSpellData:
        endpoint_chunk_severity_idx_dm2: list[int] = []
        endpoint_chunk_severity_idx_dm1: list[int] = []
        endpoint_chunk_severity_idx_d: list[int] = []
        endpoint_chunk_w_dm2: list[float] = []
        endpoint_chunk_w_dm1: list[float] = []
        endpoint_chunk_w_d: list[float] = []
        endpoint_chunk_width_hours: list[float] = []
        endpoint_center_left_severity_index: list[int] = []
        endpoint_center_right_severity_index: list[int] = []
        endpoint_center_weight: list[float] = []
        endpoint_chunk_state: list[int] = []
        endpoint_chunk_prev_state: list[int] = []
        endpoint_chunk_pid: list[int] = []
        endpoint_no_on_idx: list[int] = []
        endpoint_on_event_idx: list[int] = []
        endpoint_no_off_idx: list[int] = []
        endpoint_off_event_idx: list[int] = []
        endpoint_max_cand1_left_severity_index: list[int] = []
        endpoint_max_cand1_right_severity_index: list[int] = []
        endpoint_max_cand1_weight: list[float] = []
        endpoint_max_cand2_left_severity_index: list[int] = []
        endpoint_max_cand2_right_severity_index: list[int] = []
        endpoint_max_cand2_weight: list[float] = []
        endpoint_max_cand3_left_severity_index: list[int] = []
        endpoint_max_cand3_right_severity_index: list[int] = []
        endpoint_max_cand3_weight: list[float] = []
        endpoint_max_cand4_left_severity_index: list[int] = []
        endpoint_max_cand4_right_severity_index: list[int] = []
        endpoint_max_cand4_weight: list[float] = []
        prior_endpoint_on_intercept_mean = 0.0
        prior_endpoint_off_intercept_mean = 0.0

        if endpoint_bin_width_hours <= 0:
            raise ValueError(f"endpoint_bin_width_hours must be > 0, got {endpoint_bin_width_hours}")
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

        endpoint_bins_per_day = 24 // endpoint_bin_width_rounded
        endpoint_bin_specs: list[tuple[int, int, float]] = []
        for bin_idx in range(endpoint_bins_per_day):
            hour_start = bin_idx * endpoint_bin_width_rounded + 1
            hour_end = (bin_idx + 1) * endpoint_bin_width_rounded
            endpoint_bin_specs.append((hour_start, hour_end, float(endpoint_bin_width_rounded)))

        if endpoint_dataframe.empty:
            for participant_id in range(1, n_participants + 1):
                previous_state = 0
                for day_index in range(1, n_days + 1):
                    for hour_start, hour_end, chunk_width_hours in endpoint_bin_specs:
                        coefficient_day_minus_2, coefficient_day_minus_1, coefficient_day_current = self._chunk_coefficients(hour_start, hour_end)
                        current_severity_index = severity_index_function(participant_id, day_index)
                        if day_index >= 3:
                            day_minus_2_severity_index = severity_index_function(participant_id, day_index - 2)
                            day_minus_2_weight = coefficient_day_minus_2
                        else:
                            day_minus_2_severity_index = 1
                            day_minus_2_weight = 0.0
                        if day_index >= 2:
                            day_minus_1_severity_index = severity_index_function(participant_id, day_index - 1)
                            day_minus_1_weight = coefficient_day_minus_1
                        else:
                            day_minus_1_severity_index = 1
                            day_minus_1_weight = 0.0
                        endpoint_chunk_severity_idx_dm2.append(day_minus_2_severity_index)
                        endpoint_chunk_severity_idx_dm1.append(day_minus_1_severity_index)
                        endpoint_chunk_severity_idx_d.append(current_severity_index)
                        endpoint_chunk_pid.append(participant_id)
                        endpoint_chunk_state.append(0)
                        endpoint_chunk_prev_state.append(previous_state)
                        endpoint_chunk_w_dm2.append(day_minus_2_weight)
                        endpoint_chunk_w_dm1.append(day_minus_1_weight)
                        endpoint_chunk_w_d.append(coefficient_day_current)
                        endpoint_chunk_width_hours.append(chunk_width_hours)
                        bin_center_hour = 0.5 * (hour_start + hour_end)
                        t_center = float(day_index) + (bin_center_hour - 12.0) / 24.0
                        center_left_idx, center_right_idx, center_weight = self._linear_interpolation_support(
                            participant_id=participant_id,
                            day_position=t_center,
                            n_days=n_days,
                            severity_index_function=severity_index_function,
                        )
                        endpoint_center_left_severity_index.append(center_left_idx)
                        endpoint_center_right_severity_index.append(center_right_idx)
                        endpoint_center_weight.append(center_weight)
                        t_right = float(day_index) + (bin_center_hour - 12.0) / 24.0
                        t_left = t_right - max_window_days
                        eval_points = [t_left]
                        for d in range(int(np.floor(t_left)) + 1, int(np.ceil(t_right))):
                            if t_left < float(d) < t_right:
                                eval_points.append(float(d))
                        eval_points.append(t_right)
                        while len(eval_points) < 4:
                            eval_points.append(t_right)
                        supports = [
                            self._linear_interpolation_support(
                                participant_id=participant_id,
                                day_position=p,
                                n_days=n_days,
                                severity_index_function=severity_index_function,
                            )
                            for p in eval_points
                        ]
                        endpoint_max_cand1_left_severity_index.append(supports[0][0])
                        endpoint_max_cand1_right_severity_index.append(supports[0][1])
                        endpoint_max_cand1_weight.append(supports[0][2])
                        endpoint_max_cand2_left_severity_index.append(supports[1][0])
                        endpoint_max_cand2_right_severity_index.append(supports[1][1])
                        endpoint_max_cand2_weight.append(supports[1][2])
                        endpoint_max_cand3_left_severity_index.append(supports[2][0])
                        endpoint_max_cand3_right_severity_index.append(supports[2][1])
                        endpoint_max_cand3_weight.append(supports[2][2])
                        endpoint_max_cand4_left_severity_index.append(supports[3][0])
                        endpoint_max_cand4_right_severity_index.append(supports[3][1])
                        endpoint_max_cand4_weight.append(supports[3][2])
            return self._EndpointSpellData(
                prior_endpoint_on_intercept_mean=prior_endpoint_on_intercept_mean,
                prior_endpoint_off_intercept_mean=prior_endpoint_off_intercept_mean,
                endpoint_chunk_severity_idx_dm2=endpoint_chunk_severity_idx_dm2,
                endpoint_chunk_severity_idx_dm1=endpoint_chunk_severity_idx_dm1,
                endpoint_chunk_severity_idx_d=endpoint_chunk_severity_idx_d,
                endpoint_chunk_w_dm2=endpoint_chunk_w_dm2,
                endpoint_chunk_w_dm1=endpoint_chunk_w_dm1,
                endpoint_chunk_w_d=endpoint_chunk_w_d,
                endpoint_chunk_width_hours=endpoint_chunk_width_hours,
                endpoint_center_left_severity_index=endpoint_center_left_severity_index,
                endpoint_center_right_severity_index=endpoint_center_right_severity_index,
                endpoint_center_weight=endpoint_center_weight,
                endpoint_chunk_state=endpoint_chunk_state,
                endpoint_chunk_prev_state=endpoint_chunk_prev_state,
                endpoint_chunk_pid=endpoint_chunk_pid,
                endpoint_no_on_idx=endpoint_no_on_idx,
                endpoint_on_event_idx=endpoint_on_event_idx,
                endpoint_no_off_idx=endpoint_no_off_idx,
                endpoint_off_event_idx=endpoint_off_event_idx,
                endpoint_max_cand1_left_severity_index=endpoint_max_cand1_left_severity_index,
                endpoint_max_cand1_right_severity_index=endpoint_max_cand1_right_severity_index,
                endpoint_max_cand1_weight=endpoint_max_cand1_weight,
                endpoint_max_cand2_left_severity_index=endpoint_max_cand2_left_severity_index,
                endpoint_max_cand2_right_severity_index=endpoint_max_cand2_right_severity_index,
                endpoint_max_cand2_weight=endpoint_max_cand2_weight,
                endpoint_max_cand3_left_severity_index=endpoint_max_cand3_left_severity_index,
                endpoint_max_cand3_right_severity_index=endpoint_max_cand3_right_severity_index,
                endpoint_max_cand3_weight=endpoint_max_cand3_weight,
                endpoint_max_cand4_left_severity_index=endpoint_max_cand4_left_severity_index,
                endpoint_max_cand4_right_severity_index=endpoint_max_cand4_right_severity_index,
                endpoint_max_cand4_weight=endpoint_max_cand4_weight,
            )

        endpoint_column = resolve_endpoint_column(endpoint_dataframe, endpoint_definition)
        if endpoint_column not in endpoint_dataframe.columns:
            available_definitions = sorted(
                column_name
                for column_name in endpoint_dataframe.columns
                if column_name.startswith("def")
                or column_name.startswith("any3")
                or column_name.startswith("appendix_e")
                or column_name.startswith("historical_cvd")
            )
            raise ValueError(
                "Requested endpoint definition is missing from endpoint indicator table: "
                f"{endpoint_definition}. Available definitions: {available_definitions}"
            )

        day_column = "study_day" if "study_day" in endpoint_dataframe.columns else "day"
        if day_column not in endpoint_dataframe.columns:
            raise ValueError("Endpoint indicator table must include either 'study_day' or 'day'")

        endpoint = endpoint_dataframe[["pid", day_column, "hour_in_day", endpoint_column]].copy()
        endpoint = endpoint.rename(columns={day_column: "day_raw", endpoint_column: "indicator"})
        endpoint["pid"] = pd.to_numeric(endpoint["pid"], errors="coerce").astype("Int64")
        endpoint["day_raw"] = pd.to_numeric(endpoint["day_raw"], errors="coerce").astype("Int64")
        endpoint["hour_in_day"] = pd.to_numeric(endpoint["hour_in_day"], errors="coerce").astype("Int64")
        endpoint["indicator"] = pd.to_numeric(endpoint["indicator"], errors="coerce").astype("Int64")
        endpoint = endpoint.dropna(subset=["pid", "day_raw", "hour_in_day", "indicator"]).copy()
        endpoint = endpoint[
            endpoint["pid"].between(1, n_participants)
            & endpoint["day_raw"].isin(day_raw_values)
            & endpoint["hour_in_day"].between(1, 24)
        ].copy()
        endpoint["indicator"] = endpoint["indicator"].astype(int)
        if not endpoint["indicator"].isin([0, 1]).all():
            raise ValueError("Endpoint indicator values must be binary (0/1)")
        endpoint["day_idx"] = endpoint["day_raw"].map(day_map).astype(int)
        endpoint["bin_idx_in_day"] = ((endpoint["hour_in_day"].astype(int) - 1) // endpoint_bin_width_rounded).astype(int) + 1
        endpoint = endpoint.sort_values(["pid", "day_idx", "hour_in_day"]).reset_index(drop=True)
        chunk_any_indicator = (
            endpoint.groupby(["pid", "day_idx", "bin_idx_in_day"], as_index=False)[["indicator"]]
            .max()
            .sort_values(["pid", "day_idx", "bin_idx_in_day"])
            .reset_index(drop=True)
        )
        onset_bin_by_pid = {participant_id: 0 for participant_id in range(1, n_participants + 1)}
        offset_bin_by_pid = {participant_id: 0 for participant_id in range(1, n_participants + 1)}
        global_chunk_index = 0
        for participant_id in range(1, n_participants + 1):
            participant_chunks = chunk_any_indicator[chunk_any_indicator["pid"] == participant_id].copy()
            full_chunk_index = pd.MultiIndex.from_product([range(1, n_days + 1), range(1, endpoint_bins_per_day + 1)], names=["day_idx", "bin_idx_in_day"])
            participant_chunks = participant_chunks.set_index(["day_idx", "bin_idx_in_day"]).reindex(full_chunk_index, fill_value=0)
            participant_chunks = participant_chunks.reset_index()
            participant_chunks["pid"] = participant_id
            participant_chunks["chunk_idx"] = np.arange(1, len(participant_chunks) + 1)
            positive_chunk_indices = participant_chunks.loc[participant_chunks["indicator"] == 1, "chunk_idx"].tolist()
            if positive_chunk_indices:
                onset_bin = int(positive_chunk_indices[0])
                onset_bin_by_pid[participant_id] = onset_bin
                post_onset_zero_bins = participant_chunks.loc[
                    (participant_chunks["chunk_idx"] > onset_bin) & (participant_chunks["indicator"] == 0),
                    "chunk_idx",
                ].tolist()
                if post_onset_zero_bins:
                    offset_bin = int(post_onset_zero_bins[0])
                    offset_bin_by_pid[participant_id] = offset_bin

            onset_bin = onset_bin_by_pid[participant_id]
            offset_bin = offset_bin_by_pid[participant_id]
            participant_chunk_index = 0
            previous_state = 0
            participant_state = participant_chunks["indicator"].astype(int).tolist()
            for day_index in range(1, n_days + 1):
                for hour_start, hour_end, chunk_width_hours in endpoint_bin_specs:
                    coefficient_day_minus_2, coefficient_day_minus_1, coefficient_day_current = self._chunk_coefficients(hour_start, hour_end)
                    global_chunk_index += 1
                    participant_chunk_index += 1
                    current_severity_index = severity_index_function(participant_id, day_index)
                    if day_index >= 3:
                        day_minus_2_severity_index = severity_index_function(participant_id, day_index - 2)
                        day_minus_2_weight = coefficient_day_minus_2
                    else:
                        day_minus_2_severity_index = 1
                        day_minus_2_weight = 0.0
                    if day_index >= 2:
                        day_minus_1_severity_index = severity_index_function(participant_id, day_index - 1)
                        day_minus_1_weight = coefficient_day_minus_1
                    else:
                        day_minus_1_severity_index = 1
                        day_minus_1_weight = 0.0
                    endpoint_chunk_severity_idx_dm2.append(day_minus_2_severity_index)
                    endpoint_chunk_severity_idx_dm1.append(day_minus_1_severity_index)
                    endpoint_chunk_severity_idx_d.append(current_severity_index)
                    endpoint_chunk_pid.append(participant_id)
                    state = int(participant_state[participant_chunk_index - 1])
                    endpoint_chunk_state.append(state)
                    endpoint_chunk_prev_state.append(previous_state)
                    previous_state = state
                    endpoint_chunk_w_dm2.append(day_minus_2_weight)
                    endpoint_chunk_w_dm1.append(day_minus_1_weight)
                    endpoint_chunk_w_d.append(coefficient_day_current)
                    endpoint_chunk_width_hours.append(chunk_width_hours)
                    bin_center_hour = 0.5 * (hour_start + hour_end)
                    t_center = float(day_index) + (bin_center_hour - 12.0) / 24.0
                    center_left_idx, center_right_idx, center_weight = self._linear_interpolation_support(
                        participant_id=participant_id,
                        day_position=t_center,
                        n_days=n_days,
                        severity_index_function=severity_index_function,
                    )
                    endpoint_center_left_severity_index.append(center_left_idx)
                    endpoint_center_right_severity_index.append(center_right_idx)
                    endpoint_center_weight.append(center_weight)
                    t_right = float(day_index) + (bin_center_hour - 12.0) / 24.0
                    t_left = t_right - max_window_days
                    eval_points = [t_left]
                    for d in range(int(np.floor(t_left)) + 1, int(np.ceil(t_right))):
                        if t_left < float(d) < t_right:
                            eval_points.append(float(d))
                    eval_points.append(t_right)
                    while len(eval_points) < 4:
                        eval_points.append(t_right)
                    supports = [
                        self._linear_interpolation_support(
                            participant_id=participant_id,
                            day_position=p,
                            n_days=n_days,
                            severity_index_function=severity_index_function,
                        )
                        for p in eval_points
                    ]
                    endpoint_max_cand1_left_severity_index.append(supports[0][0])
                    endpoint_max_cand1_right_severity_index.append(supports[0][1])
                    endpoint_max_cand1_weight.append(supports[0][2])
                    endpoint_max_cand2_left_severity_index.append(supports[1][0])
                    endpoint_max_cand2_right_severity_index.append(supports[1][1])
                    endpoint_max_cand2_weight.append(supports[1][2])
                    endpoint_max_cand3_left_severity_index.append(supports[2][0])
                    endpoint_max_cand3_right_severity_index.append(supports[2][1])
                    endpoint_max_cand3_weight.append(supports[2][2])
                    endpoint_max_cand4_left_severity_index.append(supports[3][0])
                    endpoint_max_cand4_right_severity_index.append(supports[3][1])
                    endpoint_max_cand4_weight.append(supports[3][2])
                    if onset_bin == 0:
                        endpoint_no_on_idx.append(global_chunk_index)
                    else:
                        if participant_chunk_index < onset_bin:
                            endpoint_no_on_idx.append(global_chunk_index)
                        elif participant_chunk_index == onset_bin:
                            endpoint_on_event_idx.append(global_chunk_index)
                        elif offset_bin == 0:
                            if participant_chunk_index > onset_bin:
                                endpoint_no_off_idx.append(global_chunk_index)
                        else:
                            if onset_bin < participant_chunk_index < offset_bin:
                                endpoint_no_off_idx.append(global_chunk_index)
                            elif participant_chunk_index == offset_bin:
                                endpoint_off_event_idx.append(global_chunk_index)
        return self._EndpointSpellData(
            prior_endpoint_on_intercept_mean=prior_endpoint_on_intercept_mean,
            prior_endpoint_off_intercept_mean=prior_endpoint_off_intercept_mean,
            endpoint_chunk_severity_idx_dm2=endpoint_chunk_severity_idx_dm2,
            endpoint_chunk_severity_idx_dm1=endpoint_chunk_severity_idx_dm1,
            endpoint_chunk_severity_idx_d=endpoint_chunk_severity_idx_d,
            endpoint_chunk_pid=endpoint_chunk_pid,
            endpoint_chunk_w_dm2=endpoint_chunk_w_dm2,
            endpoint_chunk_w_dm1=endpoint_chunk_w_dm1,
            endpoint_chunk_w_d=endpoint_chunk_w_d,
            endpoint_chunk_width_hours=endpoint_chunk_width_hours,
            endpoint_center_left_severity_index=endpoint_center_left_severity_index,
            endpoint_center_right_severity_index=endpoint_center_right_severity_index,
            endpoint_center_weight=endpoint_center_weight,
            endpoint_chunk_state=endpoint_chunk_state,
            endpoint_chunk_prev_state=endpoint_chunk_prev_state,
            endpoint_no_on_idx=endpoint_no_on_idx,
            endpoint_on_event_idx=endpoint_on_event_idx,
            endpoint_no_off_idx=endpoint_no_off_idx,
            endpoint_off_event_idx=endpoint_off_event_idx,
            endpoint_max_cand1_left_severity_index=endpoint_max_cand1_left_severity_index,
            endpoint_max_cand1_right_severity_index=endpoint_max_cand1_right_severity_index,
            endpoint_max_cand1_weight=endpoint_max_cand1_weight,
            endpoint_max_cand2_left_severity_index=endpoint_max_cand2_left_severity_index,
            endpoint_max_cand2_right_severity_index=endpoint_max_cand2_right_severity_index,
            endpoint_max_cand2_weight=endpoint_max_cand2_weight,
            endpoint_max_cand3_left_severity_index=endpoint_max_cand3_left_severity_index,
            endpoint_max_cand3_right_severity_index=endpoint_max_cand3_right_severity_index,
            endpoint_max_cand3_weight=endpoint_max_cand3_weight,
            endpoint_max_cand4_left_severity_index=endpoint_max_cand4_left_severity_index,
            endpoint_max_cand4_right_severity_index=endpoint_max_cand4_right_severity_index,
            endpoint_max_cand4_weight=endpoint_max_cand4_weight,
        )

    def build_data(
        self,
        *,
        outputs_dir: Path,
        variant: str,
        model_settings: TimeseriesGlmSettings,
        study_slice: Any | None = None,
        prior_overrides: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        outputs_dir = outputs_dir or DEFAULT_OUTPUTS_DIR
        max_study_day = model_settings.max_study_day
        if max_study_day < -1:
            raise ValueError(f"max_study_day must be >= {-1}, got {max_study_day}")

        full_dataset = load_shigactive_study_dataset(outputs_dir=outputs_dir, variant=variant)
        applied_slice = study_slice or IdentityStudySlice[ShigActiveStudyDataset]()
        dataset = applied_slice.apply(full_dataset)

        participants = dataset.participants.copy()
        participants = participants.sort_values(["treatment", "pid"], kind="stable").copy()
        participant_pid_values = participants["pid"].astype(int).tolist()
        if len(set(participant_pid_values)) != len(participant_pid_values):
            raise ValueError("participants contains duplicate pid values")
        pid_to_stan = {int(p): i + 1 for i, p in enumerate(participant_pid_values)}

        treatment = participants["treatment"].astype(int).tolist()
        if any(arm not in (0, 1) for arm in treatment):
            raise ValueError("participants.treatment must be binary (0/1)")
        n_participants = len(treatment)
        n_control = sum(1 for arm in treatment if arm == 0)
        n_treatment = n_participants - n_control
        control_pid_index = list(range(1, n_control + 1))
        treatment_pid_index = list(range(n_control + 1, n_participants + 1))
        if not control_pid_index or not treatment_pid_index:
            raise ValueError("timeseries_glm requires at least one participant in each arm")
        if treatment[:n_control] != [0] * n_control:
            raise ValueError("participants must be blocked with controls first")
        if treatment[n_control:] != [1] * n_treatment:
            raise ValueError("participants must be blocked with treatment second")

        stool_daily = dataset.stool_daily.copy()
        raise_if_day_zero(stool_daily["day_raw"], "stool_daily.day_raw")
        stool_daily = stool_daily[stool_daily["day_raw"].between(-1, max_study_day)].copy()

        stool_events = dataset.stool_events.copy()
        raise_if_day_zero(stool_events["day_raw"], "stool_events.day_raw")
        stool_events = stool_events[
            stool_events["day_raw"].between(-1, max_study_day) & stool_events["grade"].isin([3, 4, 5])
        ].copy()

        samples, counts, dilution_factor = prepare_cfu_measurement_tables_from_dataframes(
            cfu_samples=dataset.cfu_samples.copy(),
            cfu_colony_counts=dataset.cfu_colony_counts.copy(),
        )
        sample_day = pd.to_numeric(samples["day"], errors="raise").astype(int)
        keep_sample_mask = sample_day.between(-1, max_study_day)
        samples = samples.loc[keep_sample_mask].copy().reset_index(drop=True)
        kept_sample_ids = set(samples["sample_index"].astype(int).tolist())
        counts = counts[counts["sample_index"].isin(kept_sample_ids)].copy()
        dilution_factor_array = counts["dilution"].astype(float).to_numpy()
        dilution_factor_array = np.where(dilution_factor_array <= 0.0, 1e-12, dilution_factor_array)
        sample_id_to_local = {
            int(sample_id): local_index + 1
            for local_index, sample_id in enumerate(samples["sample_index"].astype(int).tolist())
        }
        counts["plate_sample_local"] = counts["sample_index"].map(sample_id_to_local)
        if counts["plate_sample_local"].isna().any():
            raise ValueError(
                "Found plate counts referencing sample_index outside filtered CFU sample set"
            )
        counts["plate_sample_local"] = counts["plate_sample_local"].astype(int)

        cfu_day_values = sorted(sample_day.loc[keep_sample_mask].unique().tolist())
        day_raw_values = sorted(set(stool_daily["day_raw"].tolist()) | set(cfu_day_values))
        n_days = len(day_raw_values)
        day_map = {day_raw: index + 1 for index, day_raw in enumerate(day_raw_values)}

        def severity_index(participant_id: int, day_index: int) -> int:
            participant_stan_id = pid_to_stan[participant_id]
            if day_index <= 2:
                return 1
            return 1 + (day_index - 3) * n_participants + participant_stan_id

        def severity_index_stan(participant_stan_id: int, day_index: int) -> int:
            if day_index <= 2:
                return 1
            return 1 + (day_index - 3) * n_participants + participant_stan_id

        cell_records = [
            {"pid": participant_id, "day_raw": day_raw}
            for participant_id in participant_pid_values
            for day_raw in day_raw_values
        ]
        cell_dataframe = pd.DataFrame(cell_records)
        cell_dataframe["cell_day"] = cell_dataframe["day_raw"].map(day_map).astype(int)
        cell_dataframe["cell_index"] = np.arange(1, len(cell_dataframe) + 1)
        cell_dataframe["severity_index"] = [
            severity_index(int(participant_id), int(day_index))
            for participant_id, day_index in zip(cell_dataframe["pid"], cell_dataframe["cell_day"], strict=False)
        ]

        daily_counts = stool_daily[["pid", "day_raw", "loose_count", "total_weight_ml"]].copy()
        daily_counts = daily_counts.rename(columns={"total_weight_ml": "total_weight"})
        daily_counts["pid"] = daily_counts["pid"].astype(int)
        daily_counts["day_raw"] = daily_counts["day_raw"].astype(int)
        daily_counts["loose_count"] = daily_counts["loose_count"].astype(int)
        daily_counts["total_weight"] = pd.to_numeric(daily_counts["total_weight"], errors="coerce").fillna(0.0)
        cell_dataframe = cell_dataframe.merge(daily_counts, on=["pid", "day_raw"], how="left")
        cell_dataframe["loose_count"] = cell_dataframe["loose_count"].fillna(0).astype(int)
        cell_dataframe["total_weight"] = cell_dataframe["total_weight"].fillna(0.0).astype(float)
        positive_loose_count_mask = cell_dataframe["loose_count"] > 0
        if (cell_dataframe.loc[positive_loose_count_mask, "total_weight"] <= 0.0).any():
            bad_rows = cell_dataframe.loc[
                positive_loose_count_mask & (cell_dataframe["total_weight"] <= 0.0),
                ["pid", "day_raw"],
            ]
            raise ValueError(
                "Found participant-day with positive loose_count but nonpositive total_weight: "
                f"{bad_rows.head(5).to_dict(orient='records')}"
            )

        severity_lookup = {
            (int(getattr(row, "pid")), int(getattr(row, "day_raw"))): int(getattr(row, "severity_index"))
            for row in cell_dataframe.itertuples(index=False)
        }
        event_pid = stool_events["pid"].astype(int)
        event_day = stool_events["day_raw"].astype(int)
        event_keys = list(zip(event_pid.tolist(), event_day.tolist()))
        try:
            stool_severity_index = [severity_lookup[key] for key in event_keys]
        except KeyError as exc:
            raise ValueError(f"stool_events contains pid/day not in timeseries grid: {exc}") from exc

        sample_pid = samples["pid"].astype(int)
        sample_day_filtered = pd.to_numeric(samples["day"], errors="raise").astype(int)
        sample_keys = list(zip(sample_pid.tolist(), sample_day_filtered.tolist()))
        try:
            cfu_sample_severity_index = [severity_lookup[key] for key in sample_keys]
        except KeyError as exc:
            raise ValueError(f"cfu_samples contains pid/day not in timeseries grid: {exc}") from exc

        if not counts.empty:
            min_sample_index = int(counts["plate_sample_local"].min())
            max_sample_index = int(counts["plate_sample_local"].max())
            if min_sample_index < 1 or max_sample_index > len(samples):
                raise ValueError(
                    "Filtered cfu_colony_counts local sample index outside cfu_samples range: "
                    f"min={min_sample_index} max={max_sample_index} S={len(samples)}"
                )

        stool_events["severity_index"] = stool_severity_index
        stool_events["weight"] = pd.to_numeric(
            stool_events.get("weight", pd.Series(0.0, index=stool_events.index)),
            errors="coerce",
        ).fillna(0.0)
        weight_obs_dataframe = stool_events.loc[stool_events["weight"] > 0.0, ["pid", "severity_index", "weight"]].copy()

        endpoint_dataframe = dataset.endpoint_dataframe.copy()
        if not endpoint_dataframe.empty and "pid" in endpoint_dataframe.columns:
            endpoint_dataframe["pid"] = pd.to_numeric(endpoint_dataframe["pid"], errors="coerce").astype("Int64")
            endpoint_dataframe = endpoint_dataframe.dropna(subset=["pid"]).copy()
            endpoint_dataframe = endpoint_dataframe[endpoint_dataframe["pid"].isin(set(pid_to_stan.keys()))].copy()
            endpoint_dataframe["pid"] = endpoint_dataframe["pid"].astype(int).map(pid_to_stan)
            endpoint_dataframe["pid"] = endpoint_dataframe["pid"].astype(int)

        endpoint_spell_data = self._build_endpoint_spell_data(
            endpoint_dataframe=endpoint_dataframe,
            endpoint_definition=model_settings.moderate_to_severe_definition,
            n_participants=n_participants,
            n_days=n_days,
            day_raw_values=day_raw_values,
            day_map=day_map,
            severity_index_function=severity_index_stan,
            endpoint_bin_width_hours=model_settings.endpoint_bin_width_hours,
            max_window_days=1.0,
        )
        any_endpoint_spell_data = self._build_endpoint_spell_data(
            endpoint_dataframe=endpoint_dataframe,
            endpoint_definition=model_settings.any_shigellosis_definition,
            n_participants=n_participants,
            n_days=n_days,
            day_raw_values=day_raw_values,
            day_map=day_map,
            severity_index_function=severity_index_stan,
            endpoint_bin_width_hours=model_settings.endpoint_bin_width_hours,
            max_window_days=2.0,
        )

        cfu_lod_cfu = 99.0
        healthy_cfu_no_detection_prob = 0.995
        healthy_log_cfu_sd_for_prior_mean = 1.25
        healthy_detect_prob = 1.0 - healthy_cfu_no_detection_prob
        z_no_detection = NormalDist().inv_cdf(healthy_cfu_no_detection_prob)
        prior_cfu_int_mean = float(np.log(cfu_lod_cfu) - z_no_detection * healthy_log_cfu_sd_for_prior_mean)
        prior_alpha_direct_mean = self._logit(healthy_detect_prob)
        prior_alpha_enrich_mean = self._logit(healthy_detect_prob)
        endpoint_on_event_prob_24h = 0.005
        prior_sev_on_intercept_mean = float(np.log(-np.log(1.0 - endpoint_on_event_prob_24h)))
        prior_sev_off_intercept_mean = 0

        data = {
            "N": n_participants,
            "D": n_days,
            "ND": int(cell_dataframe.shape[0]),
            "T": max(n_days - 2, 0),
            "severity_size": 1 + n_participants * max(n_days - 2, 0),
            "treatment": treatment,
            "N_control": n_control,
            "N_treatment": n_treatment,
            "control_pid_index": control_pid_index,
            "treatment_pid_index": treatment_pid_index,
            "day_raw_values": day_raw_values,
            "stool_day_pid": cell_dataframe["pid"].astype(int).map(pid_to_stan).tolist(),
            "stool_loose_count_day_flat": cell_dataframe["loose_count"].astype(int).tolist(),
            "stool_day_severity_index": cell_dataframe["severity_index"].astype(int).tolist(),
            "M": int(stool_events.shape[0]),
            "stool_event_pid": stool_events["pid"].astype(int).map(pid_to_stan).tolist(),
            "stool_severity_index": stool_severity_index,
            "grade": (stool_events["grade"].astype(int) - 2).tolist(),
            "dysentery": stool_events["dysentery"].astype(int).tolist(),
            "N_weight_obs": int(weight_obs_dataframe.shape[0]),
            "weight_obs_pid": weight_obs_dataframe["pid"].astype(int).map(pid_to_stan).tolist(),
            "weight_obs_severity_index": weight_obs_dataframe["severity_index"].astype(int).tolist(),
            "stool_weight_obs": weight_obs_dataframe["weight"].astype(float).tolist(),
            "S": int(samples.shape[0]),
            "cfu_sample_pid": samples["pid"].astype(int).map(pid_to_stan).tolist(),
            "cfu_sample_severity_index": cfu_sample_severity_index,
            "direct_growth": samples["direct"].astype(int).tolist(),
            "enrichment_growth": samples["enrichment"].astype(int).tolist(),
            "P": int(counts.shape[0]),
            "plate_sample": counts["plate_sample_local"].astype(int).tolist(),
            "counts": counts["count"].astype(int).tolist(),
            "dilution_factor": dilution_factor_array.astype(float).tolist(),
            "agar_is_ss": (counts["agar_type"] == "SS").astype(int).tolist(),
            "compute_gq": 1,
            "compute_log_lik": 1,
            "compute_posterior_predictive": 1,
            "compute_prior_predictive": 1,
            "compute_expected_values": 1,
            "compute_gcomp": 1,
            "gcomp_reps": 20,
            **self.DEFAULT_PRIORS,
            "prior_cfu_int_mean": prior_cfu_int_mean,
            "prior_alpha_direct_mean": prior_alpha_direct_mean,
            "prior_alpha_enrich_mean": prior_alpha_enrich_mean,
            "C_sev": len(endpoint_spell_data.endpoint_chunk_severity_idx_d),
            "sev_chunk_pid": endpoint_spell_data.endpoint_chunk_pid,
            "sev_chunk_arm": [treatment[p - 1] + 1 for p in endpoint_spell_data.endpoint_chunk_pid],
            "sev_chunk_state": endpoint_spell_data.endpoint_chunk_state,
            "sev_chunk_prev_state": endpoint_spell_data.endpoint_chunk_prev_state,
            "sev_chunk_severity_idx_dm2": endpoint_spell_data.endpoint_chunk_severity_idx_dm2,
            "sev_chunk_severity_idx_dm1": endpoint_spell_data.endpoint_chunk_severity_idx_dm1,
            "sev_chunk_severity_idx_d": endpoint_spell_data.endpoint_chunk_severity_idx_d,
            "sev_chunk_center_left_severity_index": endpoint_spell_data.endpoint_center_left_severity_index,
            "sev_chunk_center_right_severity_index": endpoint_spell_data.endpoint_center_right_severity_index,
            "sev_chunk_center_weight": endpoint_spell_data.endpoint_center_weight,
            "sev_chunk_w_dm2": endpoint_spell_data.endpoint_chunk_w_dm2,
            "sev_chunk_w_dm1": endpoint_spell_data.endpoint_chunk_w_dm1,
            "sev_chunk_w_d": endpoint_spell_data.endpoint_chunk_w_d,
            "sev_chunk_width_hours": endpoint_spell_data.endpoint_chunk_width_hours,
            "sev_max_cand1_left_severity_index": endpoint_spell_data.endpoint_max_cand1_left_severity_index,
            "sev_max_cand1_right_severity_index": endpoint_spell_data.endpoint_max_cand1_right_severity_index,
            "sev_max_cand1_weight": endpoint_spell_data.endpoint_max_cand1_weight,
            "sev_max_cand2_left_severity_index": endpoint_spell_data.endpoint_max_cand2_left_severity_index,
            "sev_max_cand2_right_severity_index": endpoint_spell_data.endpoint_max_cand2_right_severity_index,
            "sev_max_cand2_weight": endpoint_spell_data.endpoint_max_cand2_weight,
            "sev_max_cand3_left_severity_index": endpoint_spell_data.endpoint_max_cand3_left_severity_index,
            "sev_max_cand3_right_severity_index": endpoint_spell_data.endpoint_max_cand3_right_severity_index,
            "sev_max_cand3_weight": endpoint_spell_data.endpoint_max_cand3_weight,
            "sev_max_cand4_left_severity_index": endpoint_spell_data.endpoint_max_cand4_left_severity_index,
            "sev_max_cand4_right_severity_index": endpoint_spell_data.endpoint_max_cand4_right_severity_index,
            "sev_max_cand4_weight": endpoint_spell_data.endpoint_max_cand4_weight,
            "C_any": len(any_endpoint_spell_data.endpoint_chunk_severity_idx_d),
            "any_chunk_pid": any_endpoint_spell_data.endpoint_chunk_pid,
            "any_chunk_width_hours": any_endpoint_spell_data.endpoint_chunk_width_hours,
            "N_any_no_on": len(any_endpoint_spell_data.endpoint_no_on_idx),
            "any_no_on_idx": any_endpoint_spell_data.endpoint_no_on_idx,
            "N_any_on_event": len(any_endpoint_spell_data.endpoint_on_event_idx),
            "any_on_event_idx": any_endpoint_spell_data.endpoint_on_event_idx,
            "N_any_no_off": len(any_endpoint_spell_data.endpoint_no_off_idx),
            "any_no_off_idx": any_endpoint_spell_data.endpoint_no_off_idx,
            "N_any_off_event": len(any_endpoint_spell_data.endpoint_off_event_idx),
            "any_off_event_idx": any_endpoint_spell_data.endpoint_off_event_idx,
            "any_max_cand1_left_severity_index": any_endpoint_spell_data.endpoint_max_cand1_left_severity_index,
            "any_max_cand1_right_severity_index": any_endpoint_spell_data.endpoint_max_cand1_right_severity_index,
            "any_max_cand1_weight": any_endpoint_spell_data.endpoint_max_cand1_weight,
            "any_max_cand2_left_severity_index": any_endpoint_spell_data.endpoint_max_cand2_left_severity_index,
            "any_max_cand2_right_severity_index": any_endpoint_spell_data.endpoint_max_cand2_right_severity_index,
            "any_max_cand2_weight": any_endpoint_spell_data.endpoint_max_cand2_weight,
            "any_max_cand3_left_severity_index": any_endpoint_spell_data.endpoint_max_cand3_left_severity_index,
            "any_max_cand3_right_severity_index": any_endpoint_spell_data.endpoint_max_cand3_right_severity_index,
            "any_max_cand3_weight": any_endpoint_spell_data.endpoint_max_cand3_weight,
            "any_max_cand4_left_severity_index": any_endpoint_spell_data.endpoint_max_cand4_left_severity_index,
            "any_max_cand4_right_severity_index": any_endpoint_spell_data.endpoint_max_cand4_right_severity_index,
            "any_max_cand4_weight": any_endpoint_spell_data.endpoint_max_cand4_weight,
            "endpoint_bin_width_hours": float(model_settings.endpoint_bin_width_hours),
            "N_sev_no_on": len(endpoint_spell_data.endpoint_no_on_idx),
            "sev_no_on_idx": endpoint_spell_data.endpoint_no_on_idx,
            "N_sev_on_event": len(endpoint_spell_data.endpoint_on_event_idx),
            "sev_on_event_idx": endpoint_spell_data.endpoint_on_event_idx,
            "N_sev_no_off": len(endpoint_spell_data.endpoint_no_off_idx),
            "sev_no_off_idx": endpoint_spell_data.endpoint_no_off_idx,
            "N_sev_off_event": len(endpoint_spell_data.endpoint_off_event_idx),
            "sev_off_event_idx": endpoint_spell_data.endpoint_off_event_idx,
            "prior_sev_on_intercept_mean": prior_sev_on_intercept_mean,
            "prior_sev_off_intercept_mean": prior_sev_off_intercept_mean,
            "prior_any_on_intercept_mean": any_endpoint_spell_data.prior_endpoint_on_intercept_mean,
            "prior_any_off_intercept_mean": any_endpoint_spell_data.prior_endpoint_off_intercept_mean,
        }

        def _assert_pid_bounds(field_name: str) -> None:
            pid_values = [int(v) for v in data[field_name]]
            if not all(1 <= pid <= n_participants for pid in pid_values):
                raise ValueError(f"{field_name} contains pid outside 1..N where N={n_participants}")

        for pid_field in (
            "stool_day_pid",
            "stool_event_pid",
            "weight_obs_pid",
            "cfu_sample_pid",
            "sev_chunk_pid",
            "any_chunk_pid",
        ):
            _assert_pid_bounds(pid_field)
        for severity_field in (
            "stool_day_severity_index",
            "stool_severity_index",
            "weight_obs_severity_index",
            "cfu_sample_severity_index",
        ):
            severity_values = [int(v) for v in data[severity_field]]
            if not all(1 <= severity_idx <= data["severity_size"] for severity_idx in severity_values):
                raise ValueError(f"{severity_field} contains index outside 1..severity_size")
        expected_control_index = list(range(1, n_control + 1))
        expected_treatment_index = list(range(n_control + 1, n_participants + 1))
        if data["control_pid_index"] != expected_control_index:
            raise ValueError("control_pid_index is not contiguous under blocked ordering")
        if data["treatment_pid_index"] != expected_treatment_index:
            raise ValueError("treatment_pid_index is not contiguous under blocked ordering")
        if data["treatment"][:n_control] != [0] * n_control:
            raise ValueError("treatment vector is not blocked as controls then treatment")
        if data["treatment"][n_control:] != [1] * n_treatment:
            raise ValueError("treatment vector is not blocked as controls then treatment")
        for chunk_pid, chunk_arm in zip(data["sev_chunk_pid"], data["sev_chunk_arm"], strict=False):
            expected_arm = data["treatment"][int(chunk_pid) - 1] + 1
            if int(chunk_arm) != expected_arm:
                raise ValueError("sev_chunk_arm does not match treatment assignment")
        data.update(
            {
                "C_endpoint": data["C_sev"],
                "endpoint_chunk_pid": data["sev_chunk_pid"],
                "endpoint_chunk_severity_idx_dm2": data["sev_chunk_severity_idx_dm2"],
                "endpoint_chunk_severity_idx_dm1": data["sev_chunk_severity_idx_dm1"],
                "endpoint_chunk_severity_idx_d": data["sev_chunk_severity_idx_d"],
                "endpoint_chunk_w_dm2": data["sev_chunk_w_dm2"],
                "endpoint_chunk_w_dm1": data["sev_chunk_w_dm1"],
                "endpoint_chunk_w_d": data["sev_chunk_w_d"],
                "endpoint_chunk_width_hours": data["sev_chunk_width_hours"],
                "N_endpoint_no_on": data["N_sev_no_on"],
                "endpoint_no_on_idx": data["sev_no_on_idx"],
                "N_endpoint_on_event": data["N_sev_on_event"],
                "endpoint_on_event_idx": data["sev_on_event_idx"],
                "N_endpoint_no_off": data["N_sev_no_off"],
                "endpoint_no_off_idx": data["sev_no_off_idx"],
                "N_endpoint_off_event": data["N_sev_off_event"],
                "endpoint_off_event_idx": data["sev_off_event_idx"],
                "prior_endpoint_on_intercept_sd": data["prior_sev_on_intercept_sd"],
                "prior_endpoint_off_intercept_sd": data["prior_sev_off_intercept_sd"],
                "prior_endpoint_on_loading_sd": data["prior_sev_on_loading_sd"],
                "prior_endpoint_off_loading_sd": data["prior_sev_off_loading_sd"],
                "prior_endpoint_on_intercept_mean": data["prior_sev_on_intercept_mean"],
                "prior_endpoint_off_intercept_mean": data["prior_sev_off_intercept_mean"],
            }
        )
        if prior_overrides:
            unknown_keys = sorted(k for k in prior_overrides.keys() if k not in data)
            if unknown_keys:
                raise KeyError("Unknown timeseries_glm prior override keys: " + ", ".join(unknown_keys))
            data.update(prior_overrides)

        data["participant_pid_values"] = participant_pid_values
        data["study_slice_name"] = str(getattr(applied_slice, "slice_name", "full_dataset"))
        data["study_slice_type"] = str(getattr(applied_slice, "slice_type", "identity"))
        data["study_slice_metadata_json"] = json.dumps(applied_slice.metadata(), sort_keys=True)
        return data

    def _run_fit(
        self,
        *,
        context: ModelExecutionContext,
        settings: ShigActiveSettings,
        output_dir: Path | None,
        study_slice: Any | None = None,
        prior_overrides: dict[str, Any] | None = None,
        action: str = "fit",
        task_family: str = "model_fit",
        run_group_uuid: str | None = None,
        parent_fit_uuid: str | None = None,
        extra_metadata: dict[str, Any] | None = None,
        skip_gq: bool = False,
        compute_log_lik: bool | None = None,
        compute_posterior_predictive: bool | None = None,
        compute_prior_predictive: bool | None = None,
        compute_expected_values: bool | None = None,
        compute_gcomp: bool | None = None,
        gcomp_reps: int | None = None,
    ) -> RunArtifacts:
        model_settings = self.model_settings(settings)
        runner = model_settings.runner
        outputs_dir = Path(settings.study.outputs_dir)
        if output_dir is None:
            output_dir = outputs_dir / "stan_results" / self.name

        data = self.build_data(
            outputs_dir=outputs_dir,
            variant=settings.study.variant,
            model_settings=model_settings,
            study_slice=study_slice,
            prior_overrides=prior_overrides,
        )

        resolved_compute_log_lik = (not skip_gq) if compute_log_lik is None else bool(compute_log_lik)
        resolved_compute_posterior_predictive = (
            (not skip_gq) if compute_posterior_predictive is None else bool(compute_posterior_predictive)
        )
        resolved_compute_expected_values = (
            (not skip_gq) if compute_expected_values is None else bool(compute_expected_values)
        )
        resolved_compute_gcomp = (not skip_gq) if compute_gcomp is None else bool(compute_gcomp)
        resolved_gcomp_reps = model_settings.gcomp_reps if gcomp_reps is None else int(gcomp_reps)

        self._set_gq_mode(
            data,
            compute_log_lik=resolved_compute_log_lik,
            compute_posterior_predictive=resolved_compute_posterior_predictive,
            compute_prior_predictive=False,
            compute_expected_values=resolved_compute_expected_values,
            compute_gcomp=resolved_compute_gcomp,
            gcomp_reps=resolved_gcomp_reps,
        )

        prior_data = dict(data)
        resolved_prior_predictive = True if compute_prior_predictive is None else bool(compute_prior_predictive)
        self._set_gq_mode(
            prior_data,
            compute_log_lik=False,
            compute_posterior_predictive=False,
            compute_prior_predictive=resolved_prior_predictive,
            compute_expected_values=False,
            compute_gcomp=False,
            gcomp_reps=resolved_gcomp_reps,
        )

        metadata: dict[str, Any] = {
            "study": context.study_context.study_name,
            "config_path": str(context.study_context.config_path),
            "variant": settings.study.variant,
            "moderate_to_severe_definition": model_settings.moderate_to_severe_definition,
            "any_shigellosis_definition": model_settings.any_shigellosis_definition,
            "max_study_day": model_settings.max_study_day,
            "endpoint_bin_width_hours": model_settings.endpoint_bin_width_hours,
            "gcomp_reps": resolved_gcomp_reps,
        }
        if extra_metadata:
            metadata.update(extra_metadata)

        result = run_stan_sampling(
            model_name=self.name,
            stan_file=self.posterior_stan_file(),
            prior_stan_file=self.prior_stan_file(),
            data=data,
            prior_data=prior_data,
            data_path=outputs_dir,
            output_dir=output_dir,
            chains=runner.chains,
            iter_warmup=runner.warmup,
            iter_sampling=runner.sampling,
            parallel_chains=runner.parallel_chains,
            seed=runner.seed,
            sig_figs=runner.sig_figs,
            show_console=runner.show_console,
            action=action,
            task_family=task_family,
            run_group_uuid=run_group_uuid,
            parent_fit_uuid=parent_fit_uuid,
            extra_metadata=metadata,
        )
        if result.posterior_fit is None:
            return result.artifacts

        result.artifacts.netcdf_path = self._export_inference(
            posterior_fit=result.posterior_fit,
            prior_fit=result.prior_fit,
            data=result.data,
            output_dir=output_dir,
            run_metadata=result.artifacts.run_metadata,
        )
        return result.artifacts

    def fit(
        self, context: ModelExecutionContext, settings: ShigActiveSettings
    ) -> ActionResult:
        model_settings = self.model_settings(settings)
        prior_profiles = default_timeseries_glm_prior_profiles()
        profile = prior_profiles.get(model_settings.prior_profile)
        if profile is None:
            raise ValueError(
                f"Unknown timeseries_glm prior_profile '{model_settings.prior_profile}'. "
                f"Choices: {sorted(prior_profiles.keys())}"
            )

        fit_artifacts = self._run_fit(
            context=context,
            settings=settings,
            output_dir=None,
            prior_overrides=profile.overrides,
            action="fit",
            task_family="model_fit",
            extra_metadata={"prior_profile": profile.name},
        )
        return ActionResult(
            action="fit",
            study=context.study_context.study_name,
            model=self.name,
            message=f"fit completed with prior profile '{profile.name}'",
            artifacts=self.artifact_paths_from_run(fit_artifacts),
            metadata={
                "prior_profile": profile.name,
                "output_dir": str(fit_artifacts.output_dir),
                "fit_uuid": fit_artifacts.run_metadata.get("fit_uuid", ""),
            },
        )

    def validate(
        self, context: ModelExecutionContext, settings: ShigActiveSettings
    ) -> ActionResult:
        model_settings = self.model_settings(settings)
        outputs_dir = Path(settings.study.outputs_dir)
        validation_root = outputs_dir / "stan_results" / f"{self.name}_validation"
        validation_root.mkdir(parents=True, exist_ok=True)

        records: list[ValidationRunRecord] = []
        prior_profiles = default_timeseries_glm_prior_profiles()
        validation_group_uuid = str(uuid.uuid4())

        for profile_name in model_settings.validation.prior_profiles:
            profile = prior_profiles.get(profile_name)
            if profile is None:
                raise ValueError(
                    f"Unknown prior profile in validation: '{profile_name}'. "
                    f"Choices: {sorted(prior_profiles.keys())}"
                )
            run_name = f"prior_{profile.name}"
            output_dir = validation_root / run_name
            artifacts = self._run_fit(
                context=context,
                settings=settings,
                output_dir=output_dir,
                prior_overrides=profile.overrides,
                action="validate",
                task_family="model_validation",
                run_group_uuid=validation_group_uuid,
                compute_log_lik=model_settings.validation.compute_log_lik,
                compute_posterior_predictive=model_settings.validation.compute_posterior_predictive,
                compute_prior_predictive=model_settings.validation.compute_prior_predictive,
                compute_expected_values=model_settings.validation.compute_expected_values,
                compute_gcomp=model_settings.validation.compute_gcomp,
                gcomp_reps=model_settings.validation.gcomp_reps,
                extra_metadata={
                    "validation_plan": "default",
                    "validation_kind": "prior_sensitivity",
                    "prior_profile": profile.name,
                },
            )
            records.append(
                ValidationRunRecord(
                    run_kind="prior_sensitivity",
                    run_name=run_name,
                    output_dir=str(artifacts.output_dir.relative_to(outputs_dir)),
                    summary_path=self._artifact_path_for_manifest(artifacts.summary_path, outputs_dir=outputs_dir),
                    diagnose_path=self._artifact_path_for_manifest(artifacts.diagnose_path, outputs_dir=outputs_dir),
                    netcdf_path=self._artifact_path_for_manifest(artifacts.netcdf_path, outputs_dir=outputs_dir),
                    fit_uuid=str(artifacts.run_metadata.get("fit_uuid", "")),
                    run_group_uuid=str(artifacts.run_metadata.get("run_group_uuid", validation_group_uuid)),
                    metadata={"prior_profile": profile.name},
                )
            )

        if model_settings.validation.run_leave_one_participant_out:
            dataset = load_shigactive_study_dataset(
                outputs_dir=outputs_dir,
                variant=settings.study.variant,
            )
            participant_ids = sorted(dataset.participants["pid"].astype(int).tolist())
            start_lopo = getattr(model_settings.validation, "start_lopo_participant_id", None)
            end_lopo = getattr(model_settings.validation, "end_lopo_participant_id", None)

            if start_lopo is not None:
                participant_ids = [pid for pid in participant_ids if pid >= start_lopo]
            if end_lopo is not None:
                participant_ids = [pid for pid in participant_ids if pid <= end_lopo]

            max_lopo = model_settings.validation.max_lopo_participants
            if max_lopo is not None:
                participant_ids = participant_ids[: max(0, max_lopo)]

            baseline_profile = prior_profiles[model_settings.prior_profile]

            def _run_single_lopo(pid: int) -> ValidationRunRecord:
                run_name = f"lopo_pid_{pid}"
                output_dir = validation_root / run_name
                artifacts = self._run_fit(
                    context=context,
                    settings=settings,
                    output_dir=output_dir,
                    study_slice=LeaveClinicalParticipantOut(excluded_pids=(pid,)),
                    prior_overrides=baseline_profile.overrides,
                    action="validate",
                    task_family="model_validation",
                    run_group_uuid=validation_group_uuid,
                    skip_gq=True,
                    compute_log_lik=model_settings.validation.compute_log_lik,
                    compute_posterior_predictive=model_settings.validation.compute_posterior_predictive,
                    compute_prior_predictive=model_settings.validation.compute_prior_predictive,
                    compute_expected_values=model_settings.validation.compute_expected_values,
                    compute_gcomp=model_settings.validation.compute_gcomp,
                    gcomp_reps=model_settings.validation.gcomp_reps,
                    extra_metadata={
                        "validation_plan": "default",
                        "validation_kind": "leave_one_participant_out",
                        "prior_profile": baseline_profile.name,
                        "excluded_pid": pid,
                    },
                )
                return ValidationRunRecord(
                    run_kind="leave_one_participant_out",
                    run_name=run_name,
                    output_dir=str(artifacts.output_dir.relative_to(outputs_dir)),
                    summary_path=self._artifact_path_for_manifest(artifacts.summary_path, outputs_dir=outputs_dir),
                    diagnose_path=self._artifact_path_for_manifest(artifacts.diagnose_path, outputs_dir=outputs_dir),
                    netcdf_path=self._artifact_path_for_manifest(artifacts.netcdf_path, outputs_dir=outputs_dir),
                    fit_uuid=str(artifacts.run_metadata.get("fit_uuid", "")),
                    run_group_uuid=str(artifacts.run_metadata.get("run_group_uuid", validation_group_uuid)),
                    metadata={
                        "excluded_pid": pid,
                        "prior_profile": baseline_profile.name,
                    },
                )

            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
                records.extend(list(executor.map(_run_single_lopo, participant_ids)))

        manifest = {
            "study": context.study_context.study_name,
            "model": self.name,
            "action": "validate",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "config_path": str(context.study_context.config_path),
            "variant": settings.study.variant,
            "run_group_uuid": validation_group_uuid,
            "records": [asdict(record) for record in records],
        }
        manifest_path = validation_root / "validation_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        lopo_count = sum(1 for record in records if record.run_kind == "leave_one_participant_out")
        prior_count = sum(1 for record in records if record.run_kind == "prior_sensitivity")
        return ActionResult(
            action="validate",
            study=context.study_context.study_name,
            model=self.name,
            message=(
                "validation completed "
                f"({len(records)} runs: prior sensitivity + participant holdout)"
            ),
            artifacts=[manifest_path],
            metadata={
                "validation_root": str(validation_root),
                "validation_manifest_path": str(manifest_path),
                "run_group_uuid": validation_group_uuid,
                "run_count": len(records),
                "lopo_count": lopo_count,
                "prior_sensitivity_count": prior_count,
            },
        )

    def _export_inference(
        self,
        *,
        posterior_fit: Any,
        prior_fit: Any | None,
        data: dict[str, Any],
        output_dir: Path,
        run_metadata: dict[str, Any],
    ) -> Path:
        def _observed_endpoint_illness_duration_from_chunks(
            source_data: dict[str, Any],
            *,
            chunk_prefix: str,
        ) -> np.ndarray:
            participant_count = int(source_data.get("N", 0))
            durations = np.zeros(participant_count, dtype=float)

            transition_count = int(source_data.get(f"N_{chunk_prefix}_trans", 0))
            if participant_count > 0 and transition_count > 0:
                transition_pid = np.asarray(source_data.get(f"{chunk_prefix}_trans_pid", []), dtype=int)
                transition_state = np.asarray(source_data.get(f"{chunk_prefix}_curr_state", []), dtype=float)
                transition_width_hours = np.asarray(
                    source_data.get(f"{chunk_prefix}_trans_width_hours", []),
                    dtype=float,
                )
                if transition_pid.shape[0] == transition_count and transition_state.shape[0] == transition_count:
                    if transition_width_hours.shape[0] != transition_count:
                        transition_width_hours = np.ones(transition_count, dtype=float)
                    for i in range(transition_count):
                        pid = int(transition_pid[i])
                        if 1 <= pid <= participant_count:
                            durations[pid - 1] += float(transition_state[i]) * float(transition_width_hours[i])
                    return durations

            chunk_count = int(source_data.get(f"C_{chunk_prefix}", 0))
            if participant_count <= 0 or chunk_count <= 0:
                return durations

            chunk_pid = np.asarray(source_data.get(f"{chunk_prefix}_chunk_pid", []), dtype=int)
            chunk_width_hours = np.asarray(source_data.get(f"{chunk_prefix}_chunk_width_hours", []), dtype=float)
            if chunk_pid.shape[0] != chunk_count:
                return durations
            if chunk_width_hours.shape[0] != chunk_count:
                chunk_width_hours = np.ones(chunk_count, dtype=float)

            onset_idx = set(int(v) for v in np.asarray(source_data.get(f"{chunk_prefix}_on_event_idx", []), dtype=int))
            offset_idx = set(int(v) for v in np.asarray(source_data.get(f"{chunk_prefix}_off_event_idx", []), dtype=int))

            previous_pid = int(chunk_pid[0])
            state = 0
            for c in range(1, chunk_count + 1):
                pid = int(chunk_pid[c - 1])
                if c == 1 or pid != previous_pid:
                    state = 0
                    previous_pid = pid

                if c in onset_idx:
                    state = 1
                elif c in offset_idx:
                    state = 0

                if 1 <= pid <= participant_count:
                    durations[pid - 1] += float(state) * float(chunk_width_hours[c - 1])

            return durations

        def _observed_endpoint_illness_duration_hours(
            source_data: dict[str, Any],
            *,
            outputs_dir: Path,
            variant: str,
            definition_name: str,
            chunk_prefix: str,
        ) -> np.ndarray:
            participant_count = int(source_data.get("N", 0))
            durations_hours = np.zeros(participant_count, dtype=float)
            duration_column = f"{definition_name}_seconds"

            candidates = [outputs_dir / f"endpoint_time_fraction_participant_{variant}.csv"]
            if variant == "adjud":
                candidates.append(outputs_dir / "endpoint_time_fraction_participant.csv")

            duration_path = next((path for path in candidates if path.exists()), None)
            if duration_path is None:
                return _observed_endpoint_illness_duration_from_chunks(source_data, chunk_prefix=chunk_prefix)

            with duration_path.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                if reader.fieldnames is None or duration_column not in reader.fieldnames:
                    return _observed_endpoint_illness_duration_from_chunks(source_data, chunk_prefix=chunk_prefix)
                pid_column = (
                    "participant_id" if "participant_id" in reader.fieldnames else "pid" if "pid" in reader.fieldnames else None
                )
                if pid_column is None:
                    return _observed_endpoint_illness_duration_from_chunks(source_data, chunk_prefix=chunk_prefix)

                for row in reader:
                    pid_raw = row.get(pid_column)
                    duration_raw = row.get(duration_column)
                    if pid_raw is None or duration_raw is None:
                        continue
                    try:
                        pid = int(float(pid_raw))
                        duration_seconds = float(duration_raw)
                    except ValueError:
                        continue
                    if not np.isfinite(duration_seconds):
                        continue
                    if 1 <= pid <= participant_count:
                        durations_hours[pid - 1] = max(duration_seconds, 0.0) / 3600.0

            return durations_hours

        compute_log_lik = bool(data.get("compute_log_lik", data.get("compute_gq", 1)))
        compute_posterior_predictive = bool(
            data.get("compute_posterior_predictive", data.get("compute_gq", 1))
        )

        if not compute_posterior_predictive:
            posterior_rep = []
            prior_rep = []
        else:
            posterior_rep, prior_rep = posterior_predictive_vars(posterior_fit, prior_fit=prior_fit)

        if not compute_log_lik:
            log_likelihood_vars = []
        else:
            posterior_vars = set(posterior_fit.stan_variables().keys())
            log_likelihood_vars = [name for name in posterior_vars if name.startswith("log_lik")]

        constant_data, extra_attrs = split_constant_data_and_attrs(data)
        observed_data: dict[str, Any] = {}
        outputs_dir = Path(run_metadata.get("data_path", output_dir.parent.parent))
        variant = str(run_metadata.get("variant", "adjud"))
        moderate_to_severe_definition = str(
            run_metadata.get("moderate_to_severe_definition", "appendix_e_moderate_to_severe")
        )
        any_shigellosis_definition = str(run_metadata.get("any_shigellosis_definition", "appendix_e_any"))
        for rep_name in posterior_rep:
            base = rep_name.removesuffix("_rep")
            lookup_key = base
            if base == "stool_loose_count_day":
                lookup_key = "stool_loose_count_day_flat"
            elif base == "stool_weight":
                lookup_key = "stool_weight_obs"
            elif base == "sev_illness_duration":
                observed_data[base] = _observed_endpoint_illness_duration_hours(
                    data,
                    outputs_dir=outputs_dir,
                    variant=variant,
                    definition_name=moderate_to_severe_definition,
                    chunk_prefix="sev",
                )
                continue
            elif base == "any_illness_duration":
                observed_data[base] = _observed_endpoint_illness_duration_hours(
                    data,
                    outputs_dir=outputs_dir,
                    variant=variant,
                    definition_name=any_shigellosis_definition,
                    chunk_prefix="any",
                )
                continue

            if lookup_key in data:
                try:
                    observed_data[base] = np.asarray(data[lookup_key])
                except Exception:
                    continue

        if "ss_counts" not in observed_data and "counts" in data and "agar_is_ss" in data:
            counts = np.asarray(data.get("counts", []))
            agar_is_ss = np.asarray(data.get("agar_is_ss", []))
            observed_data["ss_counts"] = counts[agar_is_ss == 1]
        if "mac_counts" not in observed_data and "counts" in data and "agar_is_ss" in data:
            counts = np.asarray(data.get("counts", []))
            agar_is_ss = np.asarray(data.get("agar_is_ss", []))
            observed_data["mac_counts"] = counts[agar_is_ss == 0]

        n = int(data.get("N", 0))
        d = int(data.get("D", 0))
        nd = int(data.get("ND", 0))
        m = int(data.get("M", 0))
        n_weight_obs = int(data.get("N_weight_obs", data.get("N_weight_bin", 0)))
        s = int(data.get("S", 0))
        gcomp_reps = int(data.get("gcomp_reps", 0))

        coords = {
            "participant": list(range(1, n + 1)),
            "day": list(range(1, d + 1)),
            "observation_day": list(range(1, nd + 1)),
            "observation_event": list(range(1, m + 1)),
            "observation_weight": list(range(1, n_weight_obs + 1)),
            "observation_cfu": list(range(1, s + 1)),
            "cutpoint": [1, 2],
            "grade_category": [3, 4, 5],
        }
        if gcomp_reps > 0:
            coords["gcomp_rep"] = list(range(1, gcomp_reps + 1))

        if "ss_counts" in data:
            coords["ss_plate"] = list(range(1, len(data.get("ss_counts", [])) + 1))
        elif "counts" in data and "agar_is_ss" in data:
            agar_is_ss = np.asarray(data.get("agar_is_ss", []))
            coords["ss_plate"] = list(range(1, int(np.sum(agar_is_ss == 1)) + 1))
        if "mac_counts" in data:
            coords["mac_plate"] = list(range(1, len(data.get("mac_counts", [])) + 1))
        elif "counts" in data and "agar_is_ss" in data:
            agar_is_ss = np.asarray(data.get("agar_is_ss", []))
            coords["mac_plate"] = list(range(1, int(np.sum(agar_is_ss == 0)) + 1))

        dims = {
            "severity": ["day", "participant"],
            "severity_control_gcomp": ["day", "participant"],
            "severity_treatment_gcomp": ["day", "participant"],
            "stool_loose_count_day": ["observation_day"],
            "stool_loose_count_day_rep": ["observation_day"],
            "grade": ["observation_event"],
            "dysentery": ["observation_event"],
            "grade_rep": ["observation_event"],
            "dysentery_rep": ["observation_event"],
            "stool_weight": ["observation_weight"],
            "stool_weight_rep": ["observation_weight"],
            "direct_growth": ["observation_cfu"],
            "enrichment_growth": ["observation_cfu"],
            "direct_growth_rep": ["observation_cfu"],
            "enrichment_growth_rep": ["observation_cfu"],
            "sev_illness_duration": ["participant"],
            "sev_illness_duration_rep": ["participant"],
            "any_illness_duration": ["participant"],
            "any_illness_duration_rep": ["participant"],
            "expected_loose_count_pbo": ["day"],
            "expected_loose_count_tx": ["day"],
            "gcomp_loose_stools_control": [],
            "gcomp_loose_stools_treatment": [],
            "gcomp_loose_stools_contrast": [],
            "gcomp_peak_loose_stools_control": [],
            "gcomp_peak_loose_stools_treatment": [],
            "gcomp_peak_loose_stools_contrast": [],
            "gcomp_grade_probs_control": ["grade_category"],
            "gcomp_grade_probs_treatment": ["grade_category"],
            "gcomp_grade_probs_contrast": ["grade_category"],
            "gcomp_dysenteric_stools_control": [],
            "gcomp_dysenteric_stools_treatment": [],
            "gcomp_dysenteric_stools_contrast": [],
            "gcomp_total_stool_weight_control": [],
            "gcomp_total_stool_weight_treatment": [],
            "gcomp_total_stool_weight_contrast": [],
            "gcomp_peak_stool_weight_control": [],
            "gcomp_peak_stool_weight_treatment": [],
            "gcomp_peak_stool_weight_contrast": [],
            "gcomp_mean_log_cfu_control": [],
            "gcomp_mean_log_cfu_treatment": [],
            "gcomp_mean_log_cfu_contrast": [],
            "gcomp_peak_log_cfu_control": [],
            "gcomp_peak_log_cfu_treatment": [],
            "gcomp_peak_log_cfu_contrast": [],
            "marg_loose_stools_control": [],
            "marg_loose_stools_treatment": [],
            "marg_loose_stools_contrast": [],
            "marg_peak_loose_stools_control": [],
            "marg_peak_loose_stools_treatment": [],
            "marg_peak_loose_stools_contrast": [],
            "marg_grade_probs_control": ["grade_category"],
            "marg_grade_probs_treatment": ["grade_category"],
            "marg_grade_probs_contrast": ["grade_category"],
            "marg_dysenteric_stools_control": [],
            "marg_dysenteric_stools_treatment": [],
            "marg_dysenteric_stools_contrast": [],
            "marg_total_stool_weight_control": [],
            "marg_total_stool_weight_treatment": [],
            "marg_total_stool_weight_contrast": [],
            "marg_peak_stool_weight_control": [],
            "marg_peak_stool_weight_treatment": [],
            "marg_peak_stool_weight_contrast": [],
            "marg_mean_log_cfu_control": [],
            "marg_mean_log_cfu_treatment": [],
            "marg_mean_log_cfu_contrast": [],
            "marg_peak_log_cfu_control": [],
            "marg_peak_log_cfu_treatment": [],
            "marg_peak_log_cfu_contrast": [],
            "gcomp_sev_days_control": [],
            "gcomp_sev_days_treatment": [],
            "gcomp_sev_days_contrast": [],
            "gcomp_any_days_control": [],
            "gcomp_any_days_treatment": [],
            "gcomp_any_days_contrast": [],
            "cutpoints": ["cutpoint"],
        }

        if "ss_counts" in data or ("counts" in data and "agar_is_ss" in data):
            dims["ss_counts"] = ["ss_plate"]
            dims["ss_counts_rep"] = ["ss_plate"]
        if "mac_counts" in data or ("counts" in data and "agar_is_ss" in data):
            dims["mac_counts"] = ["mac_plate"]
            dims["mac_counts_rep"] = ["mac_plate"]

        from_cmdstan_kwargs: dict[str, Any] = {
            "posterior": posterior_fit,
            "posterior_predictive": posterior_rep,
            "log_likelihood": log_likelihood_vars,
            "observed_data": observed_data,
            "constant_data": constant_data,
            "coords": coords,
            "dims": dims,
            "save_warmup": False,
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
