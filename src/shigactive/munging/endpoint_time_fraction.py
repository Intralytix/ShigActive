from __future__ import annotations

"""Exact endpoint time-fraction munging for the rolling 60-minute artifacts.

This module computes participant- and arm-level fractions of time spent in
each endpoint state (fever-confirmed, symptom-based, historical, etc.) using
the precise per-minute temperature + symptom data. It is the source of truth
for the endpoint_timeseries_60min_{adjud,non}.parquet files that can be
regenerated via the CLI.

The build_* functions produce the dense matrices and tidy tables used both
by regeneration and by downstream reporting / validation.
"""

import argparse
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from shigactive.munging.endpoint_definitions import count_in_rolling_window
from shigactive.munging.endpoint_definitions import count_in_window
from shigactive.munging.endpoint_definitions import evaluate_definitions
from shigactive.munging.endpoint_definitions import evaluate_any_shigellosis
from shigactive.munging.endpoint_definitions import (
    evaluate_historical_cvd_any_shigellosis,
    evaluate_historical_cvd_severe_shigellosis,
)
from shigactive.munging.endpoint_definitions import (
    HISTORICAL_CVD_FEVER_MIN_GAP_MINUTES,
    HISTORICAL_CVD_FEVER_THRESHOLD_F,
    HISTORICAL_CVD_SEVERE_FEVER_THRESHOLD_F,
)
from shigactive.munging.endpoint_definitions import max_in_window
from shigactive.munging.endpoint_definitions import study_day_from_date
from shigactive.munging.endpoint_definitions import sum_in_rolling_window
from shigactive.munging.endpoint_definitions import sum_in_window
from shigactive.munging.endpoint_definitions import ANY_SHIGELLOSIS_WINDOW_HOURS
from shigactive.munging.cohort import CohortInfo
from shigactive.munging.cohort import study_day_start_datetime
from shigactive.munging.dataset import load_table
from shigactive.study.dataset import load_shigactive_study_dataset
from shigactive.config import resolve_outputs_dir


FEVER_THRESHOLD_F = 100.4
FEVER_HIGH_THRESHOLD_F = 102.2
FEVER_CONFIRM_MIN_GAP_MINUTES = 5
TABLE2_SYMPTOM_LABELS = {
    "Nausea",
    "Abdominal pain",
    "Abdominal cramping",
    "Myalgia",
    "Myalgia (body ache)",
    "Arthralgia",
    "Arthralgia (joint pain)",
    "Malaise",
    "Malaise (general discomfort)",
}
CRAMPING_LABEL = "Abdominal cramping"

ENDPOINT_TIMESERIES_KEEP_COLUMNS = [
    "pid",
    "sid",
    "cohort",
    "timestamp",
    "study_day",
    "hour_in_day",
    "variant",
    "loose_count_24h",
    "loose_weight_24h",
    "dysentery_count_24h",
    "fever_38c_24h",
    "cramping_day_overlap",
    "table2_day_overlap",
    "emesis_count_24h",
    "fever_100f_confirmed_24h",
    "fever_102f_confirmed_24h",
    "loose_count_48h",
    "loose_weight_48h",
    "max_single_loose_weight_24h",
    "max_single_loose_weight_48h",
    "fever_39c_confirmed_48h",
    "dysentery_present_48h",
    "def1_strict",
    "def2_strict",
    "def3_strict",
    "def1_maclennan",
    "def2_maclennan",
    "def3_maclennan",
    "any3_strict",
    "any3_maclennan",
    "any_shigellosis",
    "appendix_e_diarrhea",
    "appendix_e_fever",
    "appendix_e_dysentery",
    "appendix_e_moderate_to_severe",
    "appendix_e_any",
    "historical_cvd_any_shigellosis",
    "historical_cvd_severe_shigellosis",
]

ENDPOINT_TIMESERIES_INTEGER_COLUMNS = [
    "study_day",
    "loose_count_24h",
    "dysentery_count_24h",
    "fever_38c_24h",
    "cramping_day_overlap",
    "table2_day_overlap",
    "emesis_count_24h",
    "fever_100f_confirmed_24h",
    "fever_102f_confirmed_24h",
    "loose_count_48h",
    "fever_39c_confirmed_48h",
    "dysentery_present_48h",
    "def1_strict",
    "def2_strict",
    "def3_strict",
    "def1_maclennan",
    "def2_maclennan",
    "def3_maclennan",
    "any3_strict",
    "any3_maclennan",
    "any_shigellosis",
    "appendix_e_diarrhea",
    "appendix_e_fever",
    "appendix_e_dysentery",
    "appendix_e_moderate_to_severe",
    "appendix_e_any",
    "historical_cvd_any_shigellosis",
    "historical_cvd_severe_shigellosis",
]


def _build_cohort_info_from_dataset(dataset: Any) -> dict[str, CohortInfo]:
    participant_cohort = dataset.participant_cohort.copy()
    study_calendar = dataset.study_calendar.copy()
    if participant_cohort.empty or study_calendar.empty:
        return {}

    participant_cohort = participant_cohort.dropna(subset=["cohort"]).copy()
    participant_cohort["cohort"] = participant_cohort["cohort"].astype(str).str.strip()
    study_calendar = study_calendar.dropna(subset=["cohort", "calendar_date", "study_day"]).copy()
    study_calendar["cohort"] = study_calendar["cohort"].astype(str).str.strip()
    study_calendar["calendar_date"] = pd.to_datetime(
        study_calendar["calendar_date"], errors="coerce"
    )
    study_calendar["study_day"] = pd.to_numeric(
        study_calendar["study_day"], errors="coerce"
    )
    study_calendar = study_calendar.dropna(subset=["calendar_date", "study_day"]).copy()
    study_calendar["study_day"] = study_calendar["study_day"].astype(int)

    cohort_info: dict[str, CohortInfo] = {}
    for cohort, group in study_calendar.groupby("cohort", sort=False):
        challenge_rows = group[group["study_day"] == 2]
        if challenge_rows.empty:
            continue
        challenge_date = pd.Timestamp(challenge_rows.iloc[0]["calendar_date"]).to_pydatetime()
        sid_values = set(
            participant_cohort.loc[participant_cohort["cohort"] == cohort, "sid"]
            .dropna()
            .astype(str)
        )
        cohort_info[str(cohort)] = CohortInfo(
            challenge_date=challenge_date,
            sids=sid_values,
        )
    return cohort_info
def _load_temperature_measurements_from_dataset(outputs_dir: Path, variant: str) -> pd.DataFrame:
    try:
        return load_table("vitals_temperature_measurements", outputs_dir=outputs_dir).copy()
    except FileNotFoundError:
        return pd.DataFrame(columns=["pid", "measurement_dt", "temperature_f"])


def _load_fever_times_from_measurements(
    temperature_measurements: pd.DataFrame,
    *,
    threshold_f: float,
) -> dict[int, list[datetime]]:
    fever: dict[int, list[datetime]] = {}
    if temperature_measurements.empty:
        return fever

    temp_df = temperature_measurements.copy()
    temp_df["pid"] = pd.to_numeric(temp_df.get("pid"), errors="coerce")
    temp_df["measurement_dt"] = pd.to_datetime(temp_df.get("measurement_dt"), errors="coerce")
    temp_df["temperature_f"] = pd.to_numeric(temp_df.get("temperature_f"), errors="coerce")
    temp_df = temp_df.dropna(subset=["pid", "measurement_dt", "temperature_f"]).copy()
    temp_df = temp_df[temp_df["temperature_f"] >= float(threshold_f)].copy()

    for pid, group in temp_df.groupby("pid", sort=False):
        fever[int(pid)] = sorted(
            pd.Timestamp(ts).to_pydatetime() for ts in group["measurement_dt"].tolist()
        )
    return fever


def _load_confirmed_fever_times_from_measurements(
    temperature_measurements: pd.DataFrame,
    *,
    threshold_f: float,
    min_gap_minutes: int,
) -> dict[int, list[datetime]]:
    high_temp_measurements = _load_fever_times_from_measurements(
        temperature_measurements,
        threshold_f=threshold_f,
    )
    confirmed: dict[int, list[datetime]] = {}
    min_gap = timedelta(minutes=int(min_gap_minutes))
    max_gap = timedelta(hours=ANY_SHIGELLOSIS_WINDOW_HOURS)

    for pid, measurements in high_temp_measurements.items():
        confirmed_times: list[datetime] = []
        for idx, current in enumerate(measurements):
            paired = False
            back_idx = idx - 1
            while back_idx >= 0:
                previous = measurements[back_idx]
                delta = current - previous
                if delta > max_gap:
                    break
                if delta >= min_gap:
                    paired = True
                    break
                back_idx -= 1
            if paired:
                confirmed_times.append(current)
        if confirmed_times:
            confirmed[int(pid)] = confirmed_times
    return confirmed


def _load_ae_day_flags_from_dataset(
    *,
    outputs_dir: Path,
) -> tuple[dict[tuple[int, int], int], dict[tuple[int, int], int]]:
    try:
        ae_events = load_table("ae_events", outputs_dir=outputs_dir).copy()
    except FileNotFoundError:
        return {}, {}

    if ae_events.empty:
        return {}, {}

    ae = ae_events.copy()
    ae["pid"] = pd.to_numeric(ae.get("pid"), errors="coerce")
    if "day_raw" in ae.columns:
        ae["day_raw"] = pd.to_numeric(ae["day_raw"], errors="coerce")
    else:
        ae["day_raw"] = pd.to_numeric(ae.get("day"), errors="coerce")
    ae["grade"] = pd.to_numeric(ae.get("grade"), errors="coerce")
    ae["symptom_label"] = ae.get("symptom_label").astype(str)
    ae = ae.dropna(subset=["pid", "day_raw", "grade"]).copy()
    if ae.empty:
        return {}, {}

    ae["pid"] = ae["pid"].astype(int)
    ae["day_raw"] = ae["day_raw"].astype(int)
    ae = ae[ae["grade"] >= 2].copy()
    ae["flag_day"] = ae["day_raw"] + 1

    cramping_map: dict[tuple[int, int], int] = {}
    table2_map: dict[tuple[int, int], int] = {}
    for (pid, flag_day), group in ae.groupby(["pid", "flag_day"], sort=False):
        labels = set(group["symptom_label"].dropna().astype(str))
        cramping_map[(int(pid), int(flag_day))] = int(CRAMPING_LABEL in labels)
        table2_map[(int(pid), int(flag_day))] = int(
            any(label in TABLE2_SYMPTOM_LABELS for label in labels)
        )
    return cramping_map, table2_map


def _load_emesis_times_from_dataset(outputs_dir: Path) -> dict[int, list[datetime]]:
    try:
        emesis_events = load_table("emesis_events", outputs_dir=outputs_dir).copy()
    except FileNotFoundError:
        return {}

    if emesis_events.empty:
        return {}

    timestamp_column = None
    for candidate in ["dt", "event_dt", "timestamp", "emesis_dt"]:
        if candidate in emesis_events.columns:
            timestamp_column = candidate
            break
    if timestamp_column is None or "pid" not in emesis_events.columns:
        return {}

    emesis_events["pid"] = pd.to_numeric(emesis_events["pid"], errors="coerce")
    emesis_events[timestamp_column] = pd.to_datetime(
        emesis_events[timestamp_column], errors="coerce"
    )
    emesis_events = emesis_events.dropna(subset=["pid", timestamp_column]).copy()
    if emesis_events.empty:
        return {}

    emesis_times: dict[int, list[datetime]] = {}
    for pid, group in emesis_events.groupby("pid", sort=False):
        emesis_times[int(pid)] = sorted(
            pd.Timestamp(ts).to_pydatetime() for ts in group[timestamp_column].tolist()
        )
    return emesis_times


def _cohort_window(
    cohort_meta: CohortInfo, day_start: int, day_end: int
) -> tuple[datetime, datetime]:
    start = study_day_start_datetime(day_start, cohort_meta)
    end = study_day_start_datetime(day_end + 1, cohort_meta)
    return start, end


def _window_days(t: datetime, cohort_meta: CohortInfo) -> tuple[int, int]:
    d_end = int(study_day_from_date(t, cohort_meta.challenge_date))
    d_start = int(
        study_day_from_date(t - timedelta(hours=24), cohort_meta.challenge_date)
    )
    return d_start, d_end


def _scalar_endpoint_array(value: int | float) -> Any:
    return np.asarray(value)


def _change_points(
    start: datetime,
    end: datetime,
    loose_times: list[datetime],
    dys_times: list[datetime],
    fever_times: list[datetime],
    fever_confirmed_100f_times: list[datetime],
    fever_confirmed_102f_times: list[datetime],
    fever_confirmed_times: list[datetime],
    emesis_times: list[datetime],
) -> list[datetime]:
    points = {start, end}
    for ts in loose_times:
        if start <= ts <= end:
            points.add(ts)
        expiry = ts + timedelta(hours=24)
        if start <= expiry <= end:
            points.add(expiry)
        expiry_48h = ts + timedelta(hours=ANY_SHIGELLOSIS_WINDOW_HOURS)
        if start <= expiry_48h <= end:
            points.add(expiry_48h)
    for ts in dys_times:
        if start <= ts <= end:
            points.add(ts)
        expiry = ts + timedelta(hours=24)
        if start <= expiry <= end:
            points.add(expiry)
        expiry_48h = ts + timedelta(hours=ANY_SHIGELLOSIS_WINDOW_HOURS)
        if start <= expiry_48h <= end:
            points.add(expiry_48h)
    for ts in fever_times:
        if start <= ts <= end:
            points.add(ts)
        expiry = ts + timedelta(hours=24)
        if start <= expiry <= end:
            points.add(expiry)
        expiry_48h = ts + timedelta(hours=ANY_SHIGELLOSIS_WINDOW_HOURS)
        if start <= expiry_48h <= end:
            points.add(expiry_48h)
    for ts in fever_confirmed_times:
        if start <= ts <= end:
            points.add(ts)
        expiry_48h = ts + timedelta(hours=ANY_SHIGELLOSIS_WINDOW_HOURS)
        if start <= expiry_48h <= end:
            points.add(expiry_48h)
    for ts in fever_confirmed_100f_times:
        if start <= ts <= end:
            points.add(ts)
        expiry = ts + timedelta(hours=24)
        if start <= expiry <= end:
            points.add(expiry)
    for ts in fever_confirmed_102f_times:
        if start <= ts <= end:
            points.add(ts)
        expiry = ts + timedelta(hours=24)
        if start <= expiry <= end:
            points.add(expiry)
    for ts in emesis_times:
        if start <= ts <= end:
            points.add(ts)
        expiry = ts + timedelta(hours=24)
        if start <= expiry <= end:
            points.add(expiry)

    day_cursor = datetime.combine(start.date(), datetime.min.time())
    if day_cursor < start:
        day_cursor += timedelta(days=1)
    while day_cursor < end:
        points.add(day_cursor)
        day_cursor += timedelta(days=1)

    return sorted(points)


def _participant_exact_seconds(
    pid: int,
    sid: str,
    cohort: str,
    cohort_meta: CohortInfo,
    day_start: int,
    day_end: int,
    loose_times: list[datetime],
    loose_weights: list[float],
    loose_prefix: list[float],
    dys_times: list[datetime],
    fever_times: list[datetime],
    fever_confirmed_100f_times: list[datetime],
    fever_confirmed_102f_times: list[datetime],
    fever_confirmed_39c_times: list[datetime],
    emesis_times: list[datetime],
    cramping_flags: dict[tuple[int, int], int],
    table2_flags: dict[tuple[int, int], int],
) -> dict[str, object]:
    start, end = _cohort_window(cohort_meta, day_start, day_end)
    points = _change_points(
        start,
        end,
        loose_times,
        dys_times,
        fever_times,
        fever_confirmed_100f_times,
        fever_confirmed_102f_times,
        fever_confirmed_39c_times,
        emesis_times,
    )
    if points[-1] != end:
        points.append(end)

    numerators = {
        "def1_strict": 0.0,
        "def2_strict": 0.0,
        "def3_strict": 0.0,
        "def1_maclennan": 0.0,
        "def2_maclennan": 0.0,
        "def3_maclennan": 0.0,
        "any3_strict": 0.0,
        "any3_maclennan": 0.0,
        "any_shigellosis": 0.0,
        "appendix_e_diarrhea": 0.0,
        "appendix_e_fever": 0.0,
        "appendix_e_dysentery": 0.0,
        "appendix_e_moderate_to_severe": 0.0,
        "appendix_e_any": 0.0,
        "historical_cvd_any_shigellosis": 0.0,
        "historical_cvd_severe_shigellosis": 0.0,
    }

    records = _participant_exact_interval_records(
        pid=pid,
        cohort_meta=cohort_meta,
        start=start,
        end=end,
        loose_times=loose_times,
        loose_weights=loose_weights,
        loose_prefix=loose_prefix,
        dys_times=dys_times,
        fever_times=fever_times,
        fever_confirmed_100f_times=fever_confirmed_100f_times,
        fever_confirmed_102f_times=fever_confirmed_102f_times,
        fever_confirmed_39c_times=fever_confirmed_39c_times,
        emesis_times=emesis_times,
        cramping_flags=cramping_flags,
        table2_flags=table2_flags,
    )
    for record in records:
        duration_raw = record.get("duration_seconds", 0.0)
        duration = float(duration_raw) if isinstance(duration_raw, (int, float)) else 0.0
        if record["def1_strict"]:
            numerators["def1_strict"] += duration
            numerators["appendix_e_diarrhea"] += duration
        if record["def2_strict"]:
            numerators["def2_strict"] += duration
            numerators["appendix_e_fever"] += duration
        if record["def3_strict"]:
            numerators["def3_strict"] += duration
            numerators["appendix_e_dysentery"] += duration
        if record["def1_maclennan"]:
            numerators["def1_maclennan"] += duration
        if record["def2_maclennan"]:
            numerators["def2_maclennan"] += duration
        if record["def3_maclennan"]:
            numerators["def3_maclennan"] += duration
        if record["any3_strict"]:
            numerators["any3_strict"] += duration
            numerators["appendix_e_moderate_to_severe"] += duration
        if record["any3_maclennan"]:
            numerators["any3_maclennan"] += duration
        if record["appendix_e_any"]:
            numerators["any_shigellosis"] += duration
            numerators["appendix_e_any"] += duration
        if record["historical_cvd_any_shigellosis"]:
            numerators["historical_cvd_any_shigellosis"] += duration
        if record["historical_cvd_severe_shigellosis"]:
            numerators["historical_cvd_severe_shigellosis"] += duration

    denominator = float((end - start).total_seconds())
    out: dict[str, object] = {
        "participant_id": pid,
        "sid": sid,
        "cohort": cohort,
        "denominator_seconds": denominator,
    }
    for key, value in numerators.items():
        out[f"{key}_seconds"] = float(value)
        out[f"{key}_pct"] = float(value / denominator) if denominator > 0 else 0.0
    return out


def _participant_exact_interval_records(
    *,
    pid: int,
    cohort_meta: CohortInfo,
    start: datetime,
    end: datetime,
    loose_times: list[datetime],
    loose_weights: list[float],
    loose_prefix: list[float],
    dys_times: list[datetime],
    fever_times: list[datetime],
    fever_confirmed_100f_times: list[datetime],
    fever_confirmed_102f_times: list[datetime],
    fever_confirmed_39c_times: list[datetime],
    emesis_times: list[datetime],
    cramping_flags: dict[tuple[int, int], int],
    table2_flags: dict[tuple[int, int], int],
) -> list[dict[str, object]]:
    points = _change_points(
        start,
        end,
        loose_times,
        dys_times,
        fever_times,
        fever_confirmed_100f_times,
        fever_confirmed_102f_times,
        fever_confirmed_39c_times,
        emesis_times,
    )
    if points[-1] != end:
        points.append(end)

    records: list[dict[str, object]] = []
    for left, right in zip(points[:-1], points[1:]):
        if right <= left:
            continue
        duration = float((right - left).total_seconds())
        t = left

        loose_count = count_in_rolling_window(loose_times, t)
        loose_weight = sum_in_rolling_window(loose_times, loose_prefix, t)
        dys_count = count_in_rolling_window(dys_times, t)
        fever_count = count_in_rolling_window(fever_times, t)
        fever = int(fever_count > 0)
        emesis_count_24h = count_in_rolling_window(emesis_times, t)
        fever_100f_confirmed_24h = int(
            count_in_rolling_window(fever_confirmed_100f_times, t) > 0
        )
        fever_102f_confirmed_24h = int(
            count_in_rolling_window(fever_confirmed_102f_times, t) > 0
        )
        max_single_loose_weight_24h = max_in_window(
            loose_times,
            loose_weights,
            t,
            window_hours=24,
        )
        loose_count_48h = count_in_window(
            loose_times,
            t,
            window_hours=ANY_SHIGELLOSIS_WINDOW_HOURS,
        )
        loose_weight_48h = sum_in_window(
            loose_times,
            loose_prefix,
            t,
            window_hours=ANY_SHIGELLOSIS_WINDOW_HOURS,
        )
        max_single_loose_weight_48h = max_in_window(
            loose_times,
            loose_weights,
            t,
            window_hours=ANY_SHIGELLOSIS_WINDOW_HOURS,
        )
        fever_39c_confirmed_48h = int(
            count_in_window(
                fever_confirmed_39c_times,
                t,
                window_hours=ANY_SHIGELLOSIS_WINDOW_HOURS,
            )
            > 0
        )
        dysentery_present_48h = int(
            count_in_window(
                dys_times,
                t,
                window_hours=ANY_SHIGELLOSIS_WINDOW_HOURS,
            )
            > 0
        )

        d0, d1 = _window_days(t, cohort_meta)
        days = {d0, d1}
        cramping = int(any(cramping_flags.get((pid, day), 0) for day in days))
        table2 = int(any(table2_flags.get((pid, day), 0) for day in days))
        state = evaluate_definitions(
            loose_count_24h=_scalar_endpoint_array(loose_count),
            loose_weight_24h=_scalar_endpoint_array(loose_weight),
            dysentery_count_24h=_scalar_endpoint_array(dys_count),
            fever_38c_24h=_scalar_endpoint_array(fever),
            cramping_day_overlap=_scalar_endpoint_array(cramping),
            table2_day_overlap=_scalar_endpoint_array(table2),
            emesis_count_24h=_scalar_endpoint_array(emesis_count_24h),
        )
        any_shigellosis = int(
            evaluate_any_shigellosis(
                loose_count_48h=_scalar_endpoint_array(loose_count_48h),
                loose_weight_48h=_scalar_endpoint_array(loose_weight_48h),
                max_single_loose_weight_48h=_scalar_endpoint_array(
                    max_single_loose_weight_48h
                ),
                fever_39c_confirmed_48h=_scalar_endpoint_array(
                    fever_39c_confirmed_48h
                ),
                dysentery_present_48h=_scalar_endpoint_array(dysentery_present_48h),
            )
        )
        historical_cvd_any_shigellosis = int(
            evaluate_historical_cvd_any_shigellosis(
                loose_count_24h=_scalar_endpoint_array(loose_count),
                loose_weight_24h=_scalar_endpoint_array(loose_weight),
                max_single_loose_weight_24h=_scalar_endpoint_array(
                    max_single_loose_weight_24h
                ),
                dysentery_count_24h=_scalar_endpoint_array(dys_count),
                fever_100f_confirmed_24h=_scalar_endpoint_array(
                    fever_100f_confirmed_24h
                ),
            )
        )
        historical_cvd_severe_shigellosis = int(
            evaluate_historical_cvd_severe_shigellosis(
                loose_count_24h=_scalar_endpoint_array(loose_count),
                loose_weight_24h=_scalar_endpoint_array(loose_weight),
                max_single_loose_weight_24h=_scalar_endpoint_array(
                    max_single_loose_weight_24h
                ),
                dysentery_count_24h=_scalar_endpoint_array(dys_count),
                fever_102f_confirmed_24h=_scalar_endpoint_array(
                    fever_102f_confirmed_24h
                ),
            )
        )
        records.append(
            {
                "left": left,
                "right": right,
                "duration_seconds": duration,
                "loose_count_24h": int(loose_count),
                "loose_weight_24h": float(loose_weight),
                "dysentery_count_24h": int(dys_count),
                "fever_38c_24h": int(fever_count),
                "cramping_day_overlap": int(cramping),
                "table2_day_overlap": int(table2),
                "emesis_count_24h": int(emesis_count_24h),
                "fever_100f_confirmed_24h": int(
                    count_in_rolling_window(fever_confirmed_100f_times, t)
                ),
                "fever_102f_confirmed_24h": int(
                    count_in_rolling_window(fever_confirmed_102f_times, t)
                ),
                "loose_count_48h": int(loose_count_48h),
                "loose_weight_48h": float(loose_weight_48h),
                "max_single_loose_weight_24h": float(max_single_loose_weight_24h),
                "max_single_loose_weight_48h": float(max_single_loose_weight_48h),
                "fever_39c_confirmed_48h": int(
                    count_in_window(
                        fever_confirmed_39c_times,
                        t,
                        window_hours=ANY_SHIGELLOSIS_WINDOW_HOURS,
                    )
                ),
                "dysentery_present_48h": int(dysentery_present_48h),
                "def1_strict": int(state.def1_strict),
                "def2_strict": int(state.def2_strict),
                "def3_strict": int(state.def3_strict),
                "def1_maclennan": int(state.def1_maclennan),
                "def2_maclennan": int(state.def2_maclennan),
                "def3_maclennan": int(state.def3_maclennan),
                "any3_strict": int(state.any3_strict),
                "any3_maclennan": int(state.any3_maclennan),
                # Store the Appendix E aliases directly on each exact interval
                # record so downstream day-matrix builders can key by the
                # requested endpoint_definition without silently falling back
                # to zero when an alias name is used.
                "appendix_e_diarrhea": int(state.def1_strict),
                "appendix_e_fever": int(state.def2_strict),
                "appendix_e_dysentery": int(state.def3_strict),
                "appendix_e_moderate_to_severe": int(state.any3_strict),
                "any_shigellosis": any_shigellosis,
                "appendix_e_any": any_shigellosis,
                "historical_cvd_any_shigellosis": historical_cvd_any_shigellosis,
                "historical_cvd_severe_shigellosis": historical_cvd_severe_shigellosis,
            }
        )
    return records


def _load_exact_endpoint_context(
    *,
    outputs_dir: Path,
    variant: str,
) -> tuple[
    dict[int, int],
    dict[int, str],
    dict[str, CohortInfo],
    dict[int, list[tuple[datetime, float, int]]],
    dict[int, list[datetime]],
    dict[int, list[datetime]],
    dict[int, list[datetime]],
    dict[int, list[datetime]],
    dict[tuple[int, int], int],
    dict[tuple[int, int], int],
    dict[int, list[datetime]],
]:
    dataset = load_shigactive_study_dataset(outputs_dir=outputs_dir, variant=variant)
    participants = dataset.participants.copy()
    participants = participants.sort_values(["treatment", "pid"], kind="stable")
    pid_to_sid = dict(
        zip(participants["pid"].astype(int), participants["itx_id"].astype(str))
    )
    pid_to_arm = dict(
        zip(participants["pid"].astype(int), participants["treatment"].astype(int))
    )
    participant_cohort = dataset.participant_cohort.copy()
    participant_cohort["pid"] = pd.to_numeric(participant_cohort["pid"], errors="coerce")
    participant_cohort = participant_cohort.dropna(subset=["pid", "cohort"]).copy()
    participant_cohort["pid"] = participant_cohort["pid"].astype(int)
    participant_cohort["cohort"] = participant_cohort["cohort"].astype(str).str.strip()
    pid_to_cohort = dict(zip(participant_cohort["pid"], participant_cohort["cohort"]))

    cohort_info = _build_cohort_info_from_dataset(dataset)
    temperature_measurements = _load_temperature_measurements_from_dataset(
        outputs_dir, variant
    )
    fever_times = _load_fever_times_from_measurements(
        temperature_measurements,
        threshold_f=FEVER_THRESHOLD_F,
    )
    fever_100f_confirmation_times = _load_confirmed_fever_times_from_measurements(
        temperature_measurements,
        threshold_f=HISTORICAL_CVD_FEVER_THRESHOLD_F,
        min_gap_minutes=HISTORICAL_CVD_FEVER_MIN_GAP_MINUTES,
    )
    fever_102f_confirmation_times = _load_confirmed_fever_times_from_measurements(
        temperature_measurements,
        threshold_f=HISTORICAL_CVD_SEVERE_FEVER_THRESHOLD_F,
        min_gap_minutes=HISTORICAL_CVD_FEVER_MIN_GAP_MINUTES,
    )
    fever_39c_confirmation_times = _load_confirmed_fever_times_from_measurements(
        temperature_measurements,
        threshold_f=FEVER_HIGH_THRESHOLD_F,
        min_gap_minutes=FEVER_CONFIRM_MIN_GAP_MINUTES,
    )
    cramping_flags, table2_flags = _load_ae_day_flags_from_dataset(
        outputs_dir=outputs_dir,
    )
    emesis_times = _load_emesis_times_from_dataset(outputs_dir)

    missing_cohort_pids = sorted(set(pid_to_sid).difference(pid_to_cohort))
    if missing_cohort_pids:
        raise ValueError(
            "participant_cohort table is missing cohort assignments for pids: "
            f"{missing_cohort_pids[:5]}"
        )
    missing_cohorts = sorted(set(pid_to_cohort.values()).difference(cohort_info))
    if missing_cohorts:
        raise ValueError(
            "study_calendar table is missing challenge dates for cohorts: "
            f"{missing_cohorts}"
        )

    stool_events = dataset.stool_events.copy()
    stool_events = stool_events[stool_events["grade"].isin([3, 4, 5])].copy()
    stool_events["dt"] = pd.to_datetime(stool_events["dt"], errors="coerce")
    stool_events = stool_events.dropna(subset=["dt", "pid"])
    stool_events["pid"] = stool_events["pid"].astype(int)
    by_pid: dict[int, list[tuple[datetime, float, int]]] = {}
    for row in stool_events.itertuples(index=False):
        by_pid.setdefault(int(row.pid), []).append(
            (
                getattr(row, "dt").to_pydatetime(),
                float(getattr(row, "weight", 0.0) or 0.0),
                int(getattr(row, "dysentery", 0) or 0),
            )
        )
    return (
        pid_to_arm,
        pid_to_cohort,
        cohort_info,
        by_pid,
        fever_times,
        fever_100f_confirmation_times,
        fever_102f_confirmation_times,
        fever_39c_confirmation_times,
        cramping_flags,
        table2_flags,
        emesis_times,
    )


def build_exact_endpoint_day_matrices(
    *,
    outputs_dir: Path,
    variant: str,
    endpoint_definition: str,
    participant_pid_values: list[int],
    day_raw_values: list[int],
) -> dict[str, object]:
    """Build dense day-level matrices of exact time spent in an endpoint state.

    Uses per-minute temperature/symptom data to compute precise fractions
    rather than binned approximations. Returns a dict with arrays for
    numerators, denominators, and per-participant daily fractions.
    """
    (
        pid_to_arm,
        pid_to_cohort,
        cohort_info,
        by_pid,
        fever_times,
        fever_100f_confirmation_times,
        fever_102f_confirmation_times,
        fever_39c_confirmation_times,
        cramping_flags,
        table2_flags,
        emesis_times,
    ) = _load_exact_endpoint_context(outputs_dir=outputs_dir, variant=variant)

    n_participants = len(participant_pid_values)
    n_days = len(day_raw_values)
    unqualified_exposure_hours = np.zeros((n_participants, n_days), dtype=float)
    qualified_exposure_hours = np.zeros((n_participants, n_days), dtype=float)
    number_on_events_by_day = np.zeros((n_participants, n_days), dtype=int)
    number_off_events_by_day = np.zeros((n_participants, n_days), dtype=int)
    interval_length_hours = np.full(n_days, 24.0, dtype=float)

    day_to_index = {int(day_raw): idx for idx, day_raw in enumerate(day_raw_values)}
    for participant_index, pid in enumerate(participant_pid_values):
        pid = int(pid)
        cohort = pid_to_cohort[pid]
        cohort_meta = cohort_info[cohort]
        events = sorted(by_pid.get(pid, []), key=lambda x: x[0])
        loose = [(dt, weight) for dt, weight, _ in events]
        loose_times = [t for t, _ in loose]
        loose_weights = [float(weight) for _, weight in loose]
        loose_prefix = [0.0]
        for weight in loose_weights:
            loose_prefix.append(loose_prefix[-1] + weight)
        dys_times = sorted([dt for dt, _, dys in events if dys == 1])
        fever = sorted(fever_times.get(pid, []))
        fever_confirmed_100f = sorted(fever_100f_confirmation_times.get(pid, []))
        fever_confirmed_102f = sorted(fever_102f_confirmation_times.get(pid, []))
        fever_confirmed_39c = sorted(fever_39c_confirmation_times.get(pid, []))
        emesis = sorted(emesis_times.get(pid, []))
        start, end = _cohort_window(cohort_meta, min(day_raw_values), max(day_raw_values))
        records = _participant_exact_interval_records(
            pid=pid,
            cohort_meta=cohort_meta,
            start=start,
            end=end,
            loose_times=loose_times,
            loose_weights=loose_weights,
            loose_prefix=loose_prefix,
            dys_times=dys_times,
            fever_times=fever,
            fever_confirmed_100f_times=fever_confirmed_100f,
            fever_confirmed_102f_times=fever_confirmed_102f,
            fever_confirmed_39c_times=fever_confirmed_39c,
            emesis_times=emesis,
            cramping_flags=cramping_flags,
            table2_flags=table2_flags,
        )
        if not records:
            continue
        # Do not invent a transition at the left edge of the export window.
        # The first record tells us which state the participant is already in
        # when the modeled window begins.
        previous_state = int(records[0].get(endpoint_definition, 0))
        last_unqualified_day_index: int | None = None
        last_qualified_day_index: int | None = None
        for record in records:
            left = record["left"]
            right = record["right"]
            state = int(record.get(endpoint_definition, 0))
            transition_recorded = False
            segment_start = left
            while segment_start < right:
                current_day_raw = int(study_day_from_date(segment_start, cohort_meta.challenge_date))
                day_index = day_to_index.get(current_day_raw)
                next_day_start = study_day_start_datetime(current_day_raw + 1, cohort_meta)
                segment_end = min(right, next_day_start)
                duration_hours = float((segment_end - segment_start).total_seconds() / 3600.0)
                if day_index is not None and duration_hours > 0:
                    if not transition_recorded and state != previous_state:
                        # Attribute transitions to source-state exposure because
                        # the auxiliary Stan model defines on/off hazards on
                        # time at risk in the source state.
                        if previous_state == 0 and state == 1:
                            if last_unqualified_day_index is None:
                                raise ValueError(
                                    "On transition without prior unqualified exposure "
                                    f"for pid={pid} day_raw={current_day_raw}"
                                )
                            number_on_events_by_day[
                                participant_index, last_unqualified_day_index
                            ] += 1
                        elif previous_state == 1 and state == 0:
                            if last_qualified_day_index is None:
                                raise ValueError(
                                    "Off transition without prior qualified exposure "
                                    f"for pid={pid} day_raw={current_day_raw}"
                                )
                            number_off_events_by_day[
                                participant_index, last_qualified_day_index
                            ] += 1
                        transition_recorded = True
                    if state == 0:
                        unqualified_exposure_hours[participant_index, day_index] += duration_hours
                        last_unqualified_day_index = int(day_index)
                    else:
                        qualified_exposure_hours[participant_index, day_index] += duration_hours
                        last_qualified_day_index = int(day_index)
                segment_start = segment_end
            previous_state = state

    bad_on_rows = np.argwhere(
        (number_on_events_by_day > 0) & (unqualified_exposure_hours <= 0)
    )
    if bad_on_rows.size > 0:
        participant_index, day_index = [int(value) for value in bad_on_rows[0]]
        raise ValueError(
            "Exact endpoint day matrix has on event with zero unqualified exposure: "
            f"pid={participant_pid_values[participant_index]} "
            f"day_raw={day_raw_values[day_index]}"
        )

    bad_off_rows = np.argwhere(
        (number_off_events_by_day > 0) & (qualified_exposure_hours <= 0)
    )
    if bad_off_rows.size > 0:
        participant_index, day_index = [int(value) for value in bad_off_rows[0]]
        raise ValueError(
            "Exact endpoint day matrix has off event with zero qualified exposure: "
            f"pid={participant_pid_values[participant_index]} "
            f"day_raw={day_raw_values[day_index]}"
        )

    observed_duration_hours = qualified_exposure_hours.sum(axis=1).tolist()
    return {
        "interval_length_hours": interval_length_hours.tolist(),
        "unqualified_exposure_hours": unqualified_exposure_hours,
        "qualified_exposure_hours": qualified_exposure_hours,
        "number_on_events_by_day": number_on_events_by_day,
        "number_off_events_by_day": number_off_events_by_day,
        "illness_duration_obs_hours": observed_duration_hours,
        "treatment": [int(pid_to_arm[int(pid)]) for pid in participant_pid_values],
    }


def build_confirmed_fever39_48h_day_matrix(
    *,
    outputs_dir: Path,
    variant: str,
    participant_pid_values: list[int],
    day_raw_values: list[int],
) -> np.ndarray:
    (
        _pid_to_arm,
        pid_to_cohort,
        cohort_info,
        _by_pid,
        _fever_times,
        _fever_100f_confirmation_times,
        _fever_102f_confirmation_times,
        fever_39c_confirmation_times,
        _cramping_flags,
        _table2_flags,
        _emesis_times,
    ) = _load_exact_endpoint_context(outputs_dir=outputs_dir, variant=variant)

    fever39_by_day = np.zeros(
        (len(participant_pid_values), len(day_raw_values)),
        dtype=float,
    )
    for participant_index, pid in enumerate(participant_pid_values):
        pid = int(pid)
        cohort_meta = cohort_info[pid_to_cohort[pid]]
        fever39_times = sorted(fever_39c_confirmation_times.get(pid, []))
        for day_index, day_raw in enumerate(day_raw_values):
            day_end = study_day_start_datetime(int(day_raw) + 1, cohort_meta)
            fever39_by_day[participant_index, day_index] = float(
                count_in_window(
                    fever39_times,
                    day_end,
                    window_hours=ANY_SHIGELLOSIS_WINDOW_HOURS,
                )
                > 0
            )
    return fever39_by_day


def build_exact_endpoint_chunk_data(
    *,
    outputs_dir: Path,
    variant: str,
    endpoint_definition: str,
    participant_pid_values: list[int],
    day_raw_values: list[int],
    chunk_width_hours: float,
) -> dict[str, object]:
    """Build the Stan data chunk for a single exact endpoint definition.

    Produces the arrays (N, M, pid, day, etc.) expected by the
    timeseries_glm model when using exact (non-binned) endpoint data.
    """
    if chunk_width_hours <= 0:
        raise ValueError("chunk_width_hours must be > 0")
    chunk_width_rounded = int(round(chunk_width_hours))
    if not np.isclose(chunk_width_hours, float(chunk_width_rounded)):
        raise ValueError("chunk_width_hours must be an integer number of hours")
    if 24 % chunk_width_rounded != 0:
        raise ValueError("chunk_width_hours must divide 24 exactly")

    (
        pid_to_arm,
        pid_to_cohort,
        cohort_info,
        by_pid,
        fever_times,
        fever_100f_confirmation_times,
        fever_102f_confirmation_times,
        fever_39c_confirmation_times,
        cramping_flags,
        table2_flags,
        emesis_times,
    ) = _load_exact_endpoint_context(outputs_dir=outputs_dir, variant=variant)
    exact_day_matrices = build_exact_endpoint_day_matrices(
        outputs_dir=outputs_dir,
        variant=variant,
        endpoint_definition=endpoint_definition,
        participant_pid_values=participant_pid_values,
        day_raw_values=day_raw_values,
    )

    bins_per_day = 24 // chunk_width_rounded
    total_chunks = len(participant_pid_values) * len(day_raw_values) * bins_per_day
    chunk_pid = np.zeros(total_chunks, dtype=int)
    chunk_arm = np.zeros(total_chunks, dtype=int)
    chunk_treatment = np.zeros(total_chunks, dtype=int)
    chunk_state = np.zeros(total_chunks, dtype=int)
    chunk_prev_state = np.zeros(total_chunks, dtype=int)
    chunk_day_raw = np.zeros(total_chunks, dtype=int)
    chunk_bin_idx_in_day = np.zeros(total_chunks, dtype=int)
    chunk_start_time_hours = np.zeros(total_chunks, dtype=float)
    chunk_center_time_hours = np.zeros(total_chunks, dtype=float)
    chunk_width_hours_array = np.full(total_chunks, float(chunk_width_rounded), dtype=float)
    chunk_pid_value = np.zeros(total_chunks, dtype=int)

    chunk_index = 0
    for participant_index, pid in enumerate(participant_pid_values):
        pid = int(pid)
        stan_pid = participant_index + 1
        cohort_meta = cohort_info[pid_to_cohort[pid]]
        events = sorted(by_pid.get(pid, []), key=lambda x: x[0])
        loose = [(dt, weight) for dt, weight, _ in events]
        loose_times = [t for t, _ in loose]
        loose_weights = [float(weight) for _, weight in loose]
        loose_prefix = [0.0]
        for weight in loose_weights:
            loose_prefix.append(loose_prefix[-1] + weight)
        dys_times = sorted([dt for dt, _, dys in events if dys == 1])
        fever = sorted(fever_times.get(pid, []))
        fever_confirmed_100f = sorted(fever_100f_confirmation_times.get(pid, []))
        fever_confirmed_102f = sorted(fever_102f_confirmation_times.get(pid, []))
        fever_confirmed_39c = sorted(fever_39c_confirmation_times.get(pid, []))
        emesis = sorted(emesis_times.get(pid, []))
        start, end = _cohort_window(cohort_meta, min(day_raw_values), max(day_raw_values))
        records = _participant_exact_interval_records(
            pid=pid,
            cohort_meta=cohort_meta,
            start=start,
            end=end,
            loose_times=loose_times,
            loose_weights=loose_weights,
            loose_prefix=loose_prefix,
            dys_times=dys_times,
            fever_times=fever,
            fever_confirmed_100f_times=fever_confirmed_100f,
            fever_confirmed_102f_times=fever_confirmed_102f,
            fever_confirmed_39c_times=fever_confirmed_39c,
            emesis_times=emesis,
            cramping_flags=cramping_flags,
            table2_flags=table2_flags,
        )
        previous_state: int | None = None
        for day_position, day_raw in enumerate(day_raw_values):
            day_start = study_day_start_datetime(int(day_raw), cohort_meta)
            for bin_idx in range(bins_per_day):
                left = day_start + timedelta(hours=bin_idx * chunk_width_rounded)
                right = left + timedelta(hours=chunk_width_rounded)
                qualified_seconds = 0.0
                for record in records:
                    record_left = record["left"]
                    record_right = record["right"]
                    if record_right <= left or record_left >= right:
                        continue
                    overlap_left = max(left, record_left)
                    overlap_right = min(right, record_right)
                    if overlap_right <= overlap_left:
                        continue
                    if int(record.get(endpoint_definition, 0)) == 1:
                        qualified_seconds += float(
                            (overlap_right - overlap_left).total_seconds()
                        )
                state = int(qualified_seconds > 0.5 * chunk_width_rounded * 3600.0)
                if previous_state is None:
                    # The first chunk inherits its previous state from itself so
                    # diagnostics do not create an artificial left-edge onset.
                    previous_state = state
                chunk_pid[chunk_index] = stan_pid
                chunk_pid_value[chunk_index] = pid
                chunk_arm[chunk_index] = int(pid_to_arm[pid]) + 1
                chunk_treatment[chunk_index] = int(pid_to_arm[pid])
                chunk_state[chunk_index] = state
                chunk_prev_state[chunk_index] = previous_state
                chunk_day_raw[chunk_index] = int(day_raw)
                chunk_bin_idx_in_day[chunk_index] = int(bin_idx + 1)
                chunk_start_time_hours[chunk_index] = (
                    day_position * 24.0 + bin_idx * float(chunk_width_rounded)
                )
                chunk_center_time_hours[chunk_index] = (
                    chunk_start_time_hours[chunk_index] + 0.5 * float(chunk_width_rounded)
                )
                previous_state = state
                chunk_index += 1

    return {
        "N": len(participant_pid_values),
        "C": int(total_chunks),
        "treatment": [int(pid_to_arm[int(pid)]) for pid in participant_pid_values],
        "participant_pid_values": participant_pid_values,
        "day_raw_values": day_raw_values,
        "chunk_pid": chunk_pid.tolist(),
        "chunk_pid_value": chunk_pid_value.tolist(),
        "chunk_arm": chunk_arm.tolist(),
        "chunk_treatment": chunk_treatment.tolist(),
        "chunk_state": chunk_state.tolist(),
        "chunk_prev_state": chunk_prev_state.tolist(),
        "chunk_day_raw": chunk_day_raw.tolist(),
        "chunk_bin_idx_in_day": chunk_bin_idx_in_day.tolist(),
        "chunk_start_time_hours": chunk_start_time_hours.tolist(),
        "chunk_center_time_hours": chunk_center_time_hours.tolist(),
        "chunk_width_hours": chunk_width_hours_array.tolist(),
        "illness_duration_obs_hours": exact_day_matrices["illness_duration_obs_hours"],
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
    }


def build_exact_endpoint_timeseries_table(
    *,
    outputs_dir: Path | None = None,
    variant: str = "adjud",
    fixed_day_start: int = -1,
    fixed_day_end: int = 10,
    resolution_minutes: int = 60,
) -> pd.DataFrame:
    """Produce the long-format 60-minute rolling endpoint time series table.

    This is the table that gets written as endpoint_timeseries_60min_*.parquet
    by the regeneration CLI. It contains per-participant, per-timepoint
    exact fractions for all endpoint definitions.
    """
    if variant not in {"adjud", "non"}:
        raise ValueError(f"Unsupported stool variant '{variant}'")
    if resolution_minutes <= 0 or 60 % resolution_minutes != 0:
        raise ValueError("resolution_minutes must be a positive divisor of 60")

    outputs_path = resolve_outputs_dir(outputs_dir) if outputs_dir is not None else resolve_outputs_dir()
    dataset = load_shigactive_study_dataset(outputs_dir=outputs_path, variant=variant)
    participants = dataset.participants.copy().sort_values("pid", kind="stable")
    pid_to_sid = dict(
        zip(participants["pid"].astype(int), participants["itx_id"].astype(str))
    )

    (
        _pid_to_arm,
        pid_to_cohort,
        cohort_info,
        by_pid,
        fever_times,
        fever_100f_confirmation_times,
        fever_102f_confirmation_times,
        fever_39c_confirmation_times,
        cramping_flags,
        table2_flags,
        emesis_times,
    ) = _load_exact_endpoint_context(outputs_dir=outputs_path, variant=variant)

    pids = sorted(pid_to_sid)
    bin_width_hours = float(resolution_minutes) / 60.0
    bins_24h = int(24 / bin_width_hours)
    start_offset_hours = float((fixed_day_start - 2) * 24)
    end_offset_hours = float((fixed_day_end + 1 - 2) * 24)
    n_bins = int(np.ceil((end_offset_hours - start_offset_hours) / bin_width_hours))

    rows: list[dict[str, object]] = []
    for pid in pids:
        cohort = pid_to_cohort.get(pid)
        if cohort is None or cohort not in cohort_info:
            continue
        cohort_meta = cohort_info[cohort]
        challenge_dt = pd.Timestamp(cohort_meta.challenge_date).to_pydatetime()
        challenge_date_only = datetime.combine(challenge_dt.date(), datetime.min.time())
        events = sorted(by_pid.get(pid, []), key=lambda x: x[0])
        loose_times = [event_dt for event_dt, _weight, _dys in events]
        loose_weights = [float(weight) for _event_dt, weight, _dys in events]
        loose_prefix = [0.0]
        for weight in loose_weights:
            loose_prefix.append(loose_prefix[-1] + weight)
        dys_times = sorted([event_dt for event_dt, _weight, dys in events if dys == 1])
        start, end = _cohort_window(cohort_meta, fixed_day_start, fixed_day_end)
        records = _participant_exact_interval_records(
            pid=pid,
            cohort_meta=cohort_meta,
            start=start,
            end=end,
            loose_times=loose_times,
            loose_weights=loose_weights,
            loose_prefix=loose_prefix,
            dys_times=dys_times,
            fever_times=sorted(fever_times.get(pid, [])),
            fever_confirmed_100f_times=sorted(
                fever_100f_confirmation_times.get(pid, [])
            ),
            fever_confirmed_102f_times=sorted(
                fever_102f_confirmation_times.get(pid, [])
            ),
            fever_confirmed_39c_times=sorted(
                fever_39c_confirmation_times.get(pid, [])
            ),
            emesis_times=sorted(emesis_times.get(pid, [])),
            cramping_flags=cramping_flags,
            table2_flags=table2_flags,
        )
        if not records:
            continue
        record_index = 0
        for bin_index in range(n_bins):
            timestamp = challenge_date_only + timedelta(
                hours=start_offset_hours + (bin_index + 1) * bin_width_hours
            )
            center_timestamp = timestamp - timedelta(hours=0.5 * bin_width_hours)
            center_day = int(study_day_from_date(center_timestamp, challenge_dt))
            while (
                record_index + 1 < len(records)
                and records[record_index + 1]["left"] < timestamp
            ):
                record_index += 1
            record = records[record_index]
            rows.append(
                {
                    "pid": int(pid),
                    "sid": pid_to_sid[pid],
                    "cohort": cohort,
                    "timestamp": timestamp,
                    "study_day": int(study_day_from_date(timestamp, challenge_dt)),
                    "hour_in_day": int(timestamp.hour + 1),
                    "variant": variant,
                    "_cramping_center_day_flag": int(
                        cramping_flags.get((pid, center_day), 0)
                    ),
                    "_table2_center_day_flag": int(table2_flags.get((pid, center_day), 0)),
                    **{
                        column: record[column]
                        for column in ENDPOINT_TIMESERIES_KEEP_COLUMNS
                        if column not in {"pid", "sid", "cohort", "timestamp", "study_day", "hour_in_day", "variant"}
                    },
                }
            )

    table = pd.DataFrame(rows)
    table["cramping_day_overlap"] = (
        table.groupby("pid", sort=False)["_cramping_center_day_flag"]
        .rolling(window=bins_24h, min_periods=1)
        .max()
        .reset_index(level=0, drop=True)
        .astype(int)
    )
    table["table2_day_overlap"] = (
        table.groupby("pid", sort=False)["_table2_center_day_flag"]
        .rolling(window=bins_24h, min_periods=1)
        .max()
        .reset_index(level=0, drop=True)
        .astype(int)
    )
    for column in ENDPOINT_TIMESERIES_INTEGER_COLUMNS:
        table[column] = pd.to_numeric(table[column], errors="coerce").fillna(0).astype(int)
    state = evaluate_definitions(
        loose_count_24h=table["loose_count_24h"].to_numpy(dtype=int),
        loose_weight_24h=table["loose_weight_24h"].to_numpy(dtype=float),
        dysentery_count_24h=table["dysentery_count_24h"].to_numpy(dtype=int),
        fever_38c_24h=table["fever_38c_24h"].to_numpy(dtype=int),
        cramping_day_overlap=table["cramping_day_overlap"].to_numpy(dtype=int),
        table2_day_overlap=table["table2_day_overlap"].to_numpy(dtype=int),
        emesis_count_24h=table["emesis_count_24h"].to_numpy(dtype=int),
    )
    any_shigellosis = evaluate_any_shigellosis(
        loose_count_48h=table["loose_count_48h"].to_numpy(dtype=int),
        loose_weight_48h=table["loose_weight_48h"].to_numpy(dtype=float),
        max_single_loose_weight_48h=table["max_single_loose_weight_48h"].to_numpy(
            dtype=float
        ),
        fever_39c_confirmed_48h=table["fever_39c_confirmed_48h"].to_numpy(dtype=int),
        dysentery_present_48h=table["dysentery_present_48h"].to_numpy(dtype=int),
    ).astype(int)
    historical_cvd_any = evaluate_historical_cvd_any_shigellosis(
        loose_count_24h=table["loose_count_24h"].to_numpy(dtype=int),
        loose_weight_24h=table["loose_weight_24h"].to_numpy(dtype=float),
        max_single_loose_weight_24h=table["max_single_loose_weight_24h"].to_numpy(
            dtype=float
        ),
        dysentery_count_24h=table["dysentery_count_24h"].to_numpy(dtype=int),
        fever_100f_confirmed_24h=table["fever_100f_confirmed_24h"].to_numpy(dtype=int),
    ).astype(int)
    historical_cvd_severe = evaluate_historical_cvd_severe_shigellosis(
        loose_count_24h=table["loose_count_24h"].to_numpy(dtype=int),
        loose_weight_24h=table["loose_weight_24h"].to_numpy(dtype=float),
        max_single_loose_weight_24h=table["max_single_loose_weight_24h"].to_numpy(
            dtype=float
        ),
        dysentery_count_24h=table["dysentery_count_24h"].to_numpy(dtype=int),
        fever_102f_confirmed_24h=table["fever_102f_confirmed_24h"].to_numpy(dtype=int),
    ).astype(int)
    table["def1_strict"] = state.def1_strict.astype(int)
    table["def2_strict"] = state.def2_strict.astype(int)
    table["def3_strict"] = state.def3_strict.astype(int)
    table["def1_maclennan"] = state.def1_maclennan.astype(int)
    table["def2_maclennan"] = state.def2_maclennan.astype(int)
    table["def3_maclennan"] = state.def3_maclennan.astype(int)
    table["any3_strict"] = state.any3_strict.astype(int)
    table["any3_maclennan"] = state.any3_maclennan.astype(int)
    table["any_shigellosis"] = any_shigellosis
    table["appendix_e_diarrhea"] = table["def1_strict"]
    table["appendix_e_fever"] = table["def2_strict"]
    table["appendix_e_dysentery"] = table["def3_strict"]
    table["appendix_e_moderate_to_severe"] = table["any3_strict"]
    table["appendix_e_any"] = any_shigellosis
    table["historical_cvd_any_shigellosis"] = historical_cvd_any
    table["historical_cvd_severe_shigellosis"] = historical_cvd_severe
    table["hour_in_day"] = pd.to_numeric(
        table["hour_in_day"], errors="coerce"
    ).fillna(0).astype("int32")
    table = table.drop(columns=["_cramping_center_day_flag", "_table2_center_day_flag"])
    return table.loc[:, ENDPOINT_TIMESERIES_KEEP_COLUMNS].sort_values(
        ["pid", "timestamp"]
    ).reset_index(drop=True)


def summarize_arm(p: pd.DataFrame) -> pd.DataFrame:
    """Aggregate participant-level exact fractions to arm-level summaries.

    Returns a tidy table with seconds and percentages per definition
    and arm, suitable for publication tables and the regeneration output.
    """
    defs = ["def1", "def2", "def3", "any3"]
    rows: list[dict[str, object]] = []
    for arm, group in p.groupby("arm", sort=True):
        denom = float(group["denominator_seconds"].sum())
        for name in defs:
            strict_s = float(group[f"{name}_strict_seconds"].sum())
            mac_s = float(group[f"{name}_maclennan_seconds"].sum())
            rows.append(
                {
                    "arm": int(arm),
                    "definition": name,
                    "strict_seconds": strict_s,
                    "maclennan_seconds": mac_s,
                    "strict_pct": (strict_s / denom) if denom > 0 else 0.0,
                    "maclennan_pct": (mac_s / denom) if denom > 0 else 0.0,
                    "delta_pct_points": ((mac_s - strict_s) / denom * 100.0)
                    if denom > 0
                    else 0.0,
                }
            )
        any_shig_seconds = float(group["any_shigellosis_seconds"].sum())
        rows.append(
            {
                "arm": int(arm),
                "definition": "appendix_e_any",
                "strict_seconds": any_shig_seconds,
                "maclennan_seconds": any_shig_seconds,
                "strict_pct": (any_shig_seconds / denom) if denom > 0 else 0.0,
                "maclennan_pct": (any_shig_seconds / denom) if denom > 0 else 0.0,
                "delta_pct_points": 0.0,
            }
        )
        for name in [
            "historical_cvd_any_shigellosis",
            "historical_cvd_severe_shigellosis",
        ]:
            endpoint_seconds = float(group[f"{name}_seconds"].sum())
            rows.append(
                {
                    "arm": int(arm),
                    "definition": name,
                    "strict_seconds": endpoint_seconds,
                    "maclennan_seconds": endpoint_seconds,
                    "strict_pct": (endpoint_seconds / denom) if denom > 0 else 0.0,
                    "maclennan_pct": (endpoint_seconds / denom) if denom > 0 else 0.0,
                    "delta_pct_points": 0.0,
                }
            )
    return pd.DataFrame(rows)


def compare_with_grid_minute(
    participant_df: pd.DataFrame, grid_1min_path: Path
) -> pd.DataFrame:
    """Compare the exact fractions against a 1-minute grid reference table.

    Used in the regeneration CLI to print a small diagnostic table of
    absolute percentage point differences for quality control.
    """
    g = pd.read_csv(grid_1min_path)
    if "appendix_e_diarrhea" not in g.columns and "def1_strict" in g.columns:
        g = g.copy()
        g["appendix_e_diarrhea"] = g["def1_strict"]
    if "appendix_e_fever" not in g.columns and "def2_strict" in g.columns:
        g = g.copy()
        g["appendix_e_fever"] = g["def2_strict"]
    if "appendix_e_dysentery" not in g.columns and "def3_strict" in g.columns:
        g = g.copy()
        g["appendix_e_dysentery"] = g["def3_strict"]
    if "appendix_e_moderate_to_severe" not in g.columns and "any3_strict" in g.columns:
        g = g.copy()
        g["appendix_e_moderate_to_severe"] = g["any3_strict"]
    if "appendix_e_any" not in g.columns and "any_shigellosis" in g.columns:
        g = g.copy()
        g["appendix_e_any"] = g["any_shigellosis"]
    if "any_shigellosis" not in g.columns:
        g = g.copy()
        g["any_shigellosis"] = 0
    if "appendix_e_any" not in g.columns:
        g = g.copy()
        g["appendix_e_any"] = g["any_shigellosis"]
    for name in [
        "historical_cvd_any_shigellosis",
        "historical_cvd_severe_shigellosis",
    ]:
        if name not in g.columns:
            g = g.copy()
            g[name] = 0
    per_pid = (
        g.groupby("participant_id", as_index=False)
        .agg(
            def1_strict_pct=("def1_strict", "mean"),
            def2_strict_pct=("def2_strict", "mean"),
            def3_strict_pct=("def3_strict", "mean"),
            any3_strict_pct=("any3_strict", "mean"),
            def1_maclennan_pct=("def1_maclennan", "mean"),
            def2_maclennan_pct=("def2_maclennan", "mean"),
            def3_maclennan_pct=("def3_maclennan", "mean"),
            any3_maclennan_pct=("any3_maclennan", "mean"),
            any_shigellosis_pct=("any_shigellosis", "mean"),
            appendix_e_diarrhea_pct=("appendix_e_diarrhea", "mean"),
            appendix_e_fever_pct=("appendix_e_fever", "mean"),
            appendix_e_dysentery_pct=("appendix_e_dysentery", "mean"),
            appendix_e_moderate_to_severe_pct=("appendix_e_moderate_to_severe", "mean"),
            appendix_e_any_pct=("appendix_e_any", "mean"),
            historical_cvd_any_shigellosis_pct=(
                "historical_cvd_any_shigellosis",
                "mean",
            ),
            historical_cvd_severe_shigellosis_pct=(
                "historical_cvd_severe_shigellosis",
                "mean",
            ),
        )
        .copy()
    )

    keep_cols = [
        "participant_id",
        "def1_strict_pct",
        "def2_strict_pct",
        "def3_strict_pct",
        "any3_strict_pct",
        "def1_maclennan_pct",
        "def2_maclennan_pct",
        "def3_maclennan_pct",
        "any3_maclennan_pct",
        "any_shigellosis_pct",
        "appendix_e_diarrhea_pct",
        "appendix_e_fever_pct",
        "appendix_e_dysentery_pct",
        "appendix_e_moderate_to_severe_pct",
        "appendix_e_any_pct",
        "historical_cvd_any_shigellosis_pct",
        "historical_cvd_severe_shigellosis_pct",
    ]
    e = exact_participant.loc[:, keep_cols].copy()
    merged = e.merge(per_pid, on="participant_id", suffixes=("_exact", "_grid1min"))

    records: list[dict[str, object]] = []
    for family in ["strict", "maclennan"]:
        for definition in ["def1", "def2", "def3", "any3"]:
            left = f"{definition}_{family}_pct_exact"
            right = f"{definition}_{family}_pct_grid1min"
            abs_diff = (merged[left] - merged[right]).abs()
            records.append(
                {
                    "definition": definition,
                    "family": family,
                    "mean_abs_diff_pct_points": float(abs_diff.mean() * 100.0),
                    "max_abs_diff_pct_points": float(abs_diff.max() * 100.0),
                }
            )
    abs_diff_shig = (
        merged["any_shigellosis_pct_exact"] - merged["any_shigellosis_pct_grid1min"]
    ).abs()
    records.append(
        {
            "definition": "appendix_e_any",
            "family": "derived",
            "mean_abs_diff_pct_points": float(abs_diff_shig.mean() * 100.0),
            "max_abs_diff_pct_points": float(abs_diff_shig.max() * 100.0),
        }
    )
    for name in [
        "historical_cvd_any_shigellosis",
        "historical_cvd_severe_shigellosis",
    ]:
        abs_diff_hist = (
            merged[f"{name}_pct_exact"] - merged[f"{name}_pct_grid1min"]
        ).abs()
        records.append(
            {
                "definition": name,
                "family": "derived",
                "mean_abs_diff_pct_points": float(abs_diff_hist.mean() * 100.0),
                "max_abs_diff_pct_points": float(abs_diff_hist.max() * 100.0),
            }
        )
    return pd.DataFrame(records)


def main() -> None:
    """Standalone entry point for regenerating the exact endpoint time-fraction tables.

    Resolves outputs via the central resolver, loads the cleaned study
    dataset, builds the exact matrices/tables, applies variant suffixes,
    and writes the participant and arm CSV artifacts (and optionally
    compares against a 1-min grid reference).
    """
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--outputs-dir",
        type=Path,
        default=None,
        help="Workflow outputs directory. Defaults to ./outputs relative to the current working directory.",
    )
    parser.add_argument("--day-start", type=int, default=-1)
    parser.add_argument("--day-end", type=int, default=10)
    parser.add_argument(
        "--variant", type=str, default="adjud", choices=["adjud", "non"]
    )
    parser.add_argument(
        "--participant-output",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--arm-output",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--grid-1min-path",
        type=Path,
        default=None,
    )
    args = parser.parse_args()

    args.outputs_dir = resolve_outputs_dir(args.outputs_dir)

    if args.participant_output is None:
        args.participant_output = (
            args.outputs_dir / f"endpoint_time_fraction_participant_{args.variant}.csv"
        )
    if args.arm_output is None:
        args.arm_output = (
            args.outputs_dir / f"endpoint_time_fraction_arm_{args.variant}.csv"
        )
    if args.grid_1min_path is None:
        args.grid_1min_path = (
            args.outputs_dir / "endpoint_rolling_timeseries_1min.csv"
        )

    dataset = load_shigactive_study_dataset(
        outputs_dir=args.outputs_dir,
        variant=args.variant,
    )
    participants = dataset.participants.copy().sort_values(["treatment", "pid"], kind="stable")
    pid_to_sid = dict(zip(participants["pid"].astype(int), participants["itx_id"].astype(str)))
    pid_to_arm = dict(zip(participants["pid"].astype(int), participants["treatment"].astype(int)))

    cohort_info = _build_cohort_info_from_dataset(dataset)
    participant_cohort = dataset.participant_cohort.copy()
    participant_cohort["pid"] = pd.to_numeric(participant_cohort["pid"], errors="coerce")
    participant_cohort = participant_cohort.dropna(subset=["pid", "cohort"]).copy()
    participant_cohort["pid"] = participant_cohort["pid"].astype(int)
    participant_cohort["cohort"] = participant_cohort["cohort"].astype(str).str.strip()
    pid_to_cohort = dict(zip(participant_cohort["pid"], participant_cohort["cohort"]))

    stool_df = dataset.stool_events.copy()
    stool_df["dt"] = pd.to_datetime(stool_df.get("dt"), errors="coerce")
    stool_df = stool_df.dropna(subset=["dt", "pid"]).copy()

    temperature_measurements = _load_temperature_measurements_from_dataset(
        args.outputs_dir,
        args.variant,
    )
    fever_times = _load_fever_times_from_measurements(
        temperature_measurements,
        threshold_f=FEVER_THRESHOLD_F,
    )
    fever_100f_confirmation_times = _load_confirmed_fever_times_from_measurements(
        temperature_measurements,
        threshold_f=HISTORICAL_CVD_FEVER_THRESHOLD_F,
        min_gap_minutes=HISTORICAL_CVD_FEVER_MIN_GAP_MINUTES,
    )
    fever_102f_confirmation_times = _load_confirmed_fever_times_from_measurements(
        temperature_measurements,
        threshold_f=HISTORICAL_CVD_SEVERE_FEVER_THRESHOLD_F,
        min_gap_minutes=HISTORICAL_CVD_FEVER_MIN_GAP_MINUTES,
    )
    fever_39c_confirmation_times = _load_confirmed_fever_times_from_measurements(
        temperature_measurements,
        threshold_f=FEVER_HIGH_THRESHOLD_F,
        min_gap_minutes=FEVER_CONFIRM_MIN_GAP_MINUTES,
    )
    cramping_flags, table2_flags = _load_ae_day_flags_from_dataset(
        outputs_dir=args.outputs_dir,
    )
    emesis_times = _load_emesis_times_from_dataset(args.outputs_dir)

    by_pid: dict[int, list[tuple[datetime, float, int]]] = {}
    for row in stool_df.itertuples(index=False):
        by_pid.setdefault(int(row.pid), []).append(
            (
                getattr(row, "dt").to_pydatetime(),
                float(getattr(row, "weight", 0.0) or 0.0),
                int(getattr(row, "dysentery", 0) or 0),
            )
        )

    rows: list[dict[str, object]] = []
    for pid, sid in sorted(pid_to_sid.items()):
        cohort = pid_to_cohort.get(pid)
        if cohort is None or cohort not in cohort_info:
            continue
        events = sorted(by_pid.get(pid, []), key=lambda event: event[0])
        loose_times = [event_dt for event_dt, _weight, _dys in events]
        loose_weights = [float(weight) for _event_dt, weight, _dys in events]
        loose_prefix = [0.0]
        for weight in loose_weights:
            loose_prefix.append(loose_prefix[-1] + weight)
        dys_times = sorted([event_dt for event_dt, _weight, dys in events if dys == 1])
        fever = sorted(fever_times.get(pid, []))
        fever_confirmed_100f = sorted(fever_100f_confirmation_times.get(pid, []))
        fever_confirmed_102f = sorted(fever_102f_confirmation_times.get(pid, []))
        fever_confirmed_39c = sorted(fever_39c_confirmation_times.get(pid, []))
        emesis = sorted(emesis_times.get(pid, []))

        result = _participant_exact_seconds(
            pid=pid,
            sid=sid,
            cohort=cohort,
            cohort_meta=cohort_info[cohort],
            day_start=args.day_start,
            day_end=args.day_end,
            loose_times=loose_times,
            loose_weights=loose_weights,
            loose_prefix=loose_prefix,
            dys_times=dys_times,
            fever_times=fever,
            fever_confirmed_100f_times=fever_confirmed_100f,
            fever_confirmed_102f_times=fever_confirmed_102f,
            fever_confirmed_39c_times=fever_confirmed_39c,
            emesis_times=emesis,
            cramping_flags=cramping_flags,
            table2_flags=table2_flags,
        )
        result["arm"] = int(pid_to_arm.get(pid, 0))
        rows.append(result)

    participant_df = pd.DataFrame(rows)
    arm_df = summarize_arm(participant_df)

    args.participant_output.parent.mkdir(parents=True, exist_ok=True)
    participant_df.to_csv(args.participant_output, index=False)
    arm_df.to_csv(args.arm_output, index=False)

    print(f"Wrote participant fractions: {args.participant_output}")
    print(f"Wrote arm summary: {args.arm_output}")

    print("\nArm-level pooled-time percentages")
    print(arm_df.to_string(index=False))

    if args.grid_1min_path.exists():
        comp = compare_with_grid_minute(participant_df, args.grid_1min_path)
        print("\nExact vs 1min-grid percentage differences (participant-level)")
        print(comp.to_string(index=False))


if __name__ == "__main__":
    main()
