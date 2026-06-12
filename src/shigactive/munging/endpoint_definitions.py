from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from datetime import datetime
from datetime import timedelta
import numpy as np


WINDOW_HOURS = 24
ANY_SHIGELLOSIS_WINDOW_HOURS = 48
ANY_SHIGELLOSIS_DIARRHEA_COUNT_THRESHOLD = 2
ANY_SHIGELLOSIS_DIARRHEA_WEIGHT_THRESHOLD_ML = 200.0
ANY_SHIGELLOSIS_SINGLE_STOOL_THRESHOLD_ML = 300.0
HISTORICAL_CVD_WINDOW_HOURS = 24
HISTORICAL_CVD_FEVER_THRESHOLD_F = 100.0
HISTORICAL_CVD_SEVERE_FEVER_THRESHOLD_F = 102.0
HISTORICAL_CVD_FEVER_MIN_GAP_MINUTES = 5
HISTORICAL_CVD_DIARRHEA_COUNT_THRESHOLD = 2
HISTORICAL_CVD_DIARRHEA_WEIGHT_THRESHOLD_ML = 200.0
HISTORICAL_CVD_SINGLE_STOOL_THRESHOLD_ML = 300.0
HISTORICAL_CVD_SEVERE_LOOSE_COUNT_THRESHOLD = 10
SEVERE_LOOSE_COUNT_THRESHOLD = 6
SEVERE_WEIGHT_THRESHOLD_ML = 800.0
MODERATE_WEIGHT_MIN_ML = 400.0
MODERATE_WEIGHT_MAX_ML = 800.0
DYSENTERY_COUNT_THRESHOLD = 2
EMESIS_EPISODES_THRESHOLD = 2


@dataclass(frozen=True)
class RollingState:
    loose_count_24h: np.ndarray
    loose_weight_24h: np.ndarray
    dysentery_count_24h: np.ndarray
    fever_38c_24h: np.ndarray
    cramping_day_overlap: np.ndarray
    table2_day_overlap: np.ndarray
    emesis_count_24h: np.ndarray
    def1_strict: np.ndarray
    def2_strict: np.ndarray
    def3_strict: np.ndarray
    def1_maclennan: np.ndarray
    def2_maclennan: np.ndarray
    def3_maclennan: np.ndarray
    any3_strict: np.ndarray
    any3_maclennan: np.ndarray


def count_in_rolling_window(times: list[datetime], t: datetime) -> int:
    return count_in_window(times, t, window_hours=WINDOW_HOURS)


def count_in_window(times: list[datetime], t: datetime, *, window_hours: int) -> int:
    left = bisect_right(times, t - timedelta(hours=window_hours))
    right = bisect_right(times, t)
    return int(right - left)


def sum_in_rolling_window(
    times: list[datetime],
    prefix_sums: list[float],
    t: datetime,
) -> float:
    return sum_in_window(
        times,
        prefix_sums,
        t,
        window_hours=WINDOW_HOURS,
    )


def sum_in_window(
    times: list[datetime],
    prefix_sums: list[float],
    t: datetime,
    *,
    window_hours: int,
) -> float:
    left = bisect_right(times, t - timedelta(hours=window_hours))
    right = bisect_right(times, t)
    return float(prefix_sums[right] - prefix_sums[left])


def max_in_window(
    times: list[datetime],
    values: list[float],
    t: datetime,
    *,
    window_hours: int,
) -> float:
    left = bisect_right(times, t - timedelta(hours=window_hours))
    right = bisect_right(times, t)
    if right <= left:
        return 0.0
    return float(max(values[left:right]))


def study_day_from_date(date: datetime, challenge_date: datetime) -> int:
    return int((date.date() - challenge_date.date()).days + 2)


def evaluate_definitions(
    *,
    loose_count_24h: np.ndarray,
    loose_weight_24h: np.ndarray,
    dysentery_count_24h: np.ndarray,
    fever_38c_24h: np.ndarray,
    cramping_day_overlap: np.ndarray,
    table2_day_overlap: np.ndarray,
    emesis_count_24h: np.ndarray,
) -> RollingState:
    qualifier_strict = (fever_38c_24h > 0) | (cramping_day_overlap > 0)
    qualifier_maclennan = (
        (fever_38c_24h > 0)
        | (table2_day_overlap > 0)
        | (emesis_count_24h >= EMESIS_EPISODES_THRESHOLD)
    )

    def1 = (loose_count_24h >= SEVERE_LOOSE_COUNT_THRESHOLD) | (
        loose_weight_24h > SEVERE_WEIGHT_THRESHOLD_ML
    )
    def2_base = ((loose_count_24h == 4) | (loose_count_24h == 5)) | (
        (loose_weight_24h >= MODERATE_WEIGHT_MIN_ML)
        & (loose_weight_24h <= MODERATE_WEIGHT_MAX_ML)
    )
    def3_base = dysentery_count_24h >= DYSENTERY_COUNT_THRESHOLD

    def1_strict = def1
    def2_strict = def2_base & qualifier_strict
    def3_strict = def3_base & qualifier_strict

    def1_maclennan = def1
    def2_maclennan = def2_base & qualifier_maclennan
    def3_maclennan = def3_base & qualifier_maclennan

    return RollingState(
        loose_count_24h=loose_count_24h,
        loose_weight_24h=loose_weight_24h,
        dysentery_count_24h=dysentery_count_24h,
        fever_38c_24h=fever_38c_24h,
        cramping_day_overlap=cramping_day_overlap,
        table2_day_overlap=table2_day_overlap,
        emesis_count_24h=emesis_count_24h,
        def1_strict=def1_strict,
        def2_strict=def2_strict,
        def3_strict=def3_strict,
        def1_maclennan=def1_maclennan,
        def2_maclennan=def2_maclennan,
        def3_maclennan=def3_maclennan,
        any3_strict=(def1_strict | def2_strict | def3_strict),
        any3_maclennan=(def1_maclennan | def2_maclennan | def3_maclennan),
    )


def evaluate_any_shigellosis(
    *,
    loose_count_48h: np.ndarray,
    loose_weight_48h: np.ndarray,
    max_single_loose_weight_48h: np.ndarray,
    fever_39c_confirmed_48h: np.ndarray,
    dysentery_present_48h: np.ndarray,
) -> np.ndarray:
    diarrhea_present = (loose_count_48h >= ANY_SHIGELLOSIS_DIARRHEA_COUNT_THRESHOLD) & (
        loose_weight_48h >= ANY_SHIGELLOSIS_DIARRHEA_WEIGHT_THRESHOLD_ML
    )

    return (
        diarrhea_present
        | (max_single_loose_weight_48h >= ANY_SHIGELLOSIS_SINGLE_STOOL_THRESHOLD_ML)
        | (fever_39c_confirmed_48h > 0)
        | (dysentery_present_48h > 0)
    )


def evaluate_historical_cvd_any_shigellosis(
    *,
    loose_count_24h: np.ndarray,
    loose_weight_24h: np.ndarray,
    max_single_loose_weight_24h: np.ndarray,
    dysentery_count_24h: np.ndarray,
    fever_100f_confirmed_24h: np.ndarray,
) -> np.ndarray:
    diarrhea_present = (
        (loose_count_24h >= HISTORICAL_CVD_DIARRHEA_COUNT_THRESHOLD)
        & (loose_weight_24h >= HISTORICAL_CVD_DIARRHEA_WEIGHT_THRESHOLD_ML)
    ) | (max_single_loose_weight_24h > HISTORICAL_CVD_SINGLE_STOOL_THRESHOLD_ML)
    return (
        diarrhea_present
        | (dysentery_count_24h > 0)
        | (fever_100f_confirmed_24h > 0)
    )


def evaluate_historical_cvd_severe_shigellosis(
    *,
    loose_count_24h: np.ndarray,
    loose_weight_24h: np.ndarray,
    max_single_loose_weight_24h: np.ndarray,
    dysentery_count_24h: np.ndarray,
    fever_102f_confirmed_24h: np.ndarray,
) -> np.ndarray:
    diarrhea_present = (
        (loose_count_24h >= HISTORICAL_CVD_DIARRHEA_COUNT_THRESHOLD)
        & (loose_weight_24h >= HISTORICAL_CVD_DIARRHEA_WEIGHT_THRESHOLD_ML)
    ) | (max_single_loose_weight_24h > HISTORICAL_CVD_SINGLE_STOOL_THRESHOLD_ML)
    return (
        diarrhea_present
        & (dysentery_count_24h > 0)
        & (fever_102f_confirmed_24h > 0)
        & (loose_count_24h >= HISTORICAL_CVD_SEVERE_LOOSE_COUNT_THRESHOLD)
    )
