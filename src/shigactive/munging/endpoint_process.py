from __future__ import annotations

import pandas as pd


ENDPOINT_DEFINITION_ALIASES: dict[str, str] = {
    "def1_strict": "appendix_e_diarrhea",
    "def2_strict": "appendix_e_fever",
    "def3_strict": "appendix_e_dysentery",
    "any3_strict": "appendix_e_moderate_to_severe",
    "any_shigellosis": "appendix_e_any",
}


def normalize_endpoint_definition(endpoint_definition: str) -> str:
    return ENDPOINT_DEFINITION_ALIASES.get(endpoint_definition, endpoint_definition)


def resolve_endpoint_column(
    endpoint_dataframe: pd.DataFrame,
    endpoint_definition: str,
) -> str:
    normalized = normalize_endpoint_definition(endpoint_definition)
    if normalized == "appendix_e_any":
        for fallback in ["appendix_e_any", "any_shigellosis", "any3_strict"]:
            if fallback in endpoint_dataframe.columns:
                return fallback
    if normalized == "appendix_e_moderate_to_severe":
        for fallback in ["appendix_e_moderate_to_severe", "any3_strict"]:
            if fallback in endpoint_dataframe.columns:
                return fallback
    if normalized in endpoint_dataframe.columns:
        return normalized
    for legacy, canonical in ENDPOINT_DEFINITION_ALIASES.items():
        if normalized == canonical and legacy in endpoint_dataframe.columns:
            return legacy
    return normalized


def allocate_interval_day_bounds(
    *,
    interval_start: float,
    interval_end: float,
    n_days: int,
    offset_hours: float = 0.0,
) -> tuple[list[float], list[float]]:
    start_by_day = [0.0] * n_days
    end_by_day = [0.0] * n_days
    for day_index in range(n_days):
        day_start = float(day_index * 24)
        day_end = float((day_index + 1) * 24)
        overlap_start = max(interval_start, day_start)
        overlap_end = min(interval_end, day_end)
        if overlap_end <= overlap_start:
            continue
        start_by_day[day_index] = overlap_start - offset_hours
        end_by_day[day_index] = overlap_end - offset_hours
    return start_by_day, end_by_day
