from __future__ import annotations

from datetime import date, datetime
from typing import Iterable, Mapping

import pandas as pd

from shigactive.munging.endpoint_definitions import study_day_from_date


def study_day_and_fractional_time(
    event_dt: datetime,
    challenge_dt: datetime,
) -> tuple[int, float]:
    study_day = int(study_day_from_date(event_dt, challenge_dt))
    day_start = datetime.combine(event_dt.date(), datetime.min.time())
    frac = (event_dt - day_start).total_seconds() / 86400.0
    return study_day, float(study_day + frac)


def build_study_calendar_table(
    challenge_date_by_cohort: Mapping[str, datetime],
    *,
    observed_start_date: date,
    observed_end_date: date,
) -> pd.DataFrame:
    if observed_end_date < observed_start_date:
        raise ValueError("observed_end_date must be on/after observed_start_date")

    rows: list[dict[str, object]] = []
    all_dates = pd.date_range(
        start=pd.Timestamp(observed_start_date),
        end=pd.Timestamp(observed_end_date),
        freq="D",
    )
    for cohort, challenge_dt in sorted(challenge_date_by_cohort.items()):
        challenge_py = pd.Timestamp(challenge_dt).to_pydatetime()
        for calendar_day in all_dates:
            day_dt = datetime.combine(calendar_day.date(), datetime.min.time())
            rows.append(
                {
                    "cohort": str(cohort),
                    "calendar_date": calendar_day.date(),
                    "study_day": int(study_day_from_date(day_dt, challenge_py)),
                }
            )

    return pd.DataFrame(rows, columns=["cohort", "calendar_date", "study_day"])


def observed_date_bounds_from_tables(
    tables: Mapping[str, pd.DataFrame],
    *,
    extra_datetimes: Iterable[datetime] | None = None,
) -> tuple[date, date] | None:
    date_values: list[date] = []

    for df in tables.values():
        if df.empty:
            continue
        for col in df.columns:
            col_lower = str(col).lower()
            if (
                "date" not in col_lower
                and "dt" not in col_lower
                and "timestamp" not in col_lower
            ):
                continue
            values = pd.to_datetime(df[col], errors="coerce")
            values = values.dropna()
            if values.empty:
                continue
            date_values.extend(values.dt.date.tolist())

    if extra_datetimes is not None:
        for value in extra_datetimes:
            ts = pd.to_datetime(value, errors="coerce")
            if pd.isna(ts):
                continue
            date_values.append(ts.date())

    if not date_values:
        return None

    return min(date_values), max(date_values)
