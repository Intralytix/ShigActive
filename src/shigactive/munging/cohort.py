"""Cohort date helpers used by endpoint reconstruction."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta


@dataclass(frozen=True)
class CohortInfo:
    challenge_date: datetime
    sids: set[str]


def study_day_start_datetime(day: int, cohort_info: CohortInfo) -> datetime:
    """Calculate the canonical start datetime (00:00:00) for a study day."""
    delta_days = int(day - 2)
    return datetime.combine(
        cohort_info.challenge_date.date() + timedelta(days=delta_days),
        datetime.min.time(),
    )
