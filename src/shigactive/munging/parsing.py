"""Minimal parsing helpers used by the reduced parquet-based workflow."""

from __future__ import annotations

from datetime import datetime, time as time_cls
from typing import Any

import pandas as pd


def normalize_sid(value: object) -> str | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value).strip()
    if not text:
        return None
    text = text.replace("ITX-", "").replace("itx-", "")
    if text.endswith(".0") and text.replace(".0", "").isdigit():
        text = text[:-2]
    if text.isdigit():
        return str(int(text))
    return text


def parse_dt(value: Any) -> datetime | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if isinstance(value, datetime):
        return value
    if isinstance(value, time_cls):
        return datetime.combine(datetime(1970, 1, 1).date(), value)
    dt = pd.to_datetime(value, errors="coerce")
    if pd.isna(dt):
        return None
    return dt.to_pydatetime()
