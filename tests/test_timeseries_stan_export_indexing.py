from __future__ import annotations

from datetime import datetime

import pandas as pd

from shigactive.analysis.timeseries_glm import TimeseriesGlmModel
from shigactive.study.dataset import ShigActiveStudyDataset
from shigactive.study.settings import TimeseriesGlmSettings


def _build_dataset() -> ShigActiveStudyDataset:
    participants = pd.DataFrame(
        {
            "pid": [20, 10, 30, 40],
            "treatment": [1, 0, 1, 0],
        }
    )

    day_raw_values = [-1, 1, 2]
    stool_daily = pd.DataFrame(
        {
            "pid": [pid for pid in [20, 10, 30, 40] for _ in day_raw_values],
            "day_raw": day_raw_values * 4,
            "loose_count": [0, 0, 1] * 4,
            "total_weight_ml": [0.0, 0.0, 150.0] * 4,
        }
    )

    stool_events = pd.DataFrame(
        {
            "pid": [20],
            "day_raw": [2],
            "grade": [3],
            "dysentery": [0],
            "weight": [100.0],
        }
    )

    cfu_samples = pd.DataFrame(
        {
            "sample_index": [1, 2, 3, 4],
            "pid": [20, 10, 30, 40],
            "day": [2, 2, 2, 2],
            "direct": [0, 0, 1, 1],
            "enrichment": [1, 0, 1, 0],
        }
    )
    cfu_colony_counts = pd.DataFrame(
        {
            "sample_index": [1, 2, 3, 4],
            "agar_type": ["SS", "SS", "SS", "SS"],
            "dilution": [1.0, 1.0, 1.0, 1.0],
            "count": [5, 0, 2, 1],
        }
    )

    endpoint_dataframe = pd.DataFrame(
        columns=[
            "pid",
            "study_day",
            "hour_in_day",
            "appendix_e_moderate_to_severe",
            "appendix_e_any",
        ]
    )

    return ShigActiveStudyDataset(
        participants=participants,
        stool_daily=stool_daily,
        stool_events=stool_events,
        cfu_samples=cfu_samples,
        cfu_colony_counts=cfu_colony_counts,
        abx=pd.DataFrame(),
        participant_cohort=pd.DataFrame(),
        study_calendar=pd.DataFrame(),
        endpoint_dataframe=endpoint_dataframe,
        variant="adjud",
    )


def test_timeseries_export_blocks_participants_and_contiguous_indexes(monkeypatch):
    dataset = _build_dataset()
    monkeypatch.setattr(
        "shigactive.analysis.timeseries_glm.model.load_shigactive_study_dataset",
        lambda **kwargs: dataset,
    )

    data = TimeseriesGlmModel().build_data(
        outputs_dir=None,
        variant="adjud",
        model_settings=TimeseriesGlmSettings(),
    )

    assert data["N"] == 4
    assert data["treatment"] == [0, 0, 1, 1]
    assert data["N_control"] == 2
    assert data["N_treatment"] == 2
    assert data["control_pid_index"] == [1, 2]
    assert data["treatment_pid_index"] == [3, 4]
    assert all(1 <= pid <= data["N"] for pid in data["stool_day_pid"])
    assert all(1 <= pid <= data["N"] for pid in data["stool_event_pid"])
    assert all(1 <= pid <= data["N"] for pid in data["weight_obs_pid"])
    assert all(1 <= pid <= data["N"] for pid in data["cfu_sample_pid"])
    assert all(1 <= pid <= data["N"] for pid in data["sev_chunk_pid"])
    assert all(1 <= pid <= data["N"] for pid in data["any_chunk_pid"])
    assert all(
        arm == data["treatment"][pid - 1] + 1
        for pid, arm in zip(data["sev_chunk_pid"], data["sev_chunk_arm"], strict=False)
    )


def test_timeseries_export_severity_indices_follow_blocked_stan_ids(monkeypatch):
    dataset = _build_dataset()
    monkeypatch.setattr(
        "shigactive.analysis.timeseries_glm.model.load_shigactive_study_dataset",
        lambda **kwargs: dataset,
    )

    data = TimeseriesGlmModel().build_data(
        outputs_dir=None,
        variant="adjud",
        model_settings=TimeseriesGlmSettings(),
    )

    assert data["D"] == 3
    assert data["day_raw_values"] == [-1, 1, 2]
    assert data["stool_day_pid"] == [1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4]

    expected_stool_day_severity_index: list[int] = []
    for stan_pid in [1, 2, 3, 4]:
        expected_stool_day_severity_index.extend([1, 1, 1 + stan_pid])
    assert data["stool_day_severity_index"] == expected_stool_day_severity_index

    # Raw pid 20 maps to stan pid 3 under blocked ordering.
    assert data["stool_event_pid"] == [3]
    assert data["stool_severity_index"] == [4]


def test_timeseries_export_accepts_temperature_measurements(monkeypatch):
    dataset = _build_dataset()
    vitals_temperature_measurements = pd.DataFrame(
        {
            "pid": [10, 10, 20, 20, 20],
            "day_raw": [1, 1, 2, 2, -1],
            "measurement_dt": [
                datetime(2024, 1, 1, 7, 0),
                datetime(2024, 1, 1, 9, 0),
                datetime(2024, 1, 1, 8, 0),
                datetime(2024, 1, 1, 8, 10),
                datetime(2023, 12, 31, 9, 0),
            ],
            "temperature_f": [99.1, 100.2, 102.3, 102.7, 98.9],
        }
    )

    monkeypatch.setattr(
        "shigactive.analysis.timeseries_glm.model.load_shigactive_study_dataset",
        lambda **kwargs: dataset,
    )

    data = TimeseriesGlmModel().build_data(
        outputs_dir=None,
        variant="adjud",
        model_settings=TimeseriesGlmSettings(),
    )

    assert data["average_human_temp_f"] == 98.6
