from __future__ import annotations

import pandas as pd

from shigactive.analysis.aggregate_glm import AggregateGlmModel


def test_aggregate_glm_data_remaps_noncontiguous_participant_ids(monkeypatch):
    participants = pd.DataFrame({"pid": [10, 20], "treatment": [0, 1]})
    stool_events = pd.DataFrame(
        {
            "pid": [20, 10, 20],
            "day": [1, 1, 2],
            "grade": [3, 4, 5],
            "weight": [100.0, 120.0, 140.0],
            "dysentery": [0, 1, 0],
        }
    )
    cfu_samples = pd.DataFrame(
        {
            "sample_index": [100, 200],
            "pid": [20, 10],
            "day": [1, 1],
            "direct": [1, 0],
            "enrichment": [1, 0],
        }
    )
    cfu_counts = pd.DataFrame(
        {
            "sample_index": [100, 200],
            "plate_sample_local": [1, 2],
            "count": [5, 6],
            "dilution": [1.5, 2.5],
            "agar_type": ["SS", "MAC"],
        }
    )
    endpoint = pd.DataFrame(
        {
            "pid": [20, 20, 10, 10],
            "study_day": [1, 2, 1, 2],
            "hour_in_day": [1, 1, 1, 1],
            "any3_maclennan": [1, 0, 0, 0],
        }
    )

    monkeypatch.setattr(
        "shigactive.analysis.aggregate_glm.model.load_table",
        lambda name, outputs_dir: participants.copy() if name == "participants" else None,
    )
    monkeypatch.setattr(
        "shigactive.analysis.aggregate_glm.model.load_stool_table",
        lambda *args, **kwargs: stool_events.copy(),
    )
    monkeypatch.setattr(
        "shigactive.analysis.aggregate_glm.model.prepare_cfu_measurement_tables",
        lambda **kwargs: (cfu_samples.copy(), cfu_counts.copy(), pd.Series([1.0, 2.0])),
    )
    monkeypatch.setattr(
        "shigactive.analysis.aggregate_glm.model.load_endpoint_timeseries_table",
        lambda **kwargs: endpoint.copy(),
    )

    data = AggregateGlmModel().build_data(outputs_dir=None, variant="adjud")

    assert data["pid"] == [2, 1, 2]
    assert data["stool_loose_count"] == [1, 2]
    assert data["cfu_sample_pid"] == [2, 1]
    assert data["onset_pid"] == [2]
    assert data["offset_pid"] == [2]
    assert data["never_on_pid"] == [1]
    assert data["dilution_factor"] == [1.5, 2.5]
    assert data["compute_gq"] == 1
    assert all(1 <= pid <= data["N"] for pid in data["pid"])
    assert all(1 <= pid <= data["N"] for pid in data["cfu_sample_pid"])


def test_aggregate_glm_data_uses_current_weight_prior_key(monkeypatch):
    participants = pd.DataFrame({"pid": [1], "treatment": [0]})
    stool_events = pd.DataFrame(
        {
            "pid": [1],
            "day": [1],
            "grade": [3],
            "weight": [100.0],
            "dysentery": [0],
        }
    )
    cfu_samples = pd.DataFrame(
        {
            "sample_index": [1],
            "pid": [1],
            "day": [1],
            "direct": [0],
            "enrichment": [0],
        }
    )
    cfu_counts = pd.DataFrame(
        {
            "sample_index": [1],
            "plate_sample_local": [1],
            "count": [1],
            "dilution": [1.0],
            "agar_type": ["SS"],
        }
    )
    endpoint = pd.DataFrame(
        {
            "pid": [1],
            "study_day": [1],
            "hour_in_day": [1],
            "any3_maclennan": [0],
        }
    )

    monkeypatch.setattr(
        "shigactive.analysis.aggregate_glm.model.load_table",
        lambda name, outputs_dir: participants.copy() if name == "participants" else None,
    )
    monkeypatch.setattr(
        "shigactive.analysis.aggregate_glm.model.load_stool_table",
        lambda *args, **kwargs: stool_events.copy(),
    )
    monkeypatch.setattr(
        "shigactive.analysis.aggregate_glm.model.prepare_cfu_measurement_tables",
        lambda **kwargs: (cfu_samples.copy(), cfu_counts.copy(), pd.Series([1.0])),
    )
    monkeypatch.setattr(
        "shigactive.analysis.aggregate_glm.model.load_endpoint_timeseries_table",
        lambda **kwargs: endpoint.copy(),
    )

    data = AggregateGlmModel().build_data(
        outputs_dir=None,
        variant="adjud",
        prior_overrides={"prior_w_sigma_rate": 0.75}
    )

    assert data["prior_w_sigma_rate"] == 0.75
    assert "prior_w_shape_rate" not in data


def test_aggregate_glm_data_recomputes_dilution_after_filtering_samples(monkeypatch):
    participants = pd.DataFrame({"pid": [1], "treatment": [0]})
    stool_events = pd.DataFrame(
        {"pid": [1], "day": [1], "grade": [3], "weight": [100.0], "dysentery": [0]}
    )
    cfu_samples = pd.DataFrame(
        {
            "sample_index": [1, 2],
            "pid": [1, 1],
            "day": [1, 20],
            "direct": [0, 0],
            "enrichment": [0, 0],
        }
    )
    cfu_counts = pd.DataFrame(
        {
            "sample_index": [1, 2],
            "count": [1, 2],
            "dilution": [10.0, 20.0],
            "agar_type": ["SS", "MAC"],
        }
    )
    endpoint = pd.DataFrame(
        {"pid": [1], "study_day": [1], "hour_in_day": [1], "any3_maclennan": [0]}
    )

    monkeypatch.setattr(
        "shigactive.analysis.aggregate_glm.model.load_table",
        lambda name, outputs_dir: participants.copy() if name == "participants" else None,
    )
    monkeypatch.setattr(
        "shigactive.analysis.aggregate_glm.model.load_stool_table",
        lambda *args, **kwargs: stool_events.copy(),
    )
    monkeypatch.setattr(
        "shigactive.analysis.aggregate_glm.model.prepare_cfu_measurement_tables",
        lambda **kwargs: (cfu_samples.copy(), cfu_counts.copy(), pd.Series([10.0, 20.0])),
    )
    monkeypatch.setattr(
        "shigactive.analysis.aggregate_glm.model.load_endpoint_timeseries_table",
        lambda **kwargs: endpoint.copy(),
    )

    data = AggregateGlmModel().build_data(outputs_dir=None, variant="adjud")

    assert data["P"] == 1
    assert data["dilution_factor"] == [10.0]


def test_aggregate_glm_data_rejects_missing_endpoint_definition(monkeypatch):
    participants = pd.DataFrame({"pid": [1], "treatment": [0]})
    stool_events = pd.DataFrame(
        {"pid": [1], "day": [1], "grade": [3], "weight": [100.0], "dysentery": [0]}
    )
    cfu_samples = pd.DataFrame(
        {"sample_index": [1], "pid": [1], "day": [1], "direct": [0], "enrichment": [0]}
    )
    cfu_counts = pd.DataFrame(
        {"sample_index": [1], "count": [1], "dilution": [1.0], "agar_type": ["SS"]}
    )
    endpoint = pd.DataFrame({"pid": [1], "study_day": [1], "hour_in_day": [1]})

    monkeypatch.setattr(
        "shigactive.analysis.aggregate_glm.model.load_table",
        lambda name, outputs_dir: participants.copy() if name == "participants" else None,
    )
    monkeypatch.setattr(
        "shigactive.analysis.aggregate_glm.model.load_stool_table",
        lambda *args, **kwargs: stool_events.copy(),
    )
    monkeypatch.setattr(
        "shigactive.analysis.aggregate_glm.model.prepare_cfu_measurement_tables",
        lambda **kwargs: (cfu_samples.copy(), cfu_counts.copy(), pd.Series([1.0])),
    )
    monkeypatch.setattr(
        "shigactive.analysis.aggregate_glm.model.load_endpoint_timeseries_table",
        lambda **kwargs: endpoint.copy(),
    )

    try:
        AggregateGlmModel().build_data(outputs_dir=None, variant="adjud")
    except KeyError as exc:
        assert "any3_maclennan" in str(exc)
    else:
        raise AssertionError("Expected missing endpoint definition to raise KeyError")
