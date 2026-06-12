from __future__ import annotations

import pandas as pd
import pytest

from shigactive.analysis.cfu_estimator import CfuEstimatorModel


def _dataset_dir(tmp_path):
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    return dataset_dir


def test_cfu_estimator_build_data_contract(tmp_path):
    dataset_dir = _dataset_dir(tmp_path)
    pd.DataFrame(
        {
            "sample_index": [1, 2],
            "pid": [1, 2],
            "day": [1, 2],
            "direct": [0, 1],
            "enrichment": [1, 0],
        }
    ).to_parquet(dataset_dir / "cfu_samples.parquet", index=False)
    pd.DataFrame(
        {
            "sample_index": [1, 2],
            "agar_type": ["SS", "MAC"],
            "dilution": [1.0, 2.0],
            "count": [5, 6],
        }
    ).to_parquet(dataset_dir / "cfu_colony_counts.parquet", index=False)
    pd.DataFrame(
        {
            "pid": [1, 1, 2],
            "day": [1, 1, 2],
            "day_raw": [1, 1, 2],
            "dilution": [1.0, 1.0, 2.0],
            "observation_type": ["observed", "right_censored", "observed"],
            "pfu": [10, None, 30],
        }
    ).to_parquet(dataset_dir / "pfu.parquet", index=False)

    data = CfuEstimatorModel().build_data(outputs_dir=dataset_dir)

    assert data["S"] == 2
    assert data["P"] == 2
    assert data["plate_sample"] == [1, 2]
    assert len(data["counts"]) == data["P"]
    assert len(data["dilution_factor"]) == data["P"]
    assert len(data["agar_is_ss"]) == data["P"]
    assert data["S_pfu"] == 2
    assert len(data["pfu_sample_pid"]) == data["S_pfu"]
    assert len(data["pfu_sample_day"]) == data["S_pfu"]
    assert len(data["pfu_sample_day_raw"]) == data["S_pfu"]
    assert data["P_pfu_obs"] == 2
    assert len(data["pfu_obs_sample"]) == data["P_pfu_obs"]
    assert len(data["pfu_obs_counts"]) == data["P_pfu_obs"]
    assert data["P_pfu_right"] == 1
    assert len(data["pfu_right_sample"]) == data["P_pfu_right"]
    assert data["pfu_right_lower"] == [30]


def test_cfu_estimator_build_data_rejects_bad_agar_type(tmp_path):
    dataset_dir = _dataset_dir(tmp_path)
    pd.DataFrame(
        {
            "sample_index": [1],
            "pid": [1],
            "day": [1],
            "direct": [0],
            "enrichment": [1],
        }
    ).to_parquet(dataset_dir / "cfu_samples.parquet", index=False)
    pd.DataFrame(
        {
            "sample_index": [1],
            "agar_type": ["BAD"],
            "dilution": [1.0],
            "count": [5],
        }
    ).to_parquet(dataset_dir / "cfu_colony_counts.parquet", index=False)
    pd.DataFrame(columns=["pid", "day", "dilution", "observation_type"]).to_parquet(
        dataset_dir / "pfu.parquet",
        index=False,
    )

    with pytest.raises(ValueError, match="Unexpected agar_type values"):
        CfuEstimatorModel().build_data(outputs_dir=dataset_dir)


def test_cfu_estimator_rejects_noncontiguous_sample_indices(tmp_path):
    dataset_dir = _dataset_dir(tmp_path)
    pd.DataFrame(
        {
            "sample_index": [10, 20],
            "pid": [1, 2],
            "day": [1, 2],
            "direct": [0, 1],
            "enrichment": [1, 0],
        }
    ).to_parquet(dataset_dir / "cfu_samples.parquet", index=False)
    pd.DataFrame(
        {
            "sample_index": [10, 20],
            "agar_type": ["SS", "MAC"],
            "dilution": [1.0, 2.0],
            "count": [5, 6],
        }
    ).to_parquet(dataset_dir / "cfu_colony_counts.parquet", index=False)
    pd.DataFrame(columns=["pid", "day", "dilution", "observation_type"]).to_parquet(
        dataset_dir / "pfu.parquet",
        index=False,
    )

    with pytest.raises(ValueError, match="contiguous 1..S"):
        CfuEstimatorModel().build_data(outputs_dir=dataset_dir)


def test_cfu_estimator_rejects_counts_for_unknown_samples(tmp_path):
    dataset_dir = _dataset_dir(tmp_path)
    pd.DataFrame(
        {
            "sample_index": [1, 2],
            "pid": [1, 2],
            "day": [1, 2],
            "direct": [0, 1],
            "enrichment": [1, 0],
        }
    ).to_parquet(dataset_dir / "cfu_samples.parquet", index=False)
    pd.DataFrame(
        {
            "sample_index": [1, 3],
            "agar_type": ["SS", "MAC"],
            "dilution": [1.0, 2.0],
            "count": [5, 6],
        }
    ).to_parquet(dataset_dir / "cfu_colony_counts.parquet", index=False)
    pd.DataFrame(columns=["pid", "day", "dilution", "observation_type"]).to_parquet(
        dataset_dir / "pfu.parquet",
        index=False,
    )

    with pytest.raises(ValueError, match="unknown cfu_samples.sample_index"):
        CfuEstimatorModel().build_data(outputs_dir=dataset_dir)
