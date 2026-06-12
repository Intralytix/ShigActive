from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from shigactive.analysis.endpoint_cut_model import EndpointCutModel


def test_endpoint_cut_attach_severity_draw_canonicalizes_and_pads():
    model = EndpointCutModel()
    observed_process_data = {"N": 2, "D": 3}

    transposed = model.attach_cut_severity_draw(
        observed_process_data=observed_process_data,
        severity_draw_by_day=np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]),
    )
    assert transposed["severity_by_day"].shape == (2, 3)
    assert np.allclose(transposed["severity_by_day"], np.array([[1.0, 3.0, 5.0], [2.0, 4.0, 6.0]]))

    padded = model.attach_cut_severity_draw(
        observed_process_data=observed_process_data,
        severity_draw_by_day=np.array([[1.0, 2.0], [3.0, 4.0]]),
    )
    assert padded["severity_by_day"].shape == (2, 3)
    assert np.allclose(padded["severity_by_day"], np.array([[1.0, 2.0, 0.0], [3.0, 4.0, 0.0]]))


def test_endpoint_cut_attach_severity_draw_rejects_bad_shape():
    model = EndpointCutModel()
    with pytest.raises(ValueError, match="shape must match endpoint Markov data"):
        model.attach_cut_severity_draw(
            observed_process_data={"N": 2, "D": 3},
            severity_draw_by_day=np.zeros((5, 5)),
        )


def test_endpoint_cut_build_observed_process_data_contract():
    outputs_dir = Path(__file__).resolve().parents[1] / "dataset"
    model = EndpointCutModel()
    data = model.build_observed_process_data(
        outputs_dir=outputs_dir,
        variant="adjud",
        endpoint_definition="appendix_e_any",
        max_study_day=8,
        endpoint_bin_width_hours=6.0,
    )

    assert data["N"] == len(data["participant_pid_values"]) == len(data["treatment"])
    assert data["D"] == len(data["day_raw_values"])
    assert data["N_control"] + data["N_treatment"] == data["N"]
    assert data["control_pid_index"] == list(range(1, data["N_control"] + 1))
    assert data["treatment_pid_index"] == list(range(data["N_control"] + 1, data["N"] + 1))
    assert len(data["illness_duration_obs_hours"]) == data["N"]
    assert len(data["number_on_events_by_day"]) == data["N"]
