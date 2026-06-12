from __future__ import annotations

import numpy as np
import xarray as xr
from types import SimpleNamespace

from shigactive.reporting.timeseries_glm_reporting import (
    build_severity_participant_draws,
)


def _build_idata(*, include_fever: bool = False) -> SimpleNamespace:
    posterior_vars: dict[str, xr.DataArray] = {
        "severity_mean": xr.DataArray(
            np.array([[[0.0, 0.0, 1.0, 2.0]], [[0.0, 0.0, 1.0, 2.0]]]),
            dims=("chain", "draw", "severity_mean_dim_0"),
        ),
        "treatment_effects_full": xr.DataArray(
            np.array([[[0.0, 0.0, 0.5, 1.0]], [[0.0, 0.0, 0.5, 1.0]]]),
            dims=("chain", "draw", "treatment_effects_full_dim_0"),
        ),
        "severity_sigma": xr.DataArray(
            np.array([[1.0], [1.0]]),
            dims=("chain", "draw"),
        ),
        "day_residual_sigma": xr.DataArray(
            np.array([[1.0], [1.0]]),
            dims=("chain", "draw"),
        ),
        "z_participant_control_raw": xr.DataArray(
            np.array([[[1.0, -1.0]], [[2.0, -2.0]]]),
            dims=("chain", "draw", "z_participant_control_raw_dim_0"),
        ),
        "z_participant_treatment_raw": xr.DataArray(
            np.array([[[0.0]], [[0.0]]]),
            dims=("chain", "draw", "z_participant_treatment_raw_dim_0"),
        ),
        "z_day_control_raw": xr.DataArray(
            np.array([[[[0.1, -0.1], [0.2, -0.2]]], [[[0.3, -0.3], [0.4, -0.4]]]]),
            dims=(
                "chain",
                "draw",
                "z_day_control_raw_dim_0",
                "z_day_control_raw_dim_1",
            ),
        ),
        "z_day_treatment_raw": xr.DataArray(
            np.array([[[[0.05], [0.15]]], [[[0.25], [0.35]]]]),
            dims=(
                "chain",
                "draw",
                "z_day_treatment_raw_dim_0",
                "z_day_treatment_raw_dim_1",
            ),
        ),
    }
    if include_fever:
        posterior_vars["fever_severity_mean"] = xr.DataArray(
            np.array([[[0.0, 0.0, 0.2, 0.4]], [[0.0, 0.0, 0.2, 0.4]]]),
            dims=("chain", "draw", "fever_severity_mean_dim_0"),
        )
        posterior_vars["fever_treatment_effects_full"] = xr.DataArray(
            np.array([[[0.0, 0.0, 0.1, 0.2]], [[0.0, 0.0, 0.1, 0.2]]]),
            dims=("chain", "draw", "fever_treatment_effects_full_dim_0"),
        )
        posterior_vars["fever_severity_sigma"] = xr.DataArray(
            np.array([[0.5], [0.5]]),
            dims=("chain", "draw"),
        )
        posterior_vars["fever_day_residual_sigma"] = xr.DataArray(
            np.array([[0.25], [0.25]]),
            dims=("chain", "draw"),
        )
        posterior_vars["z_fever_participant_control_raw"] = xr.DataArray(
            np.array([[[1.0, -1.0]], [[2.0, -2.0]]]),
            dims=("chain", "draw", "z_fever_participant_control_raw_dim_0"),
        )
        posterior_vars["z_fever_participant_treatment_raw"] = xr.DataArray(
            np.array([[[0.0]], [[0.0]]]),
            dims=("chain", "draw", "z_fever_participant_treatment_raw_dim_0"),
        )
        posterior_vars["z_fever_day_control_raw"] = xr.DataArray(
            np.array([[[[0.1, -0.1], [0.2, -0.2]]], [[[0.3, -0.3], [0.4, -0.4]]]]),
            dims=(
                "chain",
                "draw",
                "z_fever_day_control_raw_dim_0",
                "z_fever_day_control_raw_dim_1",
            ),
        )
        posterior_vars["z_fever_day_treatment_raw"] = xr.DataArray(
            np.array([[[[0.05], [0.15]]], [[[0.25], [0.35]]]]),
            dims=(
                "chain",
                "draw",
                "z_fever_day_treatment_raw_dim_0",
                "z_fever_day_treatment_raw_dim_1",
            ),
        )

    posterior = xr.Dataset(posterior_vars)
    return SimpleNamespace(posterior=posterior)


def test_build_severity_participant_draws_reconstructs_blocked_effects():
    idata = _build_idata()
    data = {
        "N": 3,
        "D": 4,
        "N_control": 2,
        "N_treatment": 1,
        "treatment": [0, 0, 1],
        "day_raw_values": [-1, 1, 2, 3],
    }

    rebuilt = build_severity_participant_draws(idata=idata, data=data)
    draws = np.asarray(rebuilt["severity_participant_draws"], dtype=float)

    assert draws.shape == (2, 4, 3)
    assert rebuilt["day_labels"].tolist() == [-1, 1, 2, 3]

    # Draw 0, day_pos=2 (post-challenge first day)
    # base = [0.75, 0.75, 1.25], participant = [1, -1, 0], day = [0.1, -0.1, 0.05]
    assert np.allclose(draws[0, 2, :], np.array([1.85, -0.35, 1.30]))

    # Draw 1, day_pos=3 (post-challenge second day)
    # base = [1.5, 1.5, 2.5], participant = [2, -2, 0], day = [0.4, -0.4, 0.35]
    assert np.allclose(draws[1, 3, :], np.array([3.9, -0.9, 2.85]))
def test_build_severity_participant_draws_reconstructs_fever_process():
    idata = _build_idata(include_fever=True)
    data = {
        "N": 3,
        "D": 4,
        "N_control": 2,
        "N_treatment": 1,
        "treatment": [0, 0, 1],
        "day_raw_values": [-1, 1, 2, 3],
    }

    rebuilt = build_severity_participant_draws(idata=idata, data=data)
    fever_draws = np.asarray(rebuilt["fever_severity_participant_draws"], dtype=float)

    assert fever_draws.shape == (2, 4, 3)
    assert np.allclose(fever_draws[0, 2, :], np.array([0.675, -0.375, 0.2625]))
    assert np.allclose(fever_draws[1, 3, :], np.array([1.4, -0.8, 0.5875]))
