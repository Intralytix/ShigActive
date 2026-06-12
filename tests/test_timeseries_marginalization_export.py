from __future__ import annotations

from pathlib import Path

import numpy as np

from shigactive.analysis.timeseries_glm.model import TimeseriesGlmModel


class _FakeFit:
    def __init__(self, variables: set[str]) -> None:
        self._variables = variables

    def stan_variables(self) -> dict[str, np.ndarray]:
        return {name: np.array([0.0]) for name in self._variables}


class _FakeIdata:
    def __init__(self) -> None:
        self.attrs: dict[str, object] = {}


def test_export_timeseries_inference_includes_observed_arm_marginalization_dims(
    monkeypatch, tmp_path: Path
):
    captured: dict[str, object] = {}

    def fake_from_cmdstanpy(**kwargs):
        captured.update(kwargs)
        return _FakeIdata()

    monkeypatch.setattr("shigactive.analysis.timeseries_glm.model.az.from_cmdstanpy", fake_from_cmdstanpy)
    monkeypatch.setattr(
        "shigactive.analysis.timeseries_glm.model.write_netcdf_compressed",
        lambda idata, path: None,
    )

    posterior_fit = _FakeFit(set())
    output_dir = tmp_path / "timeseries_glm"
    output_dir.mkdir(parents=True)

    netcdf_path = TimeseriesGlmModel()._export_inference(
        posterior_fit=posterior_fit,
        prior_fit=None,
        data={
            "compute_log_lik": 0,
            "compute_posterior_predictive": 0,
            "N": 3,
            "D": 4,
            "ND": 12,
            "M": 2,
            "N_weight_obs": 1,
            "S": 1,
            "gcomp_reps": 5,
            "treatment": [0, 0, 1],
        },
        output_dir=output_dir,
        run_metadata={"data_path": tmp_path, "variant": "adjud"},
    )

    assert netcdf_path == output_dir / "timeseries_glm_fit.nc"

    dims = captured["dims"]
    assert dims["marg_loose_stools_control"] == []
    assert dims["marg_loose_stools_treatment"] == []
    assert dims["marg_loose_stools_contrast"] == []
    assert dims["marg_grade_probs_control"] == ["grade_category"]
    assert dims["marg_grade_probs_treatment"] == ["grade_category"]
    assert dims["marg_grade_probs_contrast"] == ["grade_category"]
    assert dims["marg_mean_log_cfu_contrast"] == []
    assert dims["marg_peak_log_cfu_contrast"] == []


def test_gq_mode_allows_zero_gcomp_reps_when_gcomp_disabled():
    data: dict[str, object] = {}

    TimeseriesGlmModel._set_gq_mode(
        data,
        compute_log_lik=False,
        compute_posterior_predictive=False,
        compute_prior_predictive=False,
        compute_expected_values=True,
        compute_gcomp=False,
        gcomp_reps=0,
    )

    assert data["compute_gcomp"] == 0
    assert data["gcomp_reps"] == 0
    assert data["compute_gq"] == 1


def test_gq_mode_requires_at_least_one_gcomp_rep_when_gcomp_enabled():
    data: dict[str, object] = {}

    TimeseriesGlmModel._set_gq_mode(
        data,
        compute_log_lik=False,
        compute_posterior_predictive=False,
        compute_prior_predictive=False,
        compute_expected_values=False,
        compute_gcomp=True,
        gcomp_reps=0,
    )

    assert data["compute_gcomp"] == 1
    assert data["gcomp_reps"] == 1
    assert data["compute_gq"] == 1
