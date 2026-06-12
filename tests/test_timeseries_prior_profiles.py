from __future__ import annotations

from shigactive.analysis.timeseries_glm.scenarios import (
    default_timeseries_glm_prior_profiles,
)


def test_timeseries_prior_profiles_use_explicit_mean_only_for_treatment_effect():
    profiles = default_timeseries_glm_prior_profiles()

    assert profiles["optimistic"].overrides["prior_treatment_effect_mean"] == -1.0
    assert profiles["baseline"].overrides["prior_treatment_effect_mean"] == 0.0
    assert profiles["pessimistic"].overrides["prior_treatment_effect_mean"] == 1.0

    assert "prior_treatment_effect_sd" not in profiles["optimistic"].overrides
    assert "prior_treatment_effect_sd" not in profiles["baseline"].overrides
    assert "prior_treatment_effect_sd" not in profiles["pessimistic"].overrides
