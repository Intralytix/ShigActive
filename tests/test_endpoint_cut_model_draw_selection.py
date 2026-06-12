from __future__ import annotations

import pytest

from shigactive.analysis.endpoint_cut_model import EndpointCutModel
from shigactive.study.settings import ShigActiveSettings


def test_endpoint_markov_settings_default_to_random_draw_selection():
    settings = ShigActiveSettings()

    assert settings.models.endpoint_cut_model.cut_main_draw_selection_method == "random"
    assert (
        settings.models.endpoint_cut_model.cut_working_draw_selection_method
        == "random"
    )


def test_endpoint_markov_rejects_non_random_draw_selection_method():
    assert EndpointCutModel._normalize_draw_selection_method("random") == "random"

    with pytest.raises(ValueError, match="must be 'random'"):
        EndpointCutModel._normalize_draw_selection_method("stein")
