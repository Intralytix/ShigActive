from __future__ import annotations

from shigactive.analysis import (
    AggregateGlmModel,
    CfuEstimatorModel,
    EndpointCutModel,
    ShigActiveModel,
    TimeseriesGlmModel,
)


def test_models_subclass_base():
    for cls in (
        AggregateGlmModel,
        CfuEstimatorModel,
        EndpointCutModel,
        TimeseriesGlmModel,
    ):
        assert issubclass(cls, ShigActiveModel)


def test_model_stan_paths_are_model_local():
    assert TimeseriesGlmModel.posterior_stan_file().parent.name == "timeseries_glm"
    assert EndpointCutModel.posterior_stan_file().parent.name == "endpoint_cut_model"
    assert AggregateGlmModel.posterior_stan_file().parent.name == "aggregate_glm"
    assert CfuEstimatorModel.posterior_stan_file().parent.name == "cfu_estimator"


def test_models_package_removed():
    assert not (TimeseriesGlmModel.posterior_stan_file().parents[2] / "models").exists()
