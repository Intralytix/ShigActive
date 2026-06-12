"""Pydantic settings models for the ShigActive study."""

from __future__ import annotations

from pathlib import Path
from typing import Self

from pydantic import BaseModel, Field
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    YamlConfigSettingsSource,
    SettingsConfigDict,
)

from shigactive.config import CONFIG_PATH


class StudySettings(BaseModel):
    """Top-level study configuration.

    Attributes:
        outputs_dir: Conventional relative (or absolute) directory for outputs.
            The string form "outputs" is the documented default.
        variant: Default stool event variant ("adjud" or "non").
        default_workflow: High-level steps used by run-all style entry points.
    """

    outputs_dir: Path = Path("outputs")
    variant: str = "adjud"
    default_workflow: list[str] = Field(
        default_factory=lambda: ["fit:timeseries_glm", "reporting"]
    )


class RunnerSettings(BaseModel):
    """Common CmdStanPy / Stan sampling controls.

    Attributes:
        chains: Number of MCMC chains.
        warmup: Number of warmup (adaptation) iterations per chain.
        sampling: Number of sampling (post-warmup) iterations per chain.
        parallel_chains: How many chains to run in parallel.
        seed: Optional RNG seed for reproducibility.
        sig_figs: Significant figures written to CSV output.
        show_console: Whether to forward CmdStan console output.
    """

    chains: int = 4
    warmup: int = 1000
    sampling: int = 1000
    parallel_chains: int = 4
    seed: int | None = None
    sig_figs: int = 18
    show_console: bool = False


class TimeseriesValidationSettings(BaseModel):
    """Validation options for the timeseries_glm model.

    Attributes:
        run_leave_one_participant_out: Whether to run LOPO validation.
        start_lopo_participant_id, end_lopo_participant_id, max_lopo_participants:
            Optional bounds to limit the LOPO participant range.
        prior_profiles: Which prior profiles to evaluate in validation.
        compute_* flags: Which posterior quantities to compute during validation.
    """

    run_leave_one_participant_out: bool = True
    start_lopo_participant_id: int | None = None
    end_lopo_participant_id: int | None = None
    max_lopo_participants: int | None = None
    prior_profiles: list[str] = Field(
        default_factory=lambda: ["optimistic", "pessimistic"]
    )
    compute_log_lik: bool = False
    compute_posterior_predictive: bool = False
    compute_prior_predictive: bool = False
    compute_expected_values: bool = True
    compute_gcomp: bool = False
    gcomp_reps: int = 0


class TimeseriesGlmSettings(BaseModel):
    """Settings specific to the primary timeseries_glm model.

    Attributes:
        *_definition: Endpoint definition names used for the main analysis.
        max_study_day, endpoint_bin_width_hours: Time discretization.
        prior_profile: Name of the prior profile to use.
        validation: Nested LOPO / validation configuration.
        runner: Sampling controls (override of default RunnerSettings).
    """

    moderate_to_severe_definition: str = "appendix_e_moderate_to_severe"
    any_shigellosis_definition: str = "appendix_e_any"
    max_study_day: int = 8
    endpoint_bin_width_hours: float = 8.0
    prior_profile: str = "baseline"
    gcomp_reps: int = 100
    validation: TimeseriesValidationSettings = Field(
        default_factory=TimeseriesValidationSettings
    )
    runner: RunnerSettings = Field(
        default_factory=lambda: RunnerSettings(
            chains=6,
            warmup=1500,
            sampling=1000,
            parallel_chains=6,
        )
    )


class AggregateGlmSettings(BaseModel):
    """Settings for the supporting aggregate_glm model."""

    runner: RunnerSettings = Field(default_factory=RunnerSettings)


class CfuEstimatorSettings(BaseModel):
    """Settings for the supporting cfu_estimator model."""

    runner: RunnerSettings = Field(default_factory=RunnerSettings)


class EndpointCutModelValidationSettings(BaseModel):
    """Validation / sensitivity options for the cut-posterior endpoint model.

    Attributes:
        k_grid: Values of k (number of duration categories) to evaluate.
        compare_methods: Methods used for draw selection comparison.
        use_existing_auxiliary_fits: Whether to reuse precomputed auxiliary fits.
    """

    k_grid: list[int] = Field(default_factory=lambda: [25, 50, 100, 200])
    compare_methods: list[str] = Field(default_factory=lambda: ["random"])
    use_existing_auxiliary_fits: bool = False


class EndpointCutModelSettings(BaseModel):
    """Full configuration for the endpoint_cut_model cut-posterior duration model.

    Includes endpoint definitions, discretization, cut-posterior controls,
    prior hyperparameters on the log-rate and treatment/participant effects,
    and nested validation + runner settings.
    """

    endpoint_definitions: list[str] = Field(
        default_factory=lambda: [
            "appendix_e_moderate_to_severe",
            "appendix_e_any",
            "historical_cvd_any_shigellosis",
            "historical_cvd_severe_shigellosis",
            "any3_maclennan",
        ]
    )
    max_study_day: int = 8
    endpoint_bin_width_hours: float = 6.0
    cut_posterior_draw_count: int = 100
    cut_pooled_draws_per_fit: int = 100
    cut_main_model_name: str = "timeseries_glm"
    cut_fit_concurrency: int = 4
    cut_output_tag: str = ""
    cut_main_draw_selection_method: str = "random"
    cut_working_draw_selection_method: str = "random"
    severity_source_mode: str = "both"
    cut_duration_working_draws: int = 4000
    cut_duration_mc_reps: int = 20
    prior_log_lambda_on_mean: float = -3.871201010907891
    prior_log_lambda_on_sd: float = 2.0
    prior_alpha_on_treatment_sd: float = 0.5
    prior_beta_on_treatment_sd: float = 0.5
    prior_sigma_on_participant_sd: float = 0.5
    prior_beta_fever_on_sd: float = 1.5
    prior_log_lambda_off_mean: float = -3.1780538303479458
    prior_log_lambda_off_sd: float = 2.0
    prior_alpha_off_treatment_sd: float = 0.5
    prior_sigma_off_participant_sd: float = 0.5
    prior_log_rho_on_mean: float = 0.0
    prior_log_rho_on_sd: float = 1.0
    prior_log_rho_off_mean: float = 0.0
    prior_log_rho_off_sd: float = 1.0
    prior_beta_on_mean: float = 0.0
    prior_beta_on_sd: float = 1.5
    prior_beta_off_mean: float = 0.0
    prior_beta_off_sd: float = 1.5
    prior_beta_fever_off_sd: float = 1.5
    prior_beta_off_treatment_sd: float = 0.5
    validation: EndpointCutModelValidationSettings = Field(
        default_factory=EndpointCutModelValidationSettings
    )
    runner: RunnerSettings = Field(default_factory=RunnerSettings)


class ModelsSettings(BaseModel):
    """Container for all model-specific settings blocks."""

    aggregate_glm: AggregateGlmSettings = Field(default_factory=AggregateGlmSettings)
    timeseries_glm: TimeseriesGlmSettings = Field(default_factory=TimeseriesGlmSettings)
    cfu_estimator: CfuEstimatorSettings = Field(default_factory=CfuEstimatorSettings)
    endpoint_cut_model: EndpointCutModelSettings = Field(
        default_factory=EndpointCutModelSettings
    )


class ShigActiveSettings(BaseSettings):
    """Root configuration object for the entire ShigActive study.

    Composed of a top-level study block and a models block containing
    settings for every Stan model used in the publication workflow.
    """

    model_config = SettingsConfigDict(
        env_prefix="SHIGACTIVE_",
        env_nested_delimiter="__",
        extra="ignore",
    )

    study: StudySettings = Field(default_factory=StudySettings)
    models: ModelsSettings = Field(default_factory=ModelsSettings)

    @classmethod
    def from_yaml(cls, config_path: Path = CONFIG_PATH) -> Self:
        source = YamlConfigSettingsSource(cls, yaml_file=config_path)
        return cls(**source())

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return env_settings, init_settings, file_secret_settings
