from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import arviz as az
import numpy as np
import pandas as pd
import pytest
from pathlib import Path

from shigactive.config import PROJECT_ROOT
from shigactive.reporting.publication import publication_render_context as prc
from shigactive.reporting.publication.publication_render_context import (
    build_results_context,
    render_prior_posterior_panel,
    render_participant_severity_arm_figure,
    render_publication_contrast_kde,
    save_publication_figure,
    summary_posterior_draws,
)


def test_render_publication_contrast_kde_keeps_y_axis_and_adds_zero_reference_line():
    fig = render_publication_contrast_kde(
        draws=np.array([-5.0, -4.5, -4.0, -3.5, -3.0], dtype=float),
        xlabel="Contrast",
        var_name="delta_test",
    )

    ax = fig.axes[0]
    assert len(ax.get_yticks()) > 0
    assert ax.get_ylabel() == "Density"
    xmin, xmax = ax.get_xlim()
    assert xmin < 0.0 < xmax
    assert any(
        len(line.get_xdata()) == 2 and np.allclose(line.get_xdata(), [0.0, 0.0])
        for line in ax.lines
    )

    plt.close(fig)


def test_publication_figure_output_dir_preserves_relative_env(monkeypatch, tmp_path):
    monkeypatch.setenv(prc.PUBLICATION_FIGURE_DIR_ENV_VAR, "_generated_figures")

    assert prc.publication_figure_output_dir(tmp_path) == Path("_generated_figures")


def test_render_prior_posterior_panel_keeps_y_axis():
    idata = az.from_dict(
        {
            "posterior": {"theta": np.array([[0.1, 0.2, 0.3, 0.4]])},
            "prior": {"theta": np.array([[-0.2, -0.1, 0.0, 0.1]])},
        }
    )

    fig = render_prior_posterior_panel(idata=idata, var_name="theta", title="Theta")

    ax = fig.axes[0]
    assert len(ax.get_yticks()) > 0
    assert ax.get_ylabel() == "Density"

    plt.close(fig)


def test_render_participant_severity_arm_figure_uses_display_ids_and_left_y_ticks():
    rows: list[dict[str, float | int | str]] = []
    display_ids = {1: 101, 2: 205}
    for pid in [1, 2]:
        for day_idx, study_day in enumerate([1, 2, 3]):
            rows.append(
                {
                    "pid": pid,
                    "participant_display_id": display_ids[pid],
                    "arm": "Control",
                    "study_day": study_day,
                    "day_idx": day_idx,
                    "mean": float(pid + day_idx),
                    "q025": float(pid + day_idx - 0.25),
                    "q975": float(pid + day_idx + 0.25),
                }
            )

    fig = render_participant_severity_arm_figure(
        severity_participant_df=pd.DataFrame(rows),
        arm_label="Control",
        color="#4c78a8",
        title="Placebo group severity trajectories by participant",
    )

    assert fig is not None
    fig.canvas.draw()

    left_ax = fig.axes[0]
    right_ax = fig.axes[1]

    assert left_ax.get_title() == r"$s_{101}$"
    assert right_ax.get_title() == r"$s_{205}$"
    assert left_ax.title.get_fontsize() == 14.0
    assert right_ax.title.get_fontsize() == 14.0

    assert any(label.get_visible() for label in left_ax.get_yticklabels())
    assert not any(label.get_visible() for label in right_ax.get_yticklabels())

    plt.close(fig)


def test_summary_posterior_draws_resolves_stan_indexed_names():
    idata = az.from_dict(
        {
            "posterior": {
                "theta": np.array(
                    [
                        [
                            [1.0, 10.0],
                            [2.0, 20.0],
                            [3.0, 30.0],
                            [4.0, 40.0],
                        ]
                    ]
                )
            }
        }
    )

    draws = summary_posterior_draws(idata, "theta[2]")

    assert draws is not None
    assert np.allclose(draws, [10.0, 20.0, 30.0, 40.0])


def test_build_results_context_uses_publication_figure_directory(monkeypatch, tmp_path):
    outputs_dir = tmp_path / "custom_outputs"
    monkeypatch.setenv("SHIGACTIVE_OUTPUTS_DIR", str(outputs_dir))
    monkeypatch.setattr(prc, "load_publication_settings", lambda **kwargs: object())
    monkeypatch.setattr(prc, "publication_endpoint_specs", lambda **kwargs: [])
    monkeypatch.setattr(prc, "safe_load_endpoint_duration_bundles", lambda **kwargs: {})
    monkeypatch.setattr(
        prc,
        "endpoint_duration_summary_table",
        lambda **kwargs: pd.DataFrame(),
    )
    monkeypatch.setattr(
        prc,
        "endpoint_duration_k_sensitivity_table",
        lambda **kwargs: pd.DataFrame(),
    )
    monkeypatch.setattr(prc, "safe_load_timeseries_fits", lambda **kwargs: {"fits": {}})
    monkeypatch.setattr(
        prc,
        "build_timeseries_glm_validation_summaries",
        lambda **kwargs: {
            "prior_sensitivity": pd.DataFrame(),
            "lopo": pd.DataFrame(),
        },
    )

    context = build_results_context(require_artifacts=False)

    assert context["repo_root"] == PROJECT_ROOT
    assert context["outputs_dir"] == outputs_dir
    assert context["publication_figure_dir"] == (
        outputs_dir / "reports" / "publication" / "_generated_figures"
    )
    assert context["publication_figure_dir"].parent == outputs_dir / "reports" / "publication"
    assert context["publication_figure_dir"].name == "_generated_figures"


def test_build_results_context_fails_fast_without_primary_fit(monkeypatch):
    monkeypatch.setattr(prc, "load_publication_settings", lambda **kwargs: object())
    monkeypatch.setattr(prc, "publication_endpoint_specs", lambda **kwargs: [])
    monkeypatch.setattr(prc, "safe_load_endpoint_duration_bundles", lambda **kwargs: {})
    monkeypatch.setattr(
        prc,
        "endpoint_duration_summary_table",
        lambda **kwargs: pd.DataFrame(),
    )
    monkeypatch.setattr(
        prc,
        "endpoint_duration_k_sensitivity_table",
        lambda **kwargs: pd.DataFrame(),
    )
    monkeypatch.setattr(prc, "safe_load_timeseries_fits", lambda **kwargs: {"fits": {}})
    monkeypatch.setattr(
        prc,
        "build_timeseries_glm_validation_summaries",
        lambda **kwargs: {"prior_sensitivity": pd.DataFrame(), "lopo": pd.DataFrame()},
    )

    with pytest.raises(RuntimeError, match="fit-timeseries"):
        build_results_context()


def test_require_results_artifacts_reports_missing_validation_command():
    class _ValidationSettings:
        prior_profiles = ["optimistic"]
        run_leave_one_participant_out = True

    class _TimeseriesSettings:
        validation = _ValidationSettings()

    class _ModelsSettings:
        timeseries_glm = _TimeseriesSettings()

    class _Settings:
        models = _ModelsSettings()

    endpoint_summary = pd.DataFrame({"status": ["available"]})
    endpoint_k = pd.DataFrame({"K": [25]})
    validation = {"prior_sensitivity": pd.DataFrame(), "lopo": pd.DataFrame({"x": [1]})}

    with pytest.raises(RuntimeError, match="validate-timeseries"):
        prc.require_results_artifacts(
            settings=_Settings(),
            ts_primary={"bundle": object()},
            endpoint_duration_summary_df=endpoint_summary,
            endpoint_k_sensitivity_df=endpoint_k,
            validation_summary_bundle=validation,
        )


def test_save_publication_figure_writes_expected_formats(tmp_path):
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])

    save_publication_figure(fig, figure_dir=tmp_path, stem="test_publication_figure")

    assert (tmp_path / "test_publication_figure.svg").exists()
    assert (tmp_path / "test_publication_figure.png").exists()
    assert (tmp_path / "test_publication_figure.tiff").exists()

    plt.close(fig)


def test_results_report_does_not_render_pending_placeholders():
    results_qmd = prc.PUBLICATION_DIR / "_results.qmd"

    assert "Validation pending" not in results_qmd.read_text(encoding="utf-8")
