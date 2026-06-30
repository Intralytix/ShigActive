"""Builds the rich Python objects and figure payloads consumed by the
three publication Quarto reports.

This module (and its sibling publication_reporting.py) performs the heavy
lifting of loading fits, computing derived posterior quantities (endpoint
durations, contrasts, LOPO summaries, etc.), and producing the exact data
structures expected by the .qmd code chunks. It is intentionally allowed
to be large because it mirrors the structure of the methods and results
documents.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
from typing import Any

import arviz as az
import arviz_plots as azp
from arviz_plots.visuals import labelled_y
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import xarray as xr

from shigactive.reporting.timeseries_glm_reporting import (
    build_severity_participant_draws,
    build_timeseries_glm_validation_summaries,
    configure_arviz_plot_style,
    posterior_predictive_1d,
)
from shigactive.study.dataset import load_shigactive_study_dataset
from shigactive.config import PROJECT_ROOT, resolve_outputs_dir
from shigactive.reporting.publication.publication_reporting import (
    endpoint_contrast_draws,
    endpoint_duration_k_sensitivity_table,
    endpoint_duration_summary_table,
    load_publication_settings,
    publication_endpoint_specs,
    safe_load_endpoint_duration_bundles,
    safe_load_timeseries_fits,
)
from shigactive.munging import endpoint_definitions as endpoint_rules
from shigactive.analysis.postprocess_aggregate_glm import (
    diagnostics_tables,
    plot_ppc_kinds,
    plot_ppc_pava,
    plot_ppc_rootogram,
    plot_trace,
    run_diagnose,
)


@dataclass(frozen=True)
class PublicationFigureExportSpec:
    width: float
    height: float
    dpi: int = 300


PUBLICATION_DIR = Path(__file__).resolve().parent
PUBLICATION_FIGURE_DIR = PUBLICATION_DIR / "_generated_figures"
OUTPUTS_DIR_ENV_VAR = "SHIGACTIVE_OUTPUTS_DIR"
PUBLICATION_FIGURE_DIR_ENV_VAR = "SHIGACTIVE_PUBLICATION_FIGURE_DIR"


PUBLICATION_FIGURE_TITLES: dict[str, str] = {
    "control_mean_severity": "Placebo",
    "treatment_mean_severity": "Treatment",
    "treatment_effect_trajectory": "Treatment Effect",
    "control_participant_severity": "Placebo",
    "treatment_participant_severity": "Treatment",
    "severity_hyperpriors_prior_posterior": "Prior vs Posterior",
    "treatment_effect_priors_prior_posterior": "Prior vs Posterior",
    "loose_stool_prior_posterior": "Prior vs Posterior",
    "stool_grade_prior_posterior": "Prior vs Posterior",
    "dysentery_prior_posterior": "Prior vs Posterior",
    "stool_weight_prior_posterior": "Prior vs Posterior",
    "microbiology_latent_prior_posterior": "Prior vs Posterior",
    "microbiology_binary_prior_posterior": "Prior vs Posterior",
    "microbiology_prior_posterior": "Prior vs Posterior",
    "loose_stool_contrast": "Loose-Stool Contrast",
    "dysentery_contrast": "Dysentery Contrast",
    "stool_weight_contrast": "Stool-Weight Contrast",
    "mean_log_cfu_contrast": "Log-CFU Contrast",
    "duration_contrast_modsev": "Duration Contrast",
    "duration_contrast_any": "Duration Contrast",
    "duration_contrast_maclennan": "Duration Contrast",
    "validation_prior_trajectory": "Prior Sensitivity",
    "validation_lopo": "LOPO Influence",
}


PUBLICATION_FIGURE_EXPORT_SPECS: dict[str, PublicationFigureExportSpec] = {
    "fig_results_severity_hyperpriors_prior_posterior": PublicationFigureExportSpec(10.8, 4.2),
    "fig_results_treatment_effect_priors_prior_posterior": PublicationFigureExportSpec(14.5, 6.2),
    "fig_results_severity_and_treatment_effects": PublicationFigureExportSpec(12.5, 4.8),
    "fig_results_control_mean_severity": PublicationFigureExportSpec(8.8, 4.6),
    "fig_results_treatment_mean_severity": PublicationFigureExportSpec(8.8, 4.6),
    "fig_results_treatment_effect_trajectory": PublicationFigureExportSpec(8.8, 4.6),
    "fig_results_control_participant_severity": PublicationFigureExportSpec(20.0, 12.0),
    "fig_results_treatment_participant_severity": PublicationFigureExportSpec(20.0, 12.0),
    "fig_results_participant_severity": PublicationFigureExportSpec(20.0, 10.0),
    "fig_results_stool_burden_prior_posterior": PublicationFigureExportSpec(10.5, 4.2),
    "fig_results_loose_stool_prior_posterior": PublicationFigureExportSpec(4.5, 3.6),
    "fig_results_loose_stool_contrast": PublicationFigureExportSpec(8.8, 4.4),
    "fig_results_stool_grade_prior_posterior": PublicationFigureExportSpec(10.5, 4.2),
    "fig_results_dysentery_prior_posterior": PublicationFigureExportSpec(7.5, 3.8),
    "fig_results_dysentery_contrast": PublicationFigureExportSpec(8.8, 4.4),
    "fig_results_stool_weight_prior_posterior": PublicationFigureExportSpec(10.5, 4.2),
    "fig_results_stool_weight_contrast": PublicationFigureExportSpec(8.8, 4.4),
    "fig_results_stool_weight_contrast_hist": PublicationFigureExportSpec(8.8, 4.4),
    "fig_results_stool_weight_contrast_kde": PublicationFigureExportSpec(8.8, 4.4),
    "fig_results_microbiology_latent_prior_posterior": PublicationFigureExportSpec(10.8, 6.1),
    "fig_results_microbiology_binary_prior_posterior": PublicationFigureExportSpec(10.8, 6.1),
    "fig_results_microbiology_prior_posterior": PublicationFigureExportSpec(10.8, 6.1),
    "fig_results_mean_log_cfu_contrast": PublicationFigureExportSpec(8.8, 4.4),
    "fig_results_duration_contrast_modsev": PublicationFigureExportSpec(8.8, 4.4),
    "fig_results_duration_contrast_any": PublicationFigureExportSpec(8.8, 4.4),
    "fig_results_duration_contrast_maclennan": PublicationFigureExportSpec(8.8, 4.4),
    "fig_results_validation_prior_trajectory": PublicationFigureExportSpec(11.5, 4.8),
    "fig_results_validation_lopo": PublicationFigureExportSpec(13.5, 6.0),
}


def fmt_number(value: float | None, digits: int = 2) -> str:
    if value is None:
        return "[pending fit artifacts]"
    try:
        value_float = float(value)
    except (TypeError, ValueError):
        return "[pending fit artifacts]"
    if np.isnan(value_float):
        return "[pending fit artifacts]"
    return f"{value_float:.{digits}f}"


def fmt_percent(value: float | None, digits: int = 1) -> str:
    if value is None:
        return "[pending fit artifacts]"
    try:
        value_float = float(value)
    except (TypeError, ValueError):
        return "[pending fit artifacts]"
    if np.isnan(value_float):
        return "[pending fit artifacts]"
    return f"{100.0 * value_float:.{digits}f}%"


def fmt_interval(lower: float | None, upper: float | None, digits: int = 2) -> str:
    return f"[{fmt_number(lower, digits)}, {fmt_number(upper, digits)}]"


def summarize_draws(draws: np.ndarray) -> dict[str, float]:
    flat = np.asarray(draws, dtype=float).reshape(-1)
    if flat.size == 0:
        return {
            "mean": np.nan,
            "median": np.nan,
            "q025": np.nan,
            "q975": np.nan,
            "hdi025": np.nan,
            "hdi975": np.nan,
            "sd": np.nan,
            "pd": np.nan,
            "p_lt_0": np.nan,
            "p_gt_0": np.nan,
        }
    p_negative = float(np.mean(flat < 0.0))
    hdi = np.asarray(az.hdi(flat, prob=0.95), dtype=float).reshape(-1)
    return {
        "mean": float(np.mean(flat)),
        "median": float(np.median(flat)),
        "q025": float(np.quantile(flat, 0.025)),
        "q975": float(np.quantile(flat, 0.975)),
        "hdi025": float(hdi[0]),
        "hdi975": float(hdi[1]),
        "sd": float(np.std(flat, ddof=1)) if flat.size > 1 else 0.0,
        "pd": float(max(p_negative, 1.0 - p_negative)),
        "p_lt_0": p_negative,
        "p_gt_0": float(1.0 - p_negative),
    }


def empty_stats() -> dict[str, float]:
    return {
        "mean": np.nan,
        "median": np.nan,
        "q025": np.nan,
        "q975": np.nan,
        "hdi025": np.nan,
        "hdi975": np.nan,
        "sd": np.nan,
        "pd": np.nan,
        "probability_direction": np.nan,
        "p_lt_0": np.nan,
        "p_gt_0": np.nan,
    }


def scalar_posterior_draws(idata: Any, var_name: str) -> np.ndarray:
    values = np.asarray(idata.posterior[var_name].values, dtype=float)
    return values.reshape(-1)


def summary_posterior_draws(idata: Any, row_name: str) -> np.ndarray | None:
    if row_name in idata.posterior:
        return scalar_posterior_draws(idata, row_name)
    match = re.fullmatch(r"(.+)\[(\d+)\]", row_name)
    if match is None:
        return None
    var_name, index_text = match.groups()
    if var_name not in idata.posterior:
        return None
    values = np.asarray(idata.posterior[var_name].values, dtype=float)
    index = int(index_text) - 1
    if index < 0 or values.shape[-1] <= index:
        return None
    return values[..., index].reshape(-1)


def _fmt_stats_row(
    *,
    label: str,
    draws: np.ndarray,
    unit: str = "",
    digits: int = 2,
    beneficial_direction: str | None = None,
) -> dict[str, str]:
    stats = summarize_draws(draws)
    row = {
        "Quantity": label,
        "Mean": fmt_number(stats["mean"], digits),
        "Median": fmt_number(stats["median"], digits),
        "SD": fmt_number(stats["sd"], digits),
        "95% HDI": fmt_interval(stats["hdi025"], stats["hdi975"], digits),
    }
    if unit:
        row["Unit"] = unit
    if beneficial_direction == "negative":
        row["Pr(Benefit)"] = fmt_percent(stats["p_lt_0"], 1)
    elif beneficial_direction == "positive":
        row["Pr(Benefit)"] = fmt_percent(stats["p_gt_0"], 1)
    return row


def _posterior_or_predictive_draws(idata: Any, var_name: str) -> np.ndarray | None:
    if "posterior_predictive" in idata and var_name in idata.posterior_predictive:
        return np.asarray(idata.posterior_predictive[var_name].values, dtype=float)
    if "posterior" in idata and var_name in idata.posterior:
        return np.asarray(idata.posterior[var_name].values, dtype=float)
    return None


def build_endpoint_definition_rules_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Definition": "Appendix E moderate/severe",
                "Window": "24 h rolling",
                "Rule summary": (
                    f"Severe if >= {endpoint_rules.SEVERE_LOOSE_COUNT_THRESHOLD} loose stools in 24 h "
                    f"or > {endpoint_rules.SEVERE_WEIGHT_THRESHOLD_ML:.0f} mL loose-stool weight in 24 h; "
                    f"moderate if 4-5 loose stools in 24 h or {endpoint_rules.MODERATE_WEIGHT_MIN_ML:.0f}-"
                    f"{endpoint_rules.MODERATE_WEIGHT_MAX_ML:.0f} mL loose-stool weight in 24 h, with fever >= 38C "
                    "or abdominal cramping overlap; dysentery if >= "
                    f"{endpoint_rules.DYSENTERY_COUNT_THRESHOLD} dysenteric loose stools in 24 h with the same qualifier."
                ),
            },
            {
                "Definition": "Appendix E any shigellosis",
                "Window": "48 h rolling",
                "Rule summary": (
                    f"Positive if diarrhea is present, defined as >= {endpoint_rules.ANY_SHIGELLOSIS_DIARRHEA_COUNT_THRESHOLD} loose stools "
                    f"and >= {endpoint_rules.ANY_SHIGELLOSIS_DIARRHEA_WEIGHT_THRESHOLD_ML:.0f} mL loose-stool weight in 48 h, or if any single loose stool is >= "
                    f"{endpoint_rules.ANY_SHIGELLOSIS_SINGLE_STOOL_THRESHOLD_ML:.0f} mL, or if confirmed fever >= 39C, or if dysentery is present in 48 h."
                ),
            },
            {
                "Definition": "MacLennan consensus",
                "Window": "24 h rolling",
                "Rule summary": (
                    f"Uses the same severe, moderate, and dysentery stool thresholds as Appendix E moderate/severe, but moderate and dysentery components require fever >= 38C, a Table 2 systemic-symptom overlap, or >= {endpoint_rules.EMESIS_EPISODES_THRESHOLD} emesis episodes in 24 h."
                ),
            },
            {
                "Definition": "Historical CVD any shigellosis",
                "Window": "24 h rolling",
                "Rule summary": (
                    "Positive if, within 24 h, there are >= 2 loose stools totaling >= "
                    f"{endpoint_rules.HISTORICAL_CVD_DIARRHEA_WEIGHT_THRESHOLD_ML:.0f} g, or a single loose stool > "
                    f"{endpoint_rules.HISTORICAL_CVD_SINGLE_STOOL_THRESHOLD_ML:.0f} g, or >= 1 dysenteric loose stool, or 2 oral temperatures >= "
                    f"{endpoint_rules.HISTORICAL_CVD_FEVER_THRESHOLD_F:.1f}F separated by at least "
                    f"{endpoint_rules.HISTORICAL_CVD_FEVER_MIN_GAP_MINUTES} min."
                ),
            },
            {
                "Definition": "Historical CVD severe shigellosis",
                "Window": "24 h rolling",
                "Rule summary": (
                    "Positive if, within 24 h, diarrhea criteria and dysentery are both present, with >= "
                    f"{endpoint_rules.HISTORICAL_CVD_SEVERE_LOOSE_COUNT_THRESHOLD} loose stools, and 2 oral temperatures >= "
                    f"{endpoint_rules.HISTORICAL_CVD_SEVERE_FEVER_THRESHOLD_F:.1f}F separated by at least "
                    f"{endpoint_rules.HISTORICAL_CVD_FEVER_MIN_GAP_MINUTES} min."
                ),
            },
        ]
    )


def build_endpoint_k_sensitivity_df(start: Path | None = None) -> pd.DataFrame:
    _ = start
    outputs_dir = publication_outputs_dir()
    settings = load_publication_settings(outputs_dir=outputs_dir)
    endpoint_specs = publication_endpoint_specs(settings=settings)
    return endpoint_duration_k_sensitivity_table(
        outputs_dir=outputs_dir,
        settings=settings,
        endpoint_specs=endpoint_specs,
    )


def publication_outputs_dir() -> Path:
    raw_outputs_dir = os.environ.get(OUTPUTS_DIR_ENV_VAR, "").strip()
    if not raw_outputs_dir:
        return resolve_outputs_dir()
    return resolve_outputs_dir(Path(raw_outputs_dir))


def publication_figure_output_dir(outputs_dir: Path) -> Path:
    raw_figure_dir = os.environ.get(PUBLICATION_FIGURE_DIR_ENV_VAR, "").strip()
    if raw_figure_dir:
        path = Path(raw_figure_dir)
        return path if path.is_absolute() else path
    return outputs_dir / "reports" / "publication" / "_generated_figures"


def require_results_artifacts(
    *,
    settings: Any,
    ts_primary: Any,
    endpoint_duration_summary_df: pd.DataFrame,
    endpoint_k_sensitivity_df: pd.DataFrame,
    validation_summary_bundle: dict[str, Any],
) -> None:
    if ts_primary is None:
        raise RuntimeError(
            "Missing timeseries_glm fit artifacts for the results report. "
            "Run `python -m shigactive fit-timeseries` before `python -m shigactive render-publications`."
        )
    if endpoint_duration_summary_df.empty or endpoint_duration_summary_df["status"].ne("available").any():
        raise RuntimeError(
            "Missing endpoint_cut_model fit artifacts for the results report. "
            "Run `python -m shigactive fit-endpoint-cut` before `python -m shigactive render-publications`."
        )
    prior_sensitivity_df = validation_summary_bundle.get("prior_sensitivity", pd.DataFrame())
    lopo_df = validation_summary_bundle.get("lopo", pd.DataFrame())
    validation_settings = settings.models.timeseries_glm.validation
    requires_prior_sensitivity = bool(validation_settings.prior_profiles)
    requires_lopo = bool(validation_settings.run_leave_one_participant_out)
    if (requires_prior_sensitivity and prior_sensitivity_df.empty) or (
        requires_lopo and lopo_df.empty
    ):
        raise RuntimeError(
            "Missing timeseries_glm validation artifacts for the results report. "
            "Run `python -m shigactive validate-timeseries` before `python -m shigactive render-publications`."
        )
    if endpoint_k_sensitivity_df.empty:
        raise RuntimeError(
            "Missing endpoint_cut_model validation artifacts for the results report. "
            "Run `python -m shigactive validate-endpoint-cut` before `python -m shigactive render-publications`."
        )


def save_publication_figure(
    fig: Figure,
    *,
    figure_dir: Path,
    stem: str,
) -> None:
    figure_dir.mkdir(parents=True, exist_ok=True)
    export_spec = PUBLICATION_FIGURE_EXPORT_SPECS.get(stem)
    original_size = tuple(fig.get_size_inches())
    if export_spec is not None:
        fig.set_size_inches(export_spec.width, export_spec.height, forward=True)
    svg_path = figure_dir / f"{stem}.svg"
    png_path = figure_dir / f"{stem}.png"
    tiff_path = figure_dir / f"{stem}.tiff"
    fig.savefig(svg_path, format="svg")
    fig.savefig(png_path, format="png")
    fig.savefig(
        tiff_path,
        format="tiff",
        dpi=export_spec.dpi if export_spec is not None else 300,
    )
    if export_spec is not None:
        fig.set_size_inches(*original_size, forward=True)


def publication_figure_title(key: str, default: str = "") -> str:
    return PUBLICATION_FIGURE_TITLES.get(key, default)


def central_interval_xlim(
    *,
    arrays: list[np.ndarray],
    lower_q: float = 0.005,
    upper_q: float = 0.995,
    pad_fraction: float = 0.04,
    include: float | None = None,
    include_pad_fraction: float = 0.0,
) -> tuple[float, float] | None:
    finite_arrays = []
    for values in arrays:
        flat = np.asarray(values, dtype=float).reshape(-1)
        flat = flat[np.isfinite(flat)]
        if flat.size > 0:
            finite_arrays.append(flat)
    if not finite_arrays:
        return None
    combined = np.concatenate(finite_arrays)
    lower = float(np.quantile(combined, lower_q))
    upper = float(np.quantile(combined, upper_q))
    if not np.isfinite(lower) or not np.isfinite(upper):
        return None
    if include is not None and np.isfinite(include):
        span = max(upper - lower, 1e-6)
        include_pad = include_pad_fraction * span
        lower = min(lower, include - include_pad)
        upper = max(upper, include + include_pad)
    if lower == upper:
        pad = max(abs(lower) * pad_fraction, 0.1)
        return (lower - pad, upper + pad)
    pad = (upper - lower) * pad_fraction
    return (lower - pad, upper + pad)


def publication_weight_xlim(
    *,
    observed: np.ndarray,
    replicated: np.ndarray,
) -> tuple[float, float] | None:
    return central_interval_xlim(
        arrays=[observed, replicated],
        lower_q=0.0,
        upper_q=0.995,
        pad_fraction=0.03,
    )


def full_range_xlim(
    *,
    arrays: list[np.ndarray],
    pad_fraction: float = 0.04,
) -> tuple[float, float] | None:
    finite_arrays = []
    for values in arrays:
        flat = np.asarray(values, dtype=float).reshape(-1)
        flat = flat[np.isfinite(flat)]
        if flat.size > 0:
            finite_arrays.append(flat)
    if not finite_arrays:
        return None
    combined = np.concatenate(finite_arrays)
    lower = float(np.min(combined))
    upper = float(np.max(combined))
    if lower == upper:
        pad = max(abs(lower) * pad_fraction, 0.1)
        return (lower - pad, upper + pad)
    pad = (upper - lower) * pad_fraction
    return (lower - pad, upper + pad)


def ensure_xlim_includes_value(
    xlim: tuple[float, float] | None,
    *,
    value: float = 0.0,
    pad_fraction: float = 0.03,
) -> tuple[float, float] | None:
    if xlim is None:
        return None
    lower, upper = xlim
    if not np.isfinite(lower) or not np.isfinite(upper):
        return None
    span = max(upper - lower, 1e-6)
    pad = max(span * pad_fraction, 1e-6)
    if value < lower:
        lower = value - pad
    if value > upper:
        upper = value + pad
    return (lower, upper)





def plot_publication_prior_posterior(
    *,
    idata: Any,
    var_names: list[str],
    backend: str = "matplotlib",
    kind: str = "kde",
) -> tuple[Any, Figure]:
    pc = azp.plot_prior_posterior(
        idata,
        var_names=var_names,
        backend=backend,
        kind=kind,
        visuals={"remove_axis": False},
    )
    pc.facet_map(labelled_y, text="Density")
    fig = plt.gcf()
    axes = list(fig.axes)
    for idx, var_name in enumerate(var_names):
        if idx >= len(axes):
            break
        if "prior" not in idata or var_name not in idata.prior or var_name not in idata.posterior:
            continue
        prior_draws = np.asarray(idata.prior[var_name].values, dtype=float).reshape(-1)
        posterior_draws = np.asarray(idata.posterior[var_name].values, dtype=float).reshape(-1)
        prior_draws = prior_draws[np.isfinite(prior_draws)]
        posterior_draws = posterior_draws[np.isfinite(posterior_draws)]
        if prior_draws.size == 0 or posterior_draws.size == 0:
            continue
        xlim = central_interval_xlim(arrays=[prior_draws, posterior_draws])
        if xlim is not None:
            axes[idx].set_xlim(*xlim)
    return pc, fig


def render_prior_posterior_panel(
    *,
    idata: Any,
    var_name: str,
    title: str,
    coord_name: str | None = None,
    coord_value: Any | None = None,
) -> Figure:
    panel_idata = idata
    if coord_name is not None:
        panel_idata = idata.sel({coord_name: [coord_value]})
    _, fig = plot_publication_prior_posterior(idata=panel_idata, var_names=[var_name])
    if fig.axes:
        fig.axes[0].set_title(title)
    return fig


def plot_publication_kde(
    *,
    draws: np.ndarray,
    var_name: str = "contrast",
    color: str = "#4c78a8",
) -> tuple[Any, Figure]:
    dataset = xr.Dataset(
        {
            var_name: xr.DataArray(
                np.asarray(draws, dtype=float).reshape(1, -1),
                dims=("chain", "draw"),
            )
        }
    )
    pc = az.plot_dist(
        dataset,
        var_names=[var_name],
        group="posterior",
        kind="kde",
        backend="matplotlib",
        visuals={"dist": {"color": color, "linewidth": 2.0, "alpha": 0.68}},
    )
    return pc, plt.gcf()


def render_publication_contrast_kde(
    *,
    draws: np.ndarray,
    xlabel: str,
    title: str | None = None,
    var_name: str = "contrast",
    color: str = "#4c78a8",
    kind: str = "kde",
    bins: int | None = None,
    xlim: tuple[float, float] | None = None,
    ylabel: str = "Density",
) -> Figure:
    dataset = xr.Dataset(
        {
            var_name: xr.DataArray(
                np.asarray(draws, dtype=float).reshape(1, -1),
                dims=("chain", "draw"),
            )
        }
    )
    plot_kwargs: dict[str, Any] = {
        "kind": kind,
        "backend": "matplotlib",
        "visuals": {
            "title": False,
            "remove_axis": False,
            "face": {"alpha": 0.68},
            "dist": {"color": color, "linewidth": 2.0, "alpha": 0.68},
        },
    }
    if kind == "hist" and bins is not None:
        plot_kwargs["stats"] = {"dist": {"bins": bins}}
    pc = azp.plot_dist(
        dataset,
        var_names=[var_name],
        group="posterior",
        **plot_kwargs,
    )
    pc.facet_map(labelled_y, text=ylabel)
    fig = plt.gcf()
    ax = fig.axes[0]
    ax.axvline(0.0, color="black", lw=1.0, ls="--")
    ax.set_xlabel(xlabel)
    ax.grid(False)
    if title:
        ax.set_title(title)
    if xlim is None:
        xlim = central_interval_xlim(
            arrays=[np.asarray(draws, dtype=float)],
            pad_fraction=0.08,
            include=0.0,
            include_pad_fraction=0.03,
        )
    xlim = ensure_xlim_includes_value(xlim, value=0.0, pad_fraction=0.03)
    if xlim is not None:
        ax.set_xlim(*xlim)
    return fig


def render_participant_severity_arm_figure(
    *,
    severity_participant_df: pd.DataFrame,
    arm_label: str,
    color: str,
    title: str,
) -> Figure | None:
    if severity_participant_df.empty:
        return None
    arm_df = severity_participant_df[severity_participant_df["arm"] == arm_label].copy()
    if arm_df.empty:
        return None
    day_labels = sorted(arm_df["study_day"].astype(int).unique().tolist())
    day_pos = np.arange(len(day_labels))
    participant_ids = sorted(arm_df["pid"].astype(int).unique().tolist())
    ncols = 6
    nrows = max(1, int(np.ceil(len(participant_ids) / ncols)))
    panel_title_fontsize = 14.0
    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(20, 3.0 * nrows),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    axes_flat = axes.reshape(-1)
    for panel_idx, pid in enumerate(participant_ids):
        ax = axes_flat[panel_idx]
        pid_df = arm_df[arm_df["pid"] == pid].sort_values("day_idx")
        participant_display_id = str(pid_df["participant_display_id"].iloc[0])
        ax.plot(day_pos, pid_df["mean"].to_numpy(dtype=float), color=color, lw=1.6)
        ax.fill_between(
            day_pos,
            pid_df["q025"].to_numpy(dtype=float),
            pid_df["q975"].to_numpy(dtype=float),
            color=color,
            alpha=0.18,
        )
        ax.axhline(0.0, color="black", lw=0.7, ls="--")
        ax.set_xticks(day_pos)
        ax.set_xticklabels([str(day_label) for day_label in day_labels], fontsize=7)
        ax.set_title(rf"$s_{{{participant_display_id}}}$", fontsize=panel_title_fontsize)
        row_idx = panel_idx // ncols
        col_idx = panel_idx % ncols
        if row_idx < nrows - 1:
            ax.set_xticklabels([])
        if col_idx == 0:
            ax.tick_params(axis="y", left=True, labelleft=True)
        else:
            ax.tick_params(axis="y", left=False, labelleft=False)
    for idx in range(len(participant_ids), len(axes_flat)):
        axes_flat[idx].axis("off")
    fig.suptitle(title, y=1.02, fontsize=14)
    fig.supxlabel("Study Day")
    fig.supylabel("Severity", x=0.01)
    plt.tight_layout()
    return fig


def render_mean_trajectory_figure(
    *,
    x: np.ndarray,
    line_vals: np.ndarray,
    low_vals: np.ndarray,
    high_vals: np.ndarray,
    day_labels: list[int],
    color: str,
    ylab: str,
    title: str,
    line_label: str,
    ci_label: str = "95% CrI",
) -> Figure:
    fig, ax = plt.subplots(layout="constrained")
    ax.plot(x, line_vals, color=color, lw=2.2)
    ax.fill_between(x, low_vals, high_vals, color=color, alpha=0.18)
    ax.axhline(0.0, color="black", lw=1.0, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels([str(day_label) for day_label in day_labels])
    ax.set_xlabel("Study Day")
    ax.set_ylabel(ylab)
    ax.set_title(title)
    handles = [
        Line2D([0], [0], color=color, lw=2.2, label=line_label),
        Patch(facecolor=color, alpha=0.18, edgecolor="none", label=ci_label),
    ]
    ax.legend(handles=handles, frameon=True)
    return fig


def render_severity_trajectory_figure(
    *,
    severity_trajectory_df: pd.DataFrame,
) -> Figure | None:
    if severity_trajectory_df.empty:
        return None
    control_df = severity_trajectory_df[severity_trajectory_df["arm"] == "Control"].copy()
    treatment_df = severity_trajectory_df[severity_trajectory_df["arm"] == "Treatment"].copy()
    if control_df.empty or treatment_df.empty:
        return None
    x = np.arange(control_df.shape[0])
    fig, ax = plt.subplots(figsize=(8.8, 4.4), layout="constrained")
    ax.plot(x, control_df["mean"], color="#4c78a8", lw=2.2)
    ax.fill_between(x, control_df["q025"], control_df["q975"], color="#4c78a8", alpha=0.18)
    ax.plot(x, treatment_df["mean"], color="#f58518", lw=2.2)
    ax.fill_between(x, treatment_df["q025"], treatment_df["q975"], color="#f58518", alpha=0.18)
    ax.axhline(0.0, color="black", lw=1.0, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels([str(day_label) for day_label in control_df["study_day"].astype(int).tolist()])
    ax.set_xlabel("Study Day")
    ax.set_ylabel("Severity")
    ax.set_title("Severity Trajectory")
    ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.35)
    ax.legend(
        handles=[
            Line2D([0], [0], color="#4c78a8", lw=2.2, label="Placebo Mean"),
            Line2D([0], [0], color="#f58518", lw=2.2, label="Treatment Mean"),
            Patch(facecolor="#808080", alpha=0.18, edgecolor="none", label="95% CrI"),
        ],
        frameon=True,
    )
    return fig

def render_treatment_effect_trajectory_figure(
    *,
    trajectory_results_df: pd.DataFrame,
) -> Figure | None:
    if trajectory_results_df.empty:
        return None
    x = np.arange(trajectory_results_df.shape[0])
    color = "#4c78a8"
    fig, ax = plt.subplots(figsize=(8.8, 4.4), layout="constrained")
    ax.plot(x, trajectory_results_df["mean"], color=color, lw=2.2)
    ax.fill_between(x, trajectory_results_df["q025"], trajectory_results_df["q975"], color=color, alpha=0.18)
    ax.axhline(0.0, color="black", lw=1.0, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels([str(day_label) for day_label in trajectory_results_df["study_day"].astype(int).tolist()])
    ax.set_xlabel("Study Day")
    ax.set_ylabel("Difference in Severity")
    ax.set_title("Treatment Effects")
    ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.35)
    ax.legend(
        handles=[
            Line2D([0], [0], color=color, lw=2.2, label="Estimated Effect"),
            Patch(facecolor=color, alpha=0.18, edgecolor="none", label="95% CrI"),
        ],
        frameon=True,
    )
    return fig


def build_results_context(start: Path | None = None, *, require_artifacts: bool = True) -> dict[str, Any]:
    _ = start
    outputs_dir = publication_outputs_dir()
    pd.set_option("display.max_colwidth", None)
    settings = load_publication_settings(outputs_dir=outputs_dir)
    endpoint_specs = publication_endpoint_specs(settings=settings)
    endpoint_bundles = safe_load_endpoint_duration_bundles(
        outputs_dir=outputs_dir,
        endpoint_specs=endpoint_specs,
        output_suffix="",
    )
    endpoint_duration_summary_df = endpoint_duration_summary_table(
        endpoint_bundles=endpoint_bundles
    )
    endpoint_k_sensitivity_df = endpoint_duration_k_sensitivity_table(
        outputs_dir=outputs_dir,
        settings=settings,
        endpoint_specs=endpoint_specs,
    )

    timeseries_fit_payload = safe_load_timeseries_fits(outputs_dir=outputs_dir)
    timeseries_fits = timeseries_fit_payload["fits"]
    ts_primary = timeseries_fits.get("primary")
    validation_summary_bundle = build_timeseries_glm_validation_summaries(outputs_dir=outputs_dir)

    if require_artifacts:
        require_results_artifacts(
            settings=settings,
            ts_primary=ts_primary,
            endpoint_duration_summary_df=endpoint_duration_summary_df,
            endpoint_k_sensitivity_df=endpoint_k_sensitivity_df,
            validation_summary_bundle=validation_summary_bundle,
        )

    configure_arviz_plot_style()
    publication_figure_dir = publication_figure_output_dir(outputs_dir)

    context: dict[str, Any] = {
        "np": np,
        "pd": pd,
        "plt": plt,
        "az": az,
        "azp": azp,
        "plot_ppc_kinds": plot_ppc_kinds,
        "plot_ppc_pava": plot_ppc_pava,
        "plot_ppc_rootogram": plot_ppc_rootogram,
        "plot_trace": plot_trace,
        "publication_figure_title": publication_figure_title,
        "plot_publication_kde": plot_publication_kde,
        "plot_publication_prior_posterior": plot_publication_prior_posterior,
        "render_mean_trajectory_figure": render_mean_trajectory_figure,
        "render_participant_severity_arm_figure": render_participant_severity_arm_figure,
        "render_publication_contrast_kde": render_publication_contrast_kde,
        "render_prior_posterior_panel": render_prior_posterior_panel,
        "render_severity_trajectory_figure": render_severity_trajectory_figure,
        "render_treatment_effect_trajectory_figure": render_treatment_effect_trajectory_figure,
        "publication_weight_xlim": publication_weight_xlim,
        "central_interval_xlim": central_interval_xlim,
        "full_range_xlim": full_range_xlim,
        "repo_root": PROJECT_ROOT,
        "outputs_dir": outputs_dir,
        "publication_figure_dir": publication_figure_dir,
        "settings": settings,
        "save_publication_figure": save_publication_figure,
        "endpoint_specs": endpoint_specs,
        "endpoint_bundles": endpoint_bundles,
            "endpoint_duration_summary_df": endpoint_duration_summary_df,
            "endpoint_k_sensitivity_df": endpoint_k_sensitivity_df,
        "timeseries_fits": timeseries_fits,
        "ts_primary": ts_primary,
        "validation_summary_bundle": validation_summary_bundle,
        "endpoint_contrast_draws": endpoint_contrast_draws,
        "posterior_predictive_1d": posterior_predictive_1d,
        "run_diagnose": run_diagnose,
        "diagnostics_tables": diagnostics_tables,
        "_fmt_number": fmt_number,
        "_fmt_percent": fmt_percent,
        "_fmt_interval": fmt_interval,
        "participant_count": None,
        "control_count": None,
        "treatment_count": None,
        "trajectory_results_df": pd.DataFrame(),
        "severity_trajectory_df": pd.DataFrame(),
        "severity_treatment_summary_df": pd.DataFrame(),
        "severity_arm_summary_df": pd.DataFrame(),
        "timeseries_placebo_summary_df": pd.DataFrame(),
        "timeseries_treatment_summary_df": pd.DataFrame(),
        "timeseries_contrast_summary_df": pd.DataFrame(),
        "endpoint_duration_extended_df": pd.DataFrame(),
        "endpoint_duration_contrast_summary_df": pd.DataFrame(),
        "severity_participant_df": pd.DataFrame(),
        "endpoint_parameter_df": pd.DataFrame(),
        "prior_sensitivity_df": pd.DataFrame(),
        "lopo_df": pd.DataFrame(),
        "primary_parameter_full_df": pd.DataFrame(),
        "prior_sensitivity_max_dev": None,
        "lopo_max_dev": None,
        "ts_pp_vars": set(),
        "pbo_obs_day": [],
        "tx_obs_day": [],
        "pbo_obs_event": [],
        "tx_obs_event": [],
        "pbo_obs_weight": [],
        "tx_obs_weight": [],
        "pbo_obs_cfu": [],
        "pbo_obs_ss_plate": [],
        "tx_obs_ss_plate": [],
        "pbo_obs_mac_plate": [],
        "tx_obs_mac_plate": [],
        "tx_obs_cfu": [],
        "modsev_result": {},
        "any_result": {},
        "maclennan_result": {},
        "primary_idata": None,
        "parameter_summaries": {
            key: empty_stats()
            for key in [
                "severity_smoothing",
                "severity_sigma",
                "day_residual_sigma",
                "categorical_stool_loading",
                "dysentery_loading",
                "w_load",
                "w_shape",
                "cfu_load",
                "beta_direct",
                "beta_enrich",
                "stool_count_intercept",
            ]
        },
    }

    if ts_primary is None:
        return context

    primary_bundle = ts_primary["bundle"]
    primary_idata = primary_bundle["idata"]
    primary_data = primary_bundle["data"]
    primary_summary_df = primary_bundle["summary"]
    primary_day_labels = np.asarray(primary_data["day_raw_values"], dtype=int)
    primary_treatment = np.asarray(primary_data["treatment"], dtype=int)
    participant_count = int(primary_data["N"])
    control_count = int(primary_data["N_control"])
    treatment_count = int(primary_data["N_treatment"])
    primary_te_draws = np.asarray(primary_idata.posterior["treatment_effects_full"].values)
    primary_te_draws = primary_te_draws.reshape(-1, primary_te_draws.shape[-1])
    primary_severity_bundle = build_severity_participant_draws(
        idata=primary_idata,
        data=primary_data,
    )
    primary_severity_draws = np.asarray(
        primary_severity_bundle["severity_participant_draws"],
        dtype=float,
    )
    control_mean_draws = np.asarray(
        primary_severity_bundle["severity_control_mean_draws"],
        dtype=float,
    )
    treatment_mean_draws = np.asarray(
        primary_severity_bundle["severity_treatment_mean_draws"],
        dtype=float,
    )

    trajectory_rows = []
    for day_idx, day_label in enumerate(primary_day_labels):
        stats = summarize_draws(primary_te_draws[:, day_idx])
        trajectory_rows.append(
            {
                "study_day": int(day_label),
                "mean": stats["mean"],
                "q025": stats["q025"],
                "q975": stats["q975"],
                "pd": stats["pd"],
            }
        )
    trajectory_results_df = pd.DataFrame(trajectory_rows)

    severity_rows = []
    placebo_mask = primary_treatment == 0
    active_mask = primary_treatment == 1
    for day_idx, day_label in enumerate(primary_day_labels):
        for arm_label, arm_draws in [
            ("Control", control_mean_draws[:, day_idx]),
            ("Treatment", treatment_mean_draws[:, day_idx]),
        ]:
            stats = summarize_draws(arm_draws)
            severity_rows.append(
                {
                    "study_day": int(day_label),
                    "arm": arm_label,
                    "mean": stats["mean"],
                    "q025": stats["q025"],
                    "q975": stats["q975"],
                }
            )
    severity_trajectory_df = pd.DataFrame(severity_rows)

    participant_pid_values = np.asarray(
        primary_data.get("participant_pid_values", []),
        dtype=int,
    )
    if participant_pid_values.shape[0] != participant_count:
        participant_pid_values = np.arange(1, participant_count + 1, dtype=int)
    participant_display_ids = participant_pid_values.astype(object)
    try:
        study_dataset = load_shigactive_study_dataset(
            outputs_dir=outputs_dir,
            variant=str(primary_bundle["metadata"].get("variant", "adjud")),
        )
        participants_df = study_dataset.participants.copy()
        if {"pid", "itx_id"}.issubset(participants_df.columns):
            itx_lookup = {
                int(pid): str(itx_id)
                for pid, itx_id in zip(
                    pd.to_numeric(participants_df["pid"], errors="coerce"),
                    participants_df["itx_id"],
                    strict=False,
                )
                if pd.notna(pid) and pd.notna(itx_id)
            }
            participant_display_ids = np.asarray(
                [itx_lookup.get(int(pid), str(pid)) for pid in participant_pid_values],
                dtype=object,
            )
    except Exception:
        participant_display_ids = np.asarray(
            [str(pid) for pid in participant_pid_values],
            dtype=object,
        )

    severity_participant_rows = []
    for pid in range(1, participant_count + 1):
        participant_display_id = str(participant_display_ids[pid - 1])
        for day_idx, day_label in enumerate(primary_day_labels):
            draws = primary_severity_draws[:, day_idx, pid - 1]
            severity_participant_rows.append(
                {
                    "pid": pid,
                    "participant_display_id": participant_display_id,
                    "arm": "Treatment" if int(primary_treatment[pid - 1]) == 1 else "Control",
                    "study_day": int(day_label),
                    "day_idx": int(day_idx),
                    "mean": float(np.mean(draws)),
                    "q025": float(np.quantile(draws, 0.025)),
                    "q975": float(np.quantile(draws, 0.975)),
                }
            )
    severity_participant_df = pd.DataFrame(severity_participant_rows)

    def _obs_indices(pid_array: np.ndarray, pids_to_keep: np.ndarray) -> list[int]:
        keep = set(int(v) for v in np.asarray(pids_to_keep, dtype=int).tolist())
        return [i + 1 for i, pid in enumerate(np.asarray(pid_array, dtype=int)) if int(pid) in keep]

    def _plate_indices_for_group(
        plate_sample_idx: np.ndarray,
        cfu_pid: np.ndarray,
        pids_to_keep: np.ndarray,
    ) -> list[int]:
        if plate_sample_idx.size == 0 or cfu_pid.size == 0:
            return []
        keep = set(int(v) for v in np.asarray(pids_to_keep, dtype=int).tolist())
        out: list[int] = []
        for i, sample_idx in enumerate(np.asarray(plate_sample_idx, dtype=int).tolist(), start=1):
            local_sample = int(sample_idx)
            if local_sample < 1 or local_sample > cfu_pid.shape[0]:
                continue
            pid = int(cfu_pid[local_sample - 1])
            if pid in keep:
                out.append(i)
        return out

    ts_pp_vars = set(primary_idata.posterior_predictive.data_vars) if "posterior_predictive" in primary_idata else set()
    if "posterior" in primary_idata:
        ts_pp_vars |= set(primary_idata.posterior.data_vars)

    severity_treatment_summary_df = pd.DataFrame(
        [
            {
                "Study day": int(row["study_day"]),
                **{
                    key: value
                    for key, value in _fmt_stats_row(
                        label=f"Day {int(row['study_day'])}",
                        draws=primary_te_draws[:, day_idx],
                        unit="latent severity difference",
                        digits=2,
                        beneficial_direction="negative",
                    ).items()
                    if key != "Quantity"
                },
            }
            for day_idx, row in trajectory_results_df.reset_index(drop=True).iterrows()
        ]
    )

    severity_arm_rows = []
    for day_idx, day_label in enumerate(primary_day_labels):
        for arm_label, arm_draws in [
            ("Placebo", control_mean_draws[:, day_idx]),
            ("Treatment", treatment_mean_draws[:, day_idx]),
        ]:
            row = _fmt_stats_row(
                label=f"{arm_label}, day {int(day_label)}",
                draws=arm_draws,
                unit="latent severity",
                digits=2,
            )
            row["Study day"] = int(day_label)
            row["Arm"] = arm_label
            severity_arm_rows.append(row)
    severity_arm_summary_df = pd.DataFrame(severity_arm_rows)

    timeseries_placebo_rows = []
    timeseries_treatment_rows = []
    timeseries_contrast_rows = []

    def _add_timeseries_rows(
        label: str,
        stem: str,
        unit: str,
        digits: int = 2,
        scale: float = 1.0,
    ) -> None:
        control_draws = _posterior_or_predictive_draws(primary_idata, f"marg_{stem}_control")
        treatment_draws = _posterior_or_predictive_draws(primary_idata, f"marg_{stem}_treatment")
        contrast_draws = _posterior_or_predictive_draws(primary_idata, f"marg_{stem}_contrast")
        if control_draws is None or treatment_draws is None or contrast_draws is None:
            return
        timeseries_placebo_rows.append(
            _fmt_stats_row(
                label=label,
                draws=np.asarray(control_draws, dtype=float).reshape(-1) * scale,
                unit=unit,
                digits=digits,
            )
        )
        timeseries_treatment_rows.append(
            _fmt_stats_row(
                label=label,
                draws=np.asarray(treatment_draws, dtype=float).reshape(-1) * scale,
                unit=unit,
                digits=digits,
            )
        )
        timeseries_contrast_rows.append(
            _fmt_stats_row(
                label=label,
                draws=np.asarray(contrast_draws, dtype=float).reshape(-1) * scale,
                unit=unit,
                digits=digits,
                beneficial_direction="negative",
            )
        )

    LOG10_SCALE = 1.0 / np.log(10.0)
    for day_idx, day_label in enumerate(primary_day_labels):
        label = f"Latent severity, day {int(day_label)}"
        timeseries_placebo_rows.append(
            _fmt_stats_row(
                label=label,
                draws=control_mean_draws[:, day_idx],
                unit="latent severity",
                digits=2,
            )
        )
        timeseries_treatment_rows.append(
            _fmt_stats_row(
                label=label,
                draws=treatment_mean_draws[:, day_idx],
                unit="latent severity",
                digits=2,
            )
        )
        timeseries_contrast_rows.append(
            _fmt_stats_row(
                label=label,
                draws=primary_te_draws[:, day_idx],
                unit="latent severity difference",
                digits=2,
                beneficial_direction="negative",
            )
        )
    contrast_specs = [
        ("Total loose stools", "loose_stools", "loose stools", 2, 1.0),
        ("Peak daily loose stools", "peak_loose_stools", "loose stools", 2, 1.0),
        ("Total dysenteric stools", "dysenteric_stools", "dysenteric stools", 2, 1.0),
        ("Total stool weight", "total_stool_weight", "g", 1, 1.0),
        ("Peak daily stool weight", "peak_stool_weight", "g", 1, 1.0),
        ("Mean shedding burden", "mean_log_cfu", "log10 CFU/g", 2, LOG10_SCALE),
        ("Peak shedding burden", "peak_log_cfu", "log10 CFU/g", 2, LOG10_SCALE),
    ]
    for label, stem, unit, digits, scale in contrast_specs:
        _add_timeseries_rows(label, stem, unit, digits=digits, scale=scale)
    timeseries_placebo_summary_df = pd.DataFrame(timeseries_placebo_rows)
    timeseries_treatment_summary_df = pd.DataFrame(timeseries_treatment_rows)
    timeseries_contrast_summary_df = pd.DataFrame(timeseries_contrast_rows)

    def _valid_coord_labels(dim_name: str) -> set[int]:
        for group_name in ["posterior_predictive", "observed_data"]:
            group = getattr(primary_idata, group_name, None)
            if group is None or dim_name not in group.coords:
                continue
            return set(int(v) for v in np.asarray(group.coords[dim_name].values).tolist())
        return set()

    def _sanitize_obs_indices(indices: list[int], dim_name: str) -> list[int]:
        valid = _valid_coord_labels(dim_name)
        if not valid:
            return indices
        return [idx for idx in indices if idx in valid]

    placebo_pids = np.where(placebo_mask)[0] + 1
    treatment_pids = np.where(active_mask)[0] + 1
    pbo_obs_day = _sanitize_obs_indices(_obs_indices(primary_data["stool_day_pid"], placebo_pids), "observation_day")
    tx_obs_day = _sanitize_obs_indices(_obs_indices(primary_data["stool_day_pid"], treatment_pids), "observation_day")
    pbo_obs_event = _sanitize_obs_indices(_obs_indices(primary_data["stool_event_pid"], placebo_pids), "observation_event")
    tx_obs_event = _sanitize_obs_indices(_obs_indices(primary_data["stool_event_pid"], treatment_pids), "observation_event")
    pbo_obs_weight = _sanitize_obs_indices(_obs_indices(primary_data["weight_obs_pid"], placebo_pids), "observation_weight")
    tx_obs_weight = _sanitize_obs_indices(_obs_indices(primary_data["weight_obs_pid"], treatment_pids), "observation_weight")
    pbo_obs_cfu = _sanitize_obs_indices(_obs_indices(primary_data["cfu_sample_pid"], placebo_pids), "observation_cfu")
    tx_obs_cfu = _sanitize_obs_indices(_obs_indices(primary_data["cfu_sample_pid"], treatment_pids), "observation_cfu")
    plate_sample = np.asarray(primary_data.get("plate_sample", []), dtype=int)
    agar_is_ss = np.asarray(primary_data.get("agar_is_ss", []), dtype=int)
    ss_plate_sample = plate_sample[agar_is_ss == 1]
    mac_plate_sample = plate_sample[agar_is_ss == 0]
    cfu_sample_pid = np.asarray(primary_data.get("cfu_sample_pid", []), dtype=int)
    pbo_obs_ss_plate = _sanitize_obs_indices(
        _plate_indices_for_group(ss_plate_sample, cfu_sample_pid, placebo_pids),
        "ss_plate",
    )
    tx_obs_ss_plate = _sanitize_obs_indices(
        _plate_indices_for_group(ss_plate_sample, cfu_sample_pid, treatment_pids),
        "ss_plate",
    )
    pbo_obs_mac_plate = _sanitize_obs_indices(
        _plate_indices_for_group(mac_plate_sample, cfu_sample_pid, placebo_pids),
        "mac_plate",
    )
    tx_obs_mac_plate = _sanitize_obs_indices(
        _plate_indices_for_group(mac_plate_sample, cfu_sample_pid, treatment_pids),
        "mac_plate",
    )

    parameter_summaries = context["parameter_summaries"]
    selected_parameter_specs = [
        ("Latent severity", "severity_smoothing", "Severity smoothing scale", "Larger values imply greater day-to-day movement in the population severity trajectory.", None),
        ("Latent severity", "severity_sigma", "Participant-level severity dispersion", "This parameter quantifies between-participant heterogeneity around the population trajectory.", None),
        ("Latent severity", "day_residual_sigma", "Participant-day severity dispersion", "This parameter quantifies within-participant day-to-day residual variability in latent severity.", None),
        ("Stool count", "stool_count_intercept", "Baseline loose-stool log-rate", "At the latent severity anchor, the implied expected loose-stool count per modeled day is low.", np.exp),
        ("Stool grade", "categorical_stool_loading", "Severity loading for stool grade", "Positive values indicate that increasing latent severity shifts stool-grade mass toward worse categories.", None),
        ("Dysentery", "dysentery_loading", "Severity loading for dysentery odds", "On the odds-ratio scale, this parameter gives the multiplicative change in dysentery odds per one-unit increase in latent severity.", np.exp),
        ("Stool weight", "w_load", "Severity loading for expected stool weight", "On the ratio scale, this parameter gives the multiplicative change in expected stool weight per one-unit increase in latent severity.", np.exp),
        ("Stool weight", "w_shape", "Gamma shape parameter for stool weight", "Larger values indicate less residual dispersion around the mean stool-weight model.", None),
        ("Microbiology", "cfu_load", "Severity loading for latent log CFU burden", "Positive values indicate higher latent severity is associated with higher latent SS-scale microbiological burden.", None),
        ("Microbiology", "beta_direct", "Direct-growth odds ratio per log-burden unit", "On the odds-ratio scale, values above 1 indicate higher direct-culture positivity with higher latent burden.", np.exp),
        ("Microbiology", "beta_enrich", "Enrichment-growth odds ratio per log-burden unit", "On the odds-ratio scale, values above 1 indicate higher enrichment positivity with higher latent burden.", np.exp),
    ]
    for _, var_name, _, _, transform in selected_parameter_specs:
        draws = scalar_posterior_draws(primary_idata, var_name)
        stats = summarize_draws(transform(draws) if transform is not None else draws)
        parameter_summaries[var_name] = stats

    full_parameter_rows = []
    full_parameter_specs = [
        ("Latent severity", "stool_count_intercept", "Loose-stool count intercept", np.exp, "Expected loose-stool count at the latent anchor"),
        ("Latent severity", "severity_sigma", "Participant-level severity dispersion", None, "Participant-level latent variability"),
        ("Latent severity", "severity_smoothing", "Severity smoothing scale", None, "Scale of population trajectory increments"),
        ("Latent severity", "day_residual_sigma", "Participant-day severity dispersion", None, "Within-participant day-specific latent variability"),
        ("Stool grade", "categorical_stool_loading", "Stool-grade severity loading", None, "Shift toward worse grade with increasing severity"),
        ("Stool grade", "cutpoints[1]", "Stool-grade cutpoint 1", None, "Lower stool-grade threshold"),
        ("Stool grade", "cutpoints[2]", "Stool-grade cutpoint 2", None, "Upper stool-grade threshold"),
        ("Dysentery", "dysentery_intercept", "Dysentery intercept", None, "Baseline dysentery log-odds"),
        ("Dysentery", "dysentery_loading", "Dysentery severity loading", np.exp, "Odds ratio per one-unit increase in severity"),
        ("Stool weight", "w_int", "Stool-weight intercept", np.exp, "Expected stool weight at the latent anchor"),
        ("Stool weight", "w_load", "Stool-weight severity loading", np.exp, "Mean ratio per one-unit increase in severity"),
        ("Stool weight", "w_shape", "Stool-weight Gamma shape", None, "Residual dispersion parameter"),
        ("Microbiology", "cfu_int", "Latent CFU intercept", None, "Baseline latent SS-scale burden"),
        ("Microbiology", "cfu_load", "Latent CFU severity loading", None, "Increase in latent burden with severity"),
        ("Microbiology", "cfu_sample_sigma", "CFU sample-level SD", None, "Residual sample-to-sample variability"),
        ("Microbiology", "conversion_factor", "MAC conversion factor", None, "Shift from SS to MAC expected count scale"),
        ("Microbiology", "alpha_direct", "Direct-growth intercept", None, "Baseline direct-growth log-odds"),
        ("Microbiology", "beta_direct", "Direct-growth burden coefficient", np.exp, "Odds ratio per one-unit increase in latent burden"),
        ("Microbiology", "alpha_enrich", "Enrichment-growth intercept", None, "Baseline enrichment-growth log-odds"),
        ("Microbiology", "beta_enrich", "Enrichment-growth burden coefficient", np.exp, "Odds ratio per one-unit increase in latent burden"),
    ]
    for idx, day_label in enumerate(primary_day_labels[2:], start=1):
        full_parameter_specs.append(("Treatment trajectory", f"treatment_effects[{idx}]", f"ITT treatment effect at study day {int(day_label)}", None, "Day-specific randomized-arm contrast on latent severity"))
    for idx, day_label in enumerate(primary_day_labels, start=1):
        full_parameter_specs.append(("Population trajectory", f"severity_mean[{idx}]", f"Population severity mean at study day {int(day_label)}", None, "Centered latent severity trajectory mean"))
    for section_label, row_name, display_name, transform, interpretation in full_parameter_specs:
        if row_name not in primary_summary_df.index:
            continue
        row = primary_summary_df.loc[row_name]
        posterior_draws = summary_posterior_draws(primary_idata, row_name)
        posterior_stats = summarize_draws(posterior_draws) if posterior_draws is not None else None
        transformed_text = ""
        if transform is not None and posterior_draws is not None:
            tstats = summarize_draws(transform(posterior_draws))
            transformed_text = f"{fmt_number(tstats['mean'], 2)} {fmt_interval(tstats['q025'], tstats['q975'], 2)}"
        full_parameter_rows.append(
            {
                "Submodel": section_label,
                "Parameter": display_name,
                "Posterior mean": fmt_number(row["Mean"], 2),
                "95% CrI": fmt_interval(
                    posterior_stats["q025"] if posterior_stats is not None else None,
                    posterior_stats["q975"] if posterior_stats is not None else None,
                    2,
                ),
                "Transformed summary": transformed_text,
                "Interpretation": interpretation,
            }
        )
    primary_parameter_full_df = pd.DataFrame(full_parameter_rows)

    endpoint_results_by_definition = {}
    for spec in endpoint_specs:
        endpoint_definition = spec["definition"]
        payload = endpoint_bundles.get(endpoint_definition, {})
        bundle = payload.get("bundle")
        if bundle is None:
            continue
        duration_summary = bundle.get("duration_summary", {}).get("duration_posterior_summaries", {})
        posterior_summary = bundle.get("posterior_summary", {}).get("posterior_summaries", {})
        endpoint_results_by_definition[endpoint_definition] = {
            "label": spec["full_label"],
            "placebo": duration_summary.get("duration_mean_placebo", {}),
            "treatment": duration_summary.get("duration_mean_treatment", {}),
            "contrast": duration_summary.get("duration_mean_contrast", {}),
            "alpha_on_control": posterior_summary.get("alpha_on_control", {}),
            "beta_on": posterior_summary.get("beta_on", {}),
            "alpha_off_control": posterior_summary.get("alpha_off_control", {}),
            "beta_off": posterior_summary.get("beta_off", {}),
            "delta_alpha_on_treatment": posterior_summary.get("delta_alpha_on_treatment", {}),
            "delta_alpha_off_treatment": posterior_summary.get("delta_alpha_off_treatment", {}),
        }

    endpoint_parameter_rows = []
    for endpoint_result in endpoint_results_by_definition.values():
        endpoint_parameter_rows.append(
            {
                "Endpoint": endpoint_result["label"],
                "alpha_on_control": fmt_number(endpoint_result.get("alpha_on_control", {}).get("mean"), 2),
                "alpha_on_control 95% CrI": fmt_interval(endpoint_result.get("alpha_on_control", {}).get("q025"), endpoint_result.get("alpha_on_control", {}).get("q975"), 2),
                "delta_alpha_on_treatment": fmt_number(endpoint_result.get("delta_alpha_on_treatment", {}).get("mean"), 2),
                "delta_alpha_on_treatment 95% CrI": fmt_interval(endpoint_result.get("delta_alpha_on_treatment", {}).get("q025"), endpoint_result.get("delta_alpha_on_treatment", {}).get("q975"), 2),
                "Onset severity coefficient": fmt_number(endpoint_result["beta_on"].get("mean"), 2),
                "Onset 95% CrI": fmt_interval(endpoint_result["beta_on"].get("q025"), endpoint_result["beta_on"].get("q975"), 2),
                "alpha_off_control": fmt_number(endpoint_result.get("alpha_off_control", {}).get("mean"), 2),
                "alpha_off_control 95% CrI": fmt_interval(endpoint_result.get("alpha_off_control", {}).get("q025"), endpoint_result.get("alpha_off_control", {}).get("q975"), 2),
                "delta_alpha_off_treatment": fmt_number(endpoint_result.get("delta_alpha_off_treatment", {}).get("mean"), 2),
                "delta_alpha_off_treatment 95% CrI": fmt_interval(endpoint_result.get("delta_alpha_off_treatment", {}).get("q025"), endpoint_result.get("delta_alpha_off_treatment", {}).get("q975"), 2),
                "Offset severity coefficient": fmt_number(endpoint_result["beta_off"].get("mean"), 2),
                "Offset 95% CrI": fmt_interval(endpoint_result["beta_off"].get("q025"), endpoint_result["beta_off"].get("q975"), 2),
                "Duration contrast (h)": fmt_number(endpoint_result["contrast"].get("mean"), 1),
                "Duration 95% CrI (h)": fmt_interval(endpoint_result["contrast"].get("q025"), endpoint_result["contrast"].get("q975"), 1),
            }
        )
    endpoint_parameter_df = pd.DataFrame(endpoint_parameter_rows)

    endpoint_duration_contrast_rows = []
    for spec in endpoint_specs:
        endpoint_definition = spec["definition"]
        payload = endpoint_bundles.get(endpoint_definition, {})
        bundle = payload.get("bundle")
        if bundle is None:
            continue
        duration_draws = bundle.get("duration_draws")
        if duration_draws is None:
            continue
        if "duration_mean_contrast" not in duration_draws:
            continue
        row = _fmt_stats_row(
            label="Treatment-minus-placebo duration contrast",
            draws=duration_draws["duration_mean_contrast"].to_numpy(dtype=float),
            unit="hours",
            digits=1,
            beneficial_direction="negative",
        )
        endpoint_duration_contrast_rows.append({"Endpoint": spec["full_label"], **row})
    endpoint_duration_contrast_summary_df = pd.DataFrame(endpoint_duration_contrast_rows)
    endpoint_duration_extended_df = endpoint_duration_contrast_summary_df

    prior_sensitivity_curve_df = validation_summary_bundle.get("prior_sensitivity", pd.DataFrame()).copy()
    lopo_effect_df = validation_summary_bundle.get("lopo", pd.DataFrame()).copy()
    prior_sensitivity_df = pd.DataFrame()
    lopo_df = pd.DataFrame()
    prior_sensitivity_max_dev = None
    lopo_max_dev = None
    baseline_mean = primary_te_draws.mean(axis=0)
    if not prior_sensitivity_curve_df.empty:
        prior_rows = []
        for _, profile_df in prior_sensitivity_curve_df.groupby("prior_profile", sort=True):
            fit_mean = profile_df.sort_values("study_day")["mean"].to_numpy(dtype=float)
            max_abs_delta = float(np.max(np.abs(fit_mean - baseline_mean)))
            prior_profile = str(profile_df["prior_profile"].iloc[0])
            prior_mean = profile_df["prior_treatment_effect_mean"].iloc[0]
            prior_rows.append(
                {
                    "Prior profile": prior_profile,
                    "Prior treatment-effect mean": fmt_number(prior_mean, 2),
                    "Maximum absolute day-level deviation from baseline": fmt_number(max_abs_delta, 2),
                }
            )
        prior_sensitivity_df = pd.DataFrame(prior_rows)
        if not prior_sensitivity_df.empty:
            prior_sensitivity_max_dev = float(pd.to_numeric(prior_sensitivity_df["Maximum absolute day-level deviation from baseline"], errors="coerce").max())

    if not lopo_effect_df.empty:
        lopo_rows = []
        for _, row in lopo_effect_df.sort_values("excluded_pid").iterrows():
            excluded_pid = row.get("excluded_pid", "")
            lopo_rows.append(
                {
                    "Excluded participant": str(excluded_pid),
                    "Posterior mean": fmt_number(row.get("mean", np.nan), 2),
                    "95% CrI": fmt_interval(row.get("q025", np.nan), row.get("q975", np.nan), 2),
                }
            )
        lopo_df = pd.DataFrame(lopo_rows)

    modsev_result = endpoint_results_by_definition.get("appendix_e_moderate_to_severe", {})
    any_result = endpoint_results_by_definition.get("appendix_e_any", {})
    maclennan_result = endpoint_results_by_definition.get("any3_maclennan", {})
    for endpoint_result in [modsev_result, any_result, maclennan_result]:
        endpoint_result.setdefault("placebo", empty_stats())
        endpoint_result.setdefault("treatment", empty_stats())
        endpoint_result.setdefault("contrast", empty_stats())

    context.update(
        {
            "participant_count": participant_count,
            "control_count": control_count,
            "treatment_count": treatment_count,
            "trajectory_results_df": trajectory_results_df,
            "severity_trajectory_df": severity_trajectory_df,
            "severity_treatment_summary_df": severity_treatment_summary_df,
            "severity_arm_summary_df": severity_arm_summary_df,
            "timeseries_placebo_summary_df": timeseries_placebo_summary_df,
            "timeseries_treatment_summary_df": timeseries_treatment_summary_df,
            "timeseries_contrast_summary_df": timeseries_contrast_summary_df,
            "endpoint_duration_extended_df": endpoint_duration_extended_df,
            "endpoint_duration_contrast_summary_df": endpoint_duration_contrast_summary_df,
            "severity_participant_df": severity_participant_df,
            "endpoint_parameter_df": endpoint_parameter_df,
            "prior_sensitivity_df": prior_sensitivity_df,
            "prior_sensitivity_curve_df": prior_sensitivity_curve_df,
            "lopo_df": lopo_df,
            "lopo_effect_df": lopo_effect_df,
            "primary_parameter_full_df": primary_parameter_full_df,
            "prior_sensitivity_max_dev": prior_sensitivity_max_dev,
            "lopo_max_dev": lopo_max_dev,
            "ts_pp_vars": ts_pp_vars,
            "pbo_obs_day": pbo_obs_day,
            "tx_obs_day": tx_obs_day,
            "pbo_obs_event": pbo_obs_event,
            "tx_obs_event": tx_obs_event,
            "pbo_obs_weight": pbo_obs_weight,
            "tx_obs_weight": tx_obs_weight,
            "pbo_obs_cfu": pbo_obs_cfu,
            "pbo_obs_ss_plate": pbo_obs_ss_plate,
            "tx_obs_ss_plate": tx_obs_ss_plate,
            "pbo_obs_mac_plate": pbo_obs_mac_plate,
            "tx_obs_mac_plate": tx_obs_mac_plate,
            "tx_obs_cfu": tx_obs_cfu,
            "modsev_result": modsev_result,
            "any_result": any_result,
            "maclennan_result": maclennan_result,
            "primary_idata": primary_idata,
            "parameter_summaries": parameter_summaries,
        }
    )
    return context
