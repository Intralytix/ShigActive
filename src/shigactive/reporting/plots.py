"""Matplotlib figure builders for the three publication reports.

All figure-generation logic that is shared between the observed-data,
methods, and results documents lives here. The functions return Figure
objects (or save them) and are called from the .qmd code chunks via the
publication render context.
"""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, PercentFormatter

from shigactive.munging.study_time import study_day_and_fractional_time
from shigactive.reporting.reporting_io import treatment_counts
from shigactive.reporting.reporting_style import (
    AE_GRADE_COLORS,
    ARM_COLORS,
    ARM_LABELS,
    STOOL_GRADE_COLORS,
    apply_plot_style,
)


BASELINE_DAY_LABEL = "Baseline (-1)"
MACLENNAN_AE_SYMPTOMS = {
    "Temperature",
    "Diarrhea",
    "Dysentery",
    "Abdominal cramping",
    "Vomiting",
}


def _assert_no_day_zero(day_values: Any, context: str) -> None:
    numeric_days = np.asarray(pd.to_numeric(day_values, errors="coerce"))
    if np.any(numeric_days == 0):
        raise ValueError(f"Day 0 detected in {context}; this is not allowed")


def _day_tick_labels(days: list[int]) -> list[str]:
    return [BASELINE_DAY_LABEL if day == -1 else str(day) for day in days]


def _study_day_to_axis(day: int) -> float:
    if day == 0:
        raise ValueError("Day 0 should not be present on study-day axis")
    if day < 0:
        return float(day + 1)
    return float(day)


def _study_day_axis_values(days: Any) -> np.ndarray:
    numeric_days = np.asarray(pd.to_numeric(days, errors="raise"), dtype=int)
    return np.asarray(
        [_study_day_to_axis(int(day)) for day in numeric_days], dtype=float
    )


def _set_study_day_ticks(ax: Any, days: list[int]) -> None:
    ax.set_xticks(_study_day_axis_values(days))
    ax.set_xticklabels(_day_tick_labels(days))


def _build_stool_timeline_data(
    stool_daily: pd.DataFrame,
    participants: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[int, int], list[int], list[int]]:
    df = stool_daily.merge(participants[["pid", "treatment"]], on="pid", how="left")
    agg = df.groupby(["treatment", "day_raw"], as_index=False).agg(
        g3_sum=("grade3", "sum"),
        g4_sum=("grade4", "sum"),
        g5_sum=("grade5", "sum"),
        weight_sum=("total_weight_ml", "sum"),
        dysentery_sum=("dysentery_count", "sum"),
    )
    agg["count_total"] = agg["g3_sum"] + agg["g4_sum"] + agg["g5_sum"]
    agg["loose_sum"] = agg["count_total"]
    _assert_no_day_zero(agg["day_raw"], "stool timeline")

    arm_counts = treatment_counts(participants)
    treatments = sorted(agg["treatment"].unique().tolist())
    day_min = int(agg["day_raw"].min())
    day_max = int(agg["day_raw"].max())
    all_days = [day for day in range(day_min, day_max + 1) if day != 0]

    full_index = pd.MultiIndex.from_product(
        [treatments, all_days], names=["treatment", "day_raw"]
    )
    agg = (
        agg.set_index(["treatment", "day_raw"])
        .reindex(full_index, fill_value=0)
        .reset_index()
    )

    for t in treatments:
        count = arm_counts.get(t, 0)
        if count <= 0:
            raise ValueError(f"Missing participants for treatment {t}")
        mask = agg["treatment"] == t
        agg.loc[mask, "g3_avg"] = agg.loc[mask, "g3_sum"] / count
        agg.loc[mask, "g4_avg"] = agg.loc[mask, "g4_sum"] / count
        agg.loc[mask, "g5_avg"] = agg.loc[mask, "g5_sum"] / count
        agg.loc[mask, "weight_avg"] = agg.loc[mask, "weight_sum"] / count
        agg.loc[mask, "count_avg"] = agg.loc[mask, "count_total"] / count
        agg.loc[mask, "dysentery_fraction"] = np.where(
            agg.loc[mask, "loose_sum"] > 0,
            agg.loc[mask, "dysentery_sum"] / agg.loc[mask, "loose_sum"],
            0.0,
        )

    return agg, arm_counts, treatments, all_days


def _style_stool_axis(
    ax: Any, all_days: list[int], *, xlabel: str | None = None
) -> None:
    _set_study_day_ticks(ax, all_days)
    ax.grid(axis="x", linestyle="--", linewidth=0.5, alpha=0.4)
    ax.tick_params(axis="x", labelrotation=0, labelsize=12)
    ax.tick_params(axis="y", labelsize=12)
    if xlabel is not None:
        ax.set_xlabel(xlabel, fontsize=15)


def _plot_stool_count_panel(
    ax: Any,
    agg: pd.DataFrame,
    treatments: list[int],
    all_days: list[int],
    *,
    legend_mode: str = "inside",
) -> tuple[Any | None, Any | None]:
    bar_width = 0.4
    offsets = {0: -bar_width / 2, 1: bar_width / 2}

    for t in treatments:
        arm_df = agg[agg["treatment"] == t].copy()
        x = _study_day_axis_values(arm_df["day_raw"].to_numpy(dtype=int))
        x_offset = x + offsets.get(t, 0.0)
        ax.bar(
            x_offset,
            arm_df["g3_avg"],
            width=bar_width,
            color=STOOL_GRADE_COLORS[t]["g3"],
        )
        ax.bar(
            x_offset,
            arm_df["g4_avg"],
            width=bar_width,
            bottom=arm_df["g3_avg"],
            color=STOOL_GRADE_COLORS[t]["g4"],
        )
        ax.bar(
            x_offset,
            arm_df["g5_avg"],
            width=bar_width,
            bottom=arm_df["g3_avg"] + arm_df["g4_avg"],
            color=STOOL_GRADE_COLORS[t]["g5"],
        )

    ax.set_title("Loose Stools by Grade", fontsize=18)
    ax.set_ylabel("Mean Loose Stool Count", fontsize=15)
    _style_stool_axis(ax, all_days)

    placebo_handles = [
        Patch(
            facecolor=STOOL_GRADE_COLORS[0]["g3"], edgecolor="black", label="Grade 3"
        ),
        Patch(
            facecolor=STOOL_GRADE_COLORS[0]["g4"], edgecolor="black", label="Grade 4"
        ),
        Patch(
            facecolor=STOOL_GRADE_COLORS[0]["g5"], edgecolor="black", label="Grade 5"
        ),
    ]
    treatment_handles = [
        Patch(
            facecolor=STOOL_GRADE_COLORS[1]["g3"], edgecolor="black", label="Grade 3"
        ),
        Patch(
            facecolor=STOOL_GRADE_COLORS[1]["g4"], edgecolor="black", label="Grade 4"
        ),
        Patch(
            facecolor=STOOL_GRADE_COLORS[1]["g5"], edgecolor="black", label="Grade 5"
        ),
    ]

    if legend_mode == "none":
        return None, None
    if legend_mode == "below":
        combined_handles = [
            Patch(
                facecolor=STOOL_GRADE_COLORS[0]["g3"],
                edgecolor=ARM_COLORS[0],
                label="Placebo G3",
            ),
            Patch(
                facecolor=STOOL_GRADE_COLORS[0]["g4"],
                edgecolor=ARM_COLORS[0],
                label="Placebo G4",
            ),
            Patch(
                facecolor=STOOL_GRADE_COLORS[0]["g5"],
                edgecolor=ARM_COLORS[0],
                label="Placebo G5",
            ),
            Patch(
                facecolor=STOOL_GRADE_COLORS[1]["g3"],
                edgecolor=ARM_COLORS[1],
                label="Treatment G3",
            ),
            Patch(
                facecolor=STOOL_GRADE_COLORS[1]["g4"],
                edgecolor=ARM_COLORS[1],
                label="Treatment G4",
            ),
            Patch(
                facecolor=STOOL_GRADE_COLORS[1]["g5"],
                edgecolor=ARM_COLORS[1],
                label="Treatment G5",
            ),
        ]
        legend = ax.legend(
            handles=combined_handles,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.18),
            ncol=3,
            frameon=True,
            fontsize=9,
        )
        legend.get_frame().set_edgecolor("black")
        legend.get_frame().set_linewidth(1.5)
        return legend, None

    legend_placebo = ax.legend(
        handles=placebo_handles,
        title="Placebo",
        loc="upper left",
        bbox_to_anchor=(0.0, 0.98),
        frameon=True,
    )
    legend_placebo.get_frame().set_edgecolor(ARM_COLORS[0])
    legend_placebo.get_frame().set_linewidth(2.5)
    legend_placebo.get_title().set_fontsize(12)
    ax.add_artist(legend_placebo)
    legend_treatment = ax.legend(
        handles=treatment_handles,
        title="Treatment",
        loc="upper left",
        bbox_to_anchor=(0.0, 0.98),
        frameon=True,
    )
    legend_treatment.get_frame().set_edgecolor(ARM_COLORS[1])
    legend_treatment.get_frame().set_linewidth(2.5)
    legend_treatment.get_title().set_fontsize(12)
    return legend_placebo, legend_treatment


def _align_dual_legends(fig: Any, ax: Any, legend_left: Any, legend_right: Any) -> None:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bb_left = legend_left.get_window_extent(renderer=renderer)
    bb_right = legend_right.get_window_extent(renderer=renderer)
    ax_bb = ax.get_window_extent(renderer=renderer)
    gap = min(0.25 * bb_right.width, 0.25 * bb_left.width)

    x_right_right = ax_bb.x1
    x_right_left = x_right_right - bb_right.width
    x_left_right = x_right_left - gap
    x_left_left = x_left_right - bb_left.width

    if x_left_left < ax_bb.x0:
        x_left_left = ax_bb.x0
        x_left_right = x_left_left + bb_left.width
        x_right_left = x_left_right + gap

    x_left_axes = (x_left_left - ax_bb.x0) / ax_bb.width
    x_right_axes = (x_right_left - ax_bb.x0) / ax_bb.width
    legend_left.set_bbox_to_anchor((x_left_axes, 0.98), transform=ax.transAxes)
    legend_right.set_bbox_to_anchor((x_right_axes, 0.98), transform=ax.transAxes)


def _plot_stool_volume_panel(
    ax: Any,
    agg: pd.DataFrame,
    treatments: list[int],
    all_days: list[int],
    *,
    show_legend: bool = True,
) -> None:
    for t in treatments:
        arm_df = agg[agg["treatment"] == t].copy()
        x = _study_day_axis_values(arm_df["day_raw"].to_numpy(dtype=int))
        ax.plot(
            x,
            arm_df["weight_avg"],
            color=ARM_COLORS.get(t, "#4c78a8"),
            marker="o",
            linewidth=1.5,
            markersize=3,
            label=ARM_LABELS[t],
        )

    ax.set_title("Stool Weight", fontsize=18)
    ax.set_ylabel("Mean Stool Weight [g]", fontsize=15)
    _style_stool_axis(ax, all_days, xlabel="Study Day")
    if show_legend:
        legend = ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.98), frameon=True)
        legend.get_frame().set_edgecolor("black")
        legend.get_frame().set_linewidth(2.5)


def _plot_dysentery_fraction_panel(
    ax: Any,
    agg: pd.DataFrame,
    treatments: list[int],
    all_days: list[int],
    *,
    show_legend: bool = True,
) -> None:
    for t in treatments:
        arm_df = agg[agg["treatment"] == t].copy()
        ax.plot(
            _study_day_axis_values(arm_df["day_raw"].to_numpy(dtype=int)),
            arm_df["dysentery_fraction"].to_numpy(dtype=float),
            color=ARM_COLORS[t],
            linewidth=2.0,
            marker="o",
            markersize=4,
            label=ARM_LABELS[t],
        )

    ax.set_title("Dysenteric Fraction", fontsize=18)
    ax.set_ylabel("Dysenteric / Loose Stools", fontsize=15)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
    _style_stool_axis(ax, all_days, xlabel="Study Day")
    if show_legend:
        legend = ax.legend(frameon=True)
        legend.get_frame().set_edgecolor("black")
        legend.get_frame().set_linewidth(2.5)


def plot_stool_over_time(
    stool_daily: pd.DataFrame,
    participants: pd.DataFrame,
    *,
    include_dysentery_fraction: bool = False,
) -> None:
    apply_plot_style()
    agg, _arm_counts, treatments, all_days = _build_stool_timeline_data(
        stool_daily, participants
    )

    nrows = 3 if include_dysentery_fraction else 2
    height = 15 if include_dysentery_fraction else 12
    fig, axes = plt.subplots(nrows=nrows, ncols=1, figsize=(20, height), sharex=True)
    legend_placebo, legend_treatment = _plot_stool_count_panel(
        axes[0], agg, treatments, all_days
    )
    _align_dual_legends(fig, axes[0], legend_placebo, legend_treatment)
    _plot_stool_volume_panel(axes[1], agg, treatments, all_days)
    if include_dysentery_fraction:
        _plot_dysentery_fraction_panel(axes[2], agg, treatments, all_days)
    fig.tight_layout()
    plt.show()


def plot_stool_count_timeline(
    stool_daily: pd.DataFrame,
    participants: pd.DataFrame,
    *,
    legend_mode: str = "inside",
) -> None:
    """Render stool count panel only."""
    apply_plot_style()
    agg, _arm_counts, treatments, all_days = _build_stool_timeline_data(
        stool_daily, participants
    )
    fig, ax = plt.subplots(figsize=(6.0, 4.8))
    legend_placebo, legend_treatment = _plot_stool_count_panel(
        ax, agg, treatments, all_days, legend_mode=legend_mode
    )
    if (
        legend_mode == "inside"
        and legend_placebo is not None
        and legend_treatment is not None
    ):
        _align_dual_legends(fig, ax, legend_placebo, legend_treatment)
    fig.tight_layout()
    plt.show()


def plot_stool_volume_timeline(
    stool_daily: pd.DataFrame, participants: pd.DataFrame
) -> None:
    """Render stool volume panel only."""
    apply_plot_style()
    agg, _arm_counts, treatments, all_days = _build_stool_timeline_data(
        stool_daily, participants
    )
    fig, ax = plt.subplots(figsize=(5.4, 4.8))
    _plot_stool_volume_panel(ax, agg, treatments, all_days)
    fig.tight_layout()
    plt.show()


def plot_stool_volume_timeline_no_legend(
    stool_daily: pd.DataFrame, participants: pd.DataFrame
) -> None:
    """Render stool volume panel only without legend."""
    apply_plot_style()
    agg, _arm_counts, treatments, all_days = _build_stool_timeline_data(
        stool_daily, participants
    )
    fig, ax = plt.subplots(figsize=(5.4, 4.8))
    _plot_stool_volume_panel(ax, agg, treatments, all_days, show_legend=False)
    fig.tight_layout()
    plt.show()


def stool_summary_table(
    stool_daily: pd.DataFrame, participants: pd.DataFrame
) -> pd.DataFrame:
    """Return treatment-level stool summary table for reporting."""
    df = stool_daily.merge(participants[["pid", "treatment"]], on="pid", how="left")
    arm_counts = treatment_counts(participants)
    agg = df.groupby(["treatment", "day_raw"], as_index=False).agg(
        g3_sum=("grade3", "sum"),
        g4_sum=("grade4", "sum"),
        g5_sum=("grade5", "sum"),
        weight_sum=("total_weight_ml", "sum"),
    )
    agg["count_total"] = agg["g3_sum"] + agg["g4_sum"] + agg["g5_sum"]

    for t, count in arm_counts.items():
        if count <= 0:
            raise ValueError(f"Missing participants for treatment {t}")
        mask = agg["treatment"] == t
        agg.loc[mask, "count_avg"] = agg.loc[mask, "count_total"] / count
        agg.loc[mask, "weight_avg"] = agg.loc[mask, "weight_sum"] / count

    return (
        agg.groupby("treatment", as_index=False)
        .agg(
            total_stools_per_participant=("count_avg", "sum"),
            total_volume_ml_per_participant=("weight_avg", "sum"),
        )
        .assign(
            participants=lambda frame: frame["treatment"].map(arm_counts),
            group=lambda frame: frame["treatment"].map(ARM_LABELS),
        )
        .loc[
            :,
            [
                "group",
                "participants",
                "total_stools_per_participant",
                "total_volume_ml_per_participant",
            ],
        ]
        .sort_values("group")
    )


def plot_dysentery_stool_fraction(
    stool_daily: pd.DataFrame,
    participants: pd.DataFrame,
    *,
    show_legend: bool = True,
) -> None:
    """Plot daily fraction of loose stools that are dysenteric by treatment arm."""
    apply_plot_style()
    agg, _arm_counts, treatments, all_days = _build_stool_timeline_data(
        stool_daily, participants
    )
    fig, ax = plt.subplots(figsize=(20, 5.5))
    _plot_dysentery_fraction_panel(
        ax, agg, treatments, all_days, show_legend=show_legend
    )
    fig.tight_layout()
    plt.show()


def _aggregate_ae(df: pd.DataFrame, arm_counts: dict[int, int]) -> pd.DataFrame:
    agg = df.groupby(["treatment", "day_raw", "grade"], as_index=False)["count"].sum()
    if agg.empty:
        return agg

    treatments = sorted(agg["treatment"].unique().tolist())
    day_min = int(agg["day_raw"].min())
    day_max = int(agg["day_raw"].max())
    _assert_no_day_zero(agg["day_raw"], "adverse-event timeline")
    all_days = [day for day in range(day_min, day_max + 1) if day != 0]
    full_index = pd.MultiIndex.from_product(
        [treatments, all_days, [1, 2, 3]], names=["treatment", "day_raw", "grade"]
    )
    agg = (
        agg.set_index(["treatment", "day_raw", "grade"])
        .reindex(full_index, fill_value=0)
        .reset_index()
    )
    for t in treatments:
        count = arm_counts.get(t, 0)
        if count <= 0:
            raise ValueError(f"Missing participants for treatment {t}")
        mask = agg["treatment"] == t
        agg.loc[mask, "avg"] = agg.loc[mask, "count"] / count
    return agg


def _plot_ae_timeline(ax: plt.Axes, agg: pd.DataFrame, title: str) -> None:
    if agg.empty:
        ax.set_title(title)
        ax.set_ylabel("Average Number of Adverse Events")
        ax.text(0.5, 0.5, "No adverse events", ha="center", va="center")
        return

    treatments = sorted(agg["treatment"].unique().tolist())
    day_min = int(agg["day_raw"].min())
    day_max = int(agg["day_raw"].max())
    _assert_no_day_zero(agg["day_raw"], title)
    all_days = [day for day in range(day_min, day_max + 1) if day != 0]

    bar_width = 0.4
    offsets = {0: -bar_width / 2, 1: bar_width / 2}

    for t in treatments:
        arm_df = agg[agg["treatment"] == t].copy()
        pivot = arm_df.pivot(index="day_raw", columns="grade", values="avg").reindex(
            all_days, fill_value=0
        )
        x = pivot.index.values
        x_axis = _study_day_axis_values(x)
        x_offset = x_axis + offsets.get(t, 0.0)
        g1 = pivot.get(1, pd.Series(0, index=pivot.index)).values
        g2 = pivot.get(2, pd.Series(0, index=pivot.index)).values
        g3 = pivot.get(3, pd.Series(0, index=pivot.index)).values
        ax.bar(x_offset, g1, width=bar_width, color=AE_GRADE_COLORS[t][1])
        ax.bar(x_offset, g2, width=bar_width, bottom=g1, color=AE_GRADE_COLORS[t][2])
        ax.bar(
            x_offset, g3, width=bar_width, bottom=g1 + g2, color=AE_GRADE_COLORS[t][3]
        )

    ax.set_title(title)
    ax.set_ylabel("Average Number of Adverse Events")
    _set_study_day_ticks(ax, all_days)
    ax.grid(axis="x", linestyle="--", linewidth=0.5, alpha=0.4)
    ax.tick_params(axis="x", labelrotation=0)


def plot_ae_over_time(
    ae_events: pd.DataFrame, participants: pd.DataFrame
) -> dict[str, pd.DataFrame]:
    apply_plot_style()

    arm_counts = treatment_counts(participants)

    # Normalize: join treatment
    ae_df = ae_events.merge(participants[["pid", "treatment"]], on="pid", how="left")
    ae_df["day_raw"] = ae_df["day_raw"].astype(int)
    ae_df["grade"] = ae_df["grade"].astype(int)
    ae_df = ae_df[ae_df["grade"].between(1, 3)].copy()
    ae_df["count"] = 1

    overall_agg = _aggregate_ae(ae_df, arm_counts)

    # Filter for MacLennan bucket if present
    if "bucket" in ae_df.columns:
        maclennan_ae = ae_df[ae_df["bucket"] == 1]
    elif "symptom_label" in ae_df.columns:
        maclennan_ae = ae_df[ae_df["symptom_label"].isin(MACLENNAN_AE_SYMPTOMS)]
    else:
        maclennan_ae = pd.DataFrame(columns=ae_df.columns)

    maclennan_agg = _aggregate_ae(maclennan_ae, arm_counts)

    fig, ax = plt.subplots(nrows=1, ncols=1, figsize=(20, 6), sharex=True)
    _plot_ae_timeline(ax, overall_agg, "All Adverse Events")

    placebo_handles = [
        Patch(facecolor=AE_GRADE_COLORS[0][1], edgecolor="black", label="Grade 1"),
        Patch(facecolor=AE_GRADE_COLORS[0][2], edgecolor="black", label="Grade 2"),
        Patch(facecolor=AE_GRADE_COLORS[0][3], edgecolor="black", label="Grade 3"),
    ]
    treatment_handles = [
        Patch(facecolor=AE_GRADE_COLORS[1][1], edgecolor="black", label="Grade 1"),
        Patch(facecolor=AE_GRADE_COLORS[1][2], edgecolor="black", label="Grade 2"),
        Patch(facecolor=AE_GRADE_COLORS[1][3], edgecolor="black", label="Grade 3"),
    ]

    legend_placebo = ax.legend(
        handles=placebo_handles,
        title="Placebo",
        loc="upper left",
        bbox_to_anchor=(0.0, 0.98),
        frameon=True,
    )
    legend_placebo.get_frame().set_edgecolor(ARM_COLORS[0])
    legend_placebo.get_frame().set_linewidth(2.5)
    ax.add_artist(legend_placebo)
    legend_treatment = ax.legend(
        handles=treatment_handles,
        title="Treatment",
        loc="upper left",
        bbox_to_anchor=(0.0, 0.98),
        frameon=True,
    )
    legend_treatment.get_frame().set_edgecolor(ARM_COLORS[1])
    legend_treatment.get_frame().set_linewidth(2.5)

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bb_placebo = legend_placebo.get_window_extent(renderer=renderer)
    bb_treatment = legend_treatment.get_window_extent(renderer=renderer)
    ax_bb = ax.get_window_extent(renderer=renderer)
    gap = min(0.25 * bb_treatment.width, 0.25 * bb_placebo.width)

    x_treatment_right = ax_bb.x1
    x_treatment_left = x_treatment_right - bb_treatment.width
    x_placebo_right = x_treatment_left - gap
    x_placebo_left = x_placebo_right - bb_placebo.width

    if x_placebo_left < ax_bb.x0:
        x_placebo_left = ax_bb.x0
        x_placebo_right = x_placebo_left + bb_placebo.width
        x_treatment_left = x_placebo_right + gap
        x_treatment_right = x_treatment_left + bb_treatment.width

    x_placebo_axes = (x_placebo_left - ax_bb.x0) / ax_bb.width
    x_treatment_axes = (x_treatment_left - ax_bb.x0) / ax_bb.width

    legend_placebo.set_bbox_to_anchor((x_placebo_axes, 0.98), transform=ax.transAxes)
    legend_treatment.set_bbox_to_anchor(
        (x_treatment_axes, 0.98), transform=ax.transAxes
    )

    ax.set_xlabel("Study Day")
    fig.tight_layout()
    plt.show()

    def format_sig(value: float, digits: int = 3) -> float:
        if value is None:
            return value
        try:
            return float(f"{value:.{digits}g}")
        except Exception:
            return value

    ae_summary_table = (
        ae_df.groupby("treatment", as_index=False)
        .size()
        .rename(columns={"size": "total_events"})
        .assign(
            group=lambda df: df["treatment"].map(ARM_LABELS),
            participants=lambda df: df["treatment"].map(arm_counts),
            events_per_participant=lambda df: df["total_events"] / df["participants"],
        )
        .loc[:, ["group", "participants", "total_events", "events_per_participant"]]
        .sort_values("group")
    )

    ae_summary_table["events_per_participant"] = ae_summary_table[
        "events_per_participant"
    ].map(format_sig)

    def grade_table(grade_value: int) -> pd.DataFrame:
        table = (
            ae_df[ae_df["grade"] == grade_value]
            .groupby("treatment", as_index=False)
            .size()
            .rename(columns={"size": "total_events"})
            .assign(
                group=lambda df: df["treatment"].map(ARM_LABELS),
                participants=lambda df: df["treatment"].map(arm_counts),
                events_per_participant=lambda df: (
                    df["total_events"] / df["participants"]
                ),
            )
            .loc[:, ["group", "participants", "total_events", "events_per_participant"]]
            .sort_values("group")
        )
        table["events_per_participant"] = table["events_per_participant"].map(
            format_sig
        )
        return table

    return {
        "overall": ae_summary_table,
        "grade_1": grade_table(1),
        "grade_2": grade_table(2),
        "grade_3": grade_table(3),
        "detail_source": ae_df,
    }


def plot_ae_symptom_detail(ae_df: pd.DataFrame, participants: pd.DataFrame) -> None:
    apply_plot_style()
    arm_counts = treatment_counts(participants)

    # Ensure treatment is joined
    if "treatment" not in ae_df.columns:
        ae_df = ae_df.merge(participants[["pid", "treatment"]], on="pid", how="left")
    if "count" not in ae_df.columns:
        ae_df = ae_df.copy()
        ae_df["count"] = 1

    if "symptom_label" not in ae_df.columns:
        raise ValueError("ae_df is missing symptom_label for AE detail plotting")

    symptom_panels: list[tuple[str, pd.DataFrame]] = []

    fever_df = ae_df[ae_df["symptom_label"] == "Temperature"].copy()
    symptom_panels.append(("Fever", fever_df))

    dys_df = ae_df[ae_df["symptom_label"] == "Dysentery"].copy()
    symptom_panels.append(("Dysentery", dys_df))

    diarrhea_df = ae_df[ae_df["symptom_label"] == "Diarrhea"].copy()
    symptom_panels.append(("Diarrhea", diarrhea_df))

    table2_labels = [
        "Nausea",
        "Abdominal pain",
        "Abdominal cramping",
        "Myalgia",
        "Arthralgia",
        "Malaise",
    ]
    table2_df = ae_df[ae_df["symptom_label"].isin(table2_labels)].copy()
    if not table2_df.empty:
        table2_df = (
            table2_df.groupby(["treatment", "pid", "day_raw"], as_index=False)["grade"]
            .max()
            .assign(symptom_label="MacLennan Table 2 Grouped", count=1)
        )
    symptom_panels.append(("MacLennan Table 2 Grouped", table2_df))

    fig, axes = plt.subplots(
        nrows=2, ncols=2, figsize=(20, 10), sharex=True, sharey=True
    )
    axes = axes.flatten()

    for ax, (title, symptom_df) in zip(axes, symptom_panels):
        symptom_agg = _aggregate_ae(symptom_df, arm_counts)
        _plot_ae_timeline(ax, symptom_agg, title)
        ax.set_xlabel("Study Day")

    handles_placebo = [
        Patch(facecolor=AE_GRADE_COLORS[0][1], edgecolor="black", label="Grade 1"),
        Patch(facecolor=AE_GRADE_COLORS[0][2], edgecolor="black", label="Grade 2"),
        Patch(facecolor=AE_GRADE_COLORS[0][3], edgecolor="black", label="Grade 3"),
    ]
    handles_treatment = [
        Patch(facecolor=AE_GRADE_COLORS[1][1], edgecolor="black", label="Grade 1"),
        Patch(facecolor=AE_GRADE_COLORS[1][2], edgecolor="black", label="Grade 2"),
        Patch(facecolor=AE_GRADE_COLORS[1][3], edgecolor="black", label="Grade 3"),
    ]

    legend_placebo = axes[1].legend(
        handles=handles_placebo,
        title="Placebo",
        loc="upper left",
        bbox_to_anchor=(0.0, 0.98),
        frameon=True,
    )
    legend_placebo.get_frame().set_edgecolor(ARM_COLORS[0])
    legend_placebo.get_frame().set_linewidth(2.5)
    axes[1].add_artist(legend_placebo)
    legend_treatment = axes[1].legend(
        handles=handles_treatment,
        title="Treatment",
        loc="upper left",
        bbox_to_anchor=(0.0, 0.98),
        frameon=True,
    )
    legend_treatment.get_frame().set_edgecolor(ARM_COLORS[1])
    legend_treatment.get_frame().set_linewidth(2.5)

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bb_placebo = legend_placebo.get_window_extent(renderer=renderer)
    bb_treatment = legend_treatment.get_window_extent(renderer=renderer)
    ax_bb = axes[1].get_window_extent(renderer=renderer)
    gap = min(0.25 * bb_treatment.width, 0.25 * bb_placebo.width)

    x_treatment_right = ax_bb.x1
    x_treatment_left = x_treatment_right - bb_treatment.width
    x_placebo_right = x_treatment_left - gap
    x_placebo_left = x_placebo_right - bb_placebo.width

    if x_placebo_left < ax_bb.x0:
        x_placebo_left = ax_bb.x0
        x_placebo_right = x_placebo_left + bb_placebo.width
        x_treatment_left = x_placebo_right + gap

    x_placebo_axes = (x_placebo_left - ax_bb.x0) / ax_bb.width
    x_treatment_axes = (x_treatment_left - ax_bb.x0) / ax_bb.width

    legend_placebo.set_bbox_to_anchor(
        (x_placebo_axes, 0.98), transform=axes[1].transAxes
    )
    legend_treatment.set_bbox_to_anchor(
        (x_treatment_axes, 0.98), transform=axes[1].transAxes
    )

    fig.tight_layout()
    plt.show()


def plot_cfu_timeline(
    cfu_participant_day: pd.DataFrame,
    cfu_group_day: pd.DataFrame,
    participants: pd.DataFrame,
) -> None:
    """Plot CFU/g summaries on log10 scale.

    - Top: participant-day posterior means with 75% credible regions faceted by day and treatment arm.
    - Bottom: treatment-day posterior mean with 75% credible region.
    """
    if cfu_participant_day.empty or cfu_group_day.empty:
        print("No CFU posterior summaries found.")
        return

    apply_plot_style()
    lod_log10 = float(np.log10(99.0))

    pid_day = cfu_participant_day.merge(
        participants[["pid", "treatment", "itx_id"]],
        on="pid",
        how="left",
    )
    if "day_raw" not in pid_day.columns:
        pid_day["day_raw"] = pid_day["day"]

    group_day = cfu_group_day.copy()
    if "day_raw" not in group_day.columns:
        group_day["day_raw"] = group_day["day"]

    required_pid_cols = {
        "log10_cfu_g_mean",
        "log10_cfu_g_cr75_low",
        "log10_cfu_g_cr75_high",
    }
    required_group_cols = {
        "log10_cfu_g_mean",
        "log10_cfu_g_cr75_low",
        "log10_cfu_g_cr75_high",
    }
    if not required_pid_cols.issubset(pid_day.columns):
        missing = sorted(required_pid_cols.difference(pid_day.columns))
        raise ValueError(f"cfu_participant_day is missing required columns: {missing}")
    if not required_group_cols.issubset(group_day.columns):
        missing = sorted(required_group_cols.difference(group_day.columns))
        raise ValueError(f"cfu_group_day is missing required columns: {missing}")

    _assert_no_day_zero(group_day["day_raw"], "CFU timeline")
    all_days = sorted(group_day["day_raw"].astype(int).unique().tolist())

    pid_day["participant_label_id"] = pd.to_numeric(pid_day["itx_id"], errors="coerce")
    if pid_day["participant_label_id"].isna().any():
        missing_ids = (
            pid_day.loc[pid_day["participant_label_id"].isna(), "pid"]
            .dropna()
            .astype(int)
            .unique()
            .tolist()
        )
        raise ValueError(
            f"Missing participant label IDs (itx_id) for pids: {missing_ids[:10]}"
        )

    x_values = np.concatenate(
        [
            pd.to_numeric(pid_day["log10_cfu_g_mean"], errors="coerce").to_numpy(
                dtype=float
            ),
            pd.to_numeric(pid_day["log10_cfu_g_cr75_low"], errors="coerce").to_numpy(
                dtype=float
            ),
            pd.to_numeric(pid_day["log10_cfu_g_cr75_high"], errors="coerce").to_numpy(
                dtype=float
            ),
            pd.to_numeric(group_day["log10_cfu_g_mean"], errors="coerce").to_numpy(
                dtype=float
            ),
            pd.to_numeric(group_day["log10_cfu_g_cr75_low"], errors="coerce").to_numpy(
                dtype=float
            ),
            pd.to_numeric(group_day["log10_cfu_g_cr75_high"], errors="coerce").to_numpy(
                dtype=float
            ),
        ]
    )
    x_values = x_values[np.isfinite(x_values)]
    if x_values.size == 0:
        raise ValueError("No finite CFU values available for plotting")
    x_min = float(np.min(x_values)) - 0.35
    x_max = float(np.max(x_values)) + 0.35

    fig, ax_bottom = plt.subplots(nrows=1, ncols=1, figsize=(20, 5))

    for t in [0, 1]:
        gd_sub = (
            group_day[group_day["treatment"] == t]
            .set_index("day_raw")
            .reindex(all_days)
        )
        mean_vals = gd_sub["log10_cfu_g_mean"].to_numpy(dtype=float)
        low_vals = gd_sub["log10_cfu_g_cr75_low"].to_numpy(dtype=float)
        high_vals = gd_sub["log10_cfu_g_cr75_high"].to_numpy(dtype=float)
        ax_bottom.fill_between(
            _study_day_axis_values(gd_sub.index.values),
            low_vals,
            high_vals,
            color=ARM_COLORS[t],
            alpha=0.18,
        )
        ax_bottom.plot(
            _study_day_axis_values(gd_sub.index.values),
            mean_vals,
            color=ARM_COLORS[t],
            linewidth=2.2,
            marker="o",
            markersize=4,
            label=f"{ARM_LABELS[t]} mean",
        )

    ax_bottom.set_title(
        "Group-Day Posterior Mean with 75% Credible Region (log10 scale)"
    )
    ax_bottom.set_ylabel("log10 CFU/g")
    ax_bottom.set_xlabel("Study Day")
    ax_bottom.axhline(
        lod_log10, color="black", linestyle="--", linewidth=1.0, alpha=0.22
    )
    _set_study_day_ticks(ax_bottom, all_days)
    ax_bottom.grid(axis="x", linestyle="--", linewidth=0.5, alpha=0.5)
    ax_bottom.tick_params(axis="x", labelrotation=0)

    legend = ax_bottom.legend(loc="upper right", frameon=True)
    legend.get_frame().set_edgecolor("black")
    legend.get_frame().set_linewidth(1.8)

    fig.tight_layout()
    plt.show()

    n_days = len(all_days)
    ncols = min(4, n_days)
    nrows = int(np.ceil(n_days / ncols))
    all_itx = sorted(pid_day["participant_label_id"].astype(int).unique().tolist())
    facet_height = max(2.8, 0.14 * max(1, len(all_itx)) + 1.2)
    fig_top, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(4.6 * ncols, facet_height * nrows),
        sharex=True,
        sharey=False,
    )
    axes_flat = np.atleast_1d(axes).ravel()
    y_offset = {0: 0.10, 1: -0.10}

    for idx, day in enumerate(all_days):
        ax = axes_flat[idx]
        facet = pid_day[pid_day["day_raw"].astype(int) == int(day)].copy()

        placebo = (
            facet[facet["treatment"] == 0].copy().sort_values(by="participant_label_id")
        )
        treatment = (
            facet[facet["treatment"] == 1].copy().sort_values(by="participant_label_id")
        )

        gap = 2
        n_treatment = len(treatment)
        n_placebo = len(placebo)
        treatment_positions = np.arange(1, n_treatment + 1, dtype=float)
        placebo_positions = np.arange(
            n_treatment + gap,
            n_treatment + gap + n_placebo,
            dtype=float,
        )

        group_data = {
            1: (treatment, treatment_positions),
            0: (placebo, placebo_positions),
        }

        for t in [0, 1]:
            arm, base_positions = group_data[t]
            if arm.empty:
                continue
            y_vals = base_positions + y_offset[t]
            means = arm["log10_cfu_g_mean"].to_numpy(dtype=float)
            lows = arm["log10_cfu_g_cr75_low"].to_numpy(dtype=float)
            highs = arm["log10_cfu_g_cr75_high"].to_numpy(dtype=float)
            ax.hlines(
                y=y_vals,
                xmin=lows,
                xmax=highs,
                color=ARM_COLORS[t],
                linewidth=1.4,
                alpha=0.65,
            )
            ax.scatter(means, y_vals, color=ARM_COLORS[t], s=16, alpha=0.9)

        ax.set_title(f"Study Day {day}")
        ax.set_xlim(x_min, x_max)
        tick_positions = np.concatenate([treatment_positions, placebo_positions])
        tick_labels = [
            *treatment["participant_label_id"].astype(int).astype(str).tolist(),
            *placebo["participant_label_id"].astype(int).astype(str).tolist(),
        ]
        ax.set_yticks(tick_positions)
        ax.set_yticklabels(tick_labels)
        ax.tick_params(axis="y", labelsize=10)
        ax.tick_params(axis="x", labelbottom=True)
        ax.set_xlabel("log10 CFU/g")
        ax.axvline(lod_log10, color="black", linestyle="--", linewidth=1.0, alpha=0.22)
        ax.grid(axis="x", linestyle="--", linewidth=0.5, alpha=0.4)

        if n_treatment > 0 and n_placebo > 0:
            separator_y = n_treatment + (gap / 2)
            ax.axhline(separator_y, color="black", linewidth=0.7, alpha=0.25)

    for idx in range(n_days, len(axes_flat)):
        axes_flat[idx].axis("off")

    for idx, ax in enumerate(axes_flat[:n_days]):
        if idx % ncols != 0:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel("ITX ID")

    legend_handles = [
        Line2D(
            [0],
            [0],
            color=ARM_COLORS[0],
            marker="o",
            linestyle="-",
            label=ARM_LABELS[0],
        ),
        Line2D(
            [0],
            [0],
            color=ARM_COLORS[1],
            marker="o",
            linestyle="-",
            label=ARM_LABELS[1],
        ),
    ]
    fig_top.suptitle(
        "Participant-Day Posterior Means with 75% Credible Regions", y=1.02
    )
    fig_top.supxlabel("log10 CFU/g")
    fig_top.legend(handles=legend_handles, loc="upper right", frameon=True)
    fig_top.tight_layout()
    plt.show()


def plot_pfu_timeline(
    pfu_participant_day: pd.DataFrame,
    pfu_group_day: pd.DataFrame,
    participants: pd.DataFrame,
    treatment_values: list[int] | None = None,
    max_day_raw: int | None = None,
) -> None:
    """Plot posterior PFU burden summaries on log10 PFU/g scale."""
    if pfu_participant_day.empty or pfu_group_day.empty:
        print("No PFU summaries found.")
        return

    apply_plot_style()

    pid_day = pfu_participant_day.copy()
    if "arm" in pid_day.columns and "treatment" not in pid_day.columns:
        pid_day = pid_day.rename(columns={"arm": "treatment"})
    if "treatment" not in pid_day.columns:
        pid_day = pid_day.merge(
            participants[["pid", "treatment"]],
            on="pid",
            how="left",
        )
    pid_day = pid_day.merge(
        participants[["pid", "itx_id"]],
        on="pid",
        how="left",
    )
    if "day_raw" not in pid_day.columns:
        pid_day["day_raw"] = pid_day["day"]

    group_day = pfu_group_day.copy()
    if "arm" in group_day.columns and "treatment" not in group_day.columns:
        group_day = group_day.rename(columns={"arm": "treatment"})
    if "day_raw" not in group_day.columns:
        group_day["day_raw"] = group_day["day"]

    if treatment_values is not None:
        allowed = set(int(v) for v in treatment_values)
        pid_day = pid_day[pid_day["treatment"].isin(allowed)].copy()
        group_day = group_day[group_day["treatment"].isin(allowed)].copy()
    if max_day_raw is not None:
        pid_day = pid_day[
            pd.to_numeric(pid_day["day_raw"], errors="coerce") <= int(max_day_raw)
        ].copy()
        group_day = group_day[
            pd.to_numeric(group_day["day_raw"], errors="coerce") <= int(max_day_raw)
        ].copy()
    if pid_day.empty or group_day.empty:
        print("No PFU summaries found after filtering.")
        return

    required_pid_cols = {
        "log10_pfu_g_mean",
        "log10_pfu_g_cr75_low",
        "log10_pfu_g_cr75_high",
        "treatment",
        "day_raw",
        "pid",
    }
    required_group_cols = {
        "log10_pfu_g_mean",
        "log10_pfu_g_cr75_low",
        "log10_pfu_g_cr75_high",
        "treatment",
        "day_raw",
    }
    if not required_pid_cols.issubset(pid_day.columns):
        missing = sorted(required_pid_cols.difference(pid_day.columns))
        raise ValueError(f"pfu_participant_day is missing required columns: {missing}")
    if not required_group_cols.issubset(group_day.columns):
        missing = sorted(required_group_cols.difference(group_day.columns))
        raise ValueError(f"pfu_group_day is missing required columns: {missing}")

    _assert_no_day_zero(group_day["day_raw"], "PFU timeline")
    all_days = sorted(group_day["day_raw"].astype(int).unique().tolist())
    present_treatments = sorted(
        group_day["treatment"].dropna().astype(int).unique().tolist()
    )
    if set(present_treatments) == {0, 1}:
        plot_order = [1, 0]
    else:
        plot_order = present_treatments

    pid_day["participant_label_id"] = pd.to_numeric(pid_day["itx_id"], errors="coerce")
    pid_day = pid_day.dropna(subset=["participant_label_id"]).copy()

    pid_day["log10_pfu_g_mean"] = pd.to_numeric(
        pid_day["log10_pfu_g_mean"], errors="coerce"
    )
    pid_day["log10_pfu_g_cr75_low"] = pd.to_numeric(
        pid_day["log10_pfu_g_cr75_low"], errors="coerce"
    )
    pid_day["log10_pfu_g_cr75_high"] = pd.to_numeric(
        pid_day["log10_pfu_g_cr75_high"], errors="coerce"
    )
    group_day["log10_pfu_g_mean"] = pd.to_numeric(
        group_day["log10_pfu_g_mean"], errors="coerce"
    )
    group_day["log10_pfu_g_cr75_low"] = pd.to_numeric(
        group_day["log10_pfu_g_cr75_low"], errors="coerce"
    )
    group_day["log10_pfu_g_cr75_high"] = pd.to_numeric(
        group_day["log10_pfu_g_cr75_high"], errors="coerce"
    )

    x_values = np.concatenate(
        [
            pid_day["log10_pfu_g_mean"].to_numpy(dtype=float),
            pid_day["log10_pfu_g_cr75_low"].to_numpy(dtype=float),
            pid_day["log10_pfu_g_cr75_high"].to_numpy(dtype=float),
            group_day["log10_pfu_g_mean"].to_numpy(dtype=float),
            group_day["log10_pfu_g_cr75_low"].to_numpy(dtype=float),
            group_day["log10_pfu_g_cr75_high"].to_numpy(dtype=float),
        ]
    )
    x_values = x_values[np.isfinite(x_values)]
    if x_values.size == 0:
        print("No positive PFU values available for plotting.")
        return
    x_min = float(np.min(x_values)) - 0.35
    x_max = float(np.max(x_values)) + 0.35

    fig, ax_bottom = plt.subplots(nrows=1, ncols=1, figsize=(20, 5))
    for t in plot_order:
        gd_sub = (
            group_day[group_day["treatment"] == t]
            .set_index("day_raw")
            .reindex(all_days)
        )
        ax_bottom.fill_between(
            _study_day_axis_values(gd_sub.index.values),
            gd_sub["log10_pfu_g_cr75_low"].to_numpy(dtype=float),
            gd_sub["log10_pfu_g_cr75_high"].to_numpy(dtype=float),
            color=ARM_COLORS[t],
            alpha=0.18,
        )
        ax_bottom.plot(
            _study_day_axis_values(gd_sub.index.values),
            gd_sub["log10_pfu_g_mean"].to_numpy(dtype=float),
            color=ARM_COLORS[t],
            linewidth=2.2,
            marker="o",
            markersize=4,
            label=f"{ARM_LABELS[t]} mean",
        )

    ax_bottom.set_title("Group-Day Posterior Means with 75% Credible Regions")
    ax_bottom.set_ylabel("log10 PFU/g")
    ax_bottom.set_xlabel("Study Day")
    _set_study_day_ticks(ax_bottom, all_days)
    ax_bottom.grid(axis="x", linestyle="--", linewidth=0.5, alpha=0.5)
    legend = ax_bottom.legend(loc="upper right", frameon=True)
    legend.get_frame().set_edgecolor("black")
    legend.get_frame().set_linewidth(1.8)
    fig.tight_layout()
    plt.show()

    n_days = len(all_days)
    ncols = min(4, n_days)
    nrows = int(np.ceil(n_days / ncols))
    facet_height = max(2.8, 0.14 * max(1, len(pid_day["pid"].unique())) + 1.2)
    fig_top, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(4.6 * ncols, facet_height * nrows),
        sharex=True,
        sharey=False,
    )
    axes_flat = np.atleast_1d(axes).ravel()
    y_offset = {t: 0.0 for t in plot_order}

    for idx, day in enumerate(all_days):
        ax = axes_flat[idx]
        facet = pid_day[pid_day["day_raw"].astype(int) == int(day)].copy()
        group_data: dict[int, tuple[pd.DataFrame, np.ndarray]] = {}
        current_start = 1
        gap = 2
        for t in plot_order:
            arm = (
                facet[facet["treatment"] == t]
                .copy()
                .sort_values("participant_label_id")
            )
            n_arm = len(arm)
            positions = np.arange(current_start, current_start + n_arm, dtype=float)
            group_data[t] = (arm, positions)
            current_start += n_arm + (gap if n_arm > 0 else 0)

        for t in plot_order:
            arm, base_positions = group_data[t]
            if arm.empty:
                continue
            y_vals = base_positions + y_offset[t]
            ax.hlines(
                y=y_vals,
                xmin=arm["log10_pfu_g_cr75_low"].to_numpy(dtype=float),
                xmax=arm["log10_pfu_g_cr75_high"].to_numpy(dtype=float),
                color=ARM_COLORS[t],
                linewidth=1.4,
                alpha=0.65,
            )
            ax.scatter(
                arm["log10_pfu_g_mean"].to_numpy(dtype=float),
                y_vals,
                color=ARM_COLORS[t],
                s=16,
                alpha=0.9,
            )

        tick_positions = np.array([], dtype=float)
        tick_labels: list[str] = []
        for t in plot_order:
            arm, positions = group_data[t]
            tick_positions = np.concatenate([tick_positions, positions])
            tick_labels.extend(
                arm["participant_label_id"].astype(int).astype(str).tolist()
            )
        ax.set_title(f"Study Day {day}")
        ax.set_xlim(x_min, x_max)
        ax.set_yticks(tick_positions)
        ax.set_yticklabels(tick_labels)
        ax.tick_params(axis="y", labelsize=10)
        ax.tick_params(axis="x", labelbottom=True)
        ax.set_xlabel("log10 PFU/g")
        ax.grid(axis="x", linestyle="--", linewidth=0.5, alpha=0.4)
        if len(plot_order) > 1:
            n_first = len(group_data[plot_order[0]][0])
            n_second = len(group_data[plot_order[1]][0])
            if n_first > 0 and n_second > 0:
                separator_y = n_first + (gap / 2)
                ax.axhline(separator_y, color="black", linewidth=0.7, alpha=0.25)

    for idx in range(n_days, len(axes_flat)):
        axes_flat[idx].axis("off")

    for idx, ax in enumerate(axes_flat[:n_days]):
        if idx % ncols != 0:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel("ITX ID")

    legend_handles = [
        Line2D(
            [0],
            [0],
            color=ARM_COLORS[t],
            marker="o",
            linestyle="-",
            label=ARM_LABELS[t],
        )
        for t in plot_order
    ]
    fig_top.suptitle(
        "Participant-Day Posterior Means with 75% Credible Regions", y=1.02
    )
    fig_top.supxlabel("log10 PFU/g")
    fig_top.legend(handles=legend_handles, loc="upper right", frameon=True)
    fig_top.tight_layout()
    plt.show()


def plot_temperature_over_time(
    temp_df: pd.DataFrame, participants: pd.DataFrame
) -> None:
    if temp_df.empty:
        print("No temperature measurements found in Vital Signs.")
        return

    apply_plot_style()

    # Join treatment
    temp_df = temp_df.merge(participants[["pid", "treatment"]], on="pid", how="left")
    temp_df["day_raw"] = temp_df["day_raw"].astype(int)
    _assert_no_day_zero(temp_df["day_raw"], "temperature timeline")

    day_min = int(temp_df["day_raw"].min())
    day_max = int(temp_df["day_raw"].max())
    all_days = [day for day in range(day_min, day_max + 1) if day != 0]

    temp_by_pid = temp_df.groupby(["pid", "treatment", "day_raw"], as_index=False).agg(
        mean_temp_f=("mean_temp_f", "mean")
    )
    temp_by_arm = temp_by_pid.groupby(["treatment", "day_raw"], as_index=False).agg(
        mean_temp_f=("mean_temp_f", "mean"), mean_temp_sd=("mean_temp_f", "std")
    )

    fig, ax = plt.subplots(figsize=(20, 6))
    for t in [0, 1]:
        arm_df = (
            temp_by_arm[temp_by_arm["treatment"] == t]
            .set_index("day_raw")
            .reindex(all_days)
        )
        ax.errorbar(
            _study_day_axis_values(arm_df.index.values),
            arm_df["mean_temp_f"].values,
            yerr=arm_df["mean_temp_sd"].fillna(0).values,
            color=ARM_COLORS[t],
            fmt="o-",
            markersize=4,
            linewidth=1.3,
            capsize=2,
            label=f"{ARM_LABELS[t]} Mean Temperature",
        )

    ax.set_title("Vital Signs Temperature")
    ax.set_ylabel("Temperature (F)")
    ax.set_xlabel("Study Day")
    _set_study_day_ticks(ax, all_days)
    ax.grid(axis="x", linestyle="--", linewidth=0.5, alpha=0.4)
    ax.tick_params(axis="x", labelrotation=0)
    ax.legend(frameon=True)
    fig.tight_layout()
    plt.show()


def plot_temperature_participant_small_multiples(
    temp_measurements: pd.DataFrame,
    participants: pd.DataFrame,
    abx_df: pd.DataFrame,
    fever_intervals: pd.DataFrame | None = None,
    fever_predictions: pd.DataFrame | None = None,
) -> None:
    """Plot one temperature subplot per participant on canonical fractional study day."""
    if temp_measurements.empty:
        print("No participant-level temperature measurements found.")
        return

    required_temp = {
        "pid",
        "measurement_dt",
        "temperature_f",
        "challenge_dt",
        "study_time_days",
    }
    if not required_temp.issubset(temp_measurements.columns):
        missing = sorted(required_temp.difference(temp_measurements.columns))
        raise ValueError(
            f"temperature measurement table missing required columns: {missing}"
        )

    required_participants = {"pid", "treatment", "itx_id"}
    if not required_participants.issubset(participants.columns):
        missing = sorted(required_participants.difference(participants.columns))
        raise ValueError(f"participants table missing required columns: {missing}")

    apply_plot_style()

    merged = temp_measurements.merge(
        participants[["pid", "treatment", "itx_id"]],
        on="pid",
        how="inner",
    )
    merged["measurement_dt"] = pd.to_datetime(merged["measurement_dt"], errors="coerce")
    merged["challenge_dt"] = pd.to_datetime(merged["challenge_dt"], errors="coerce")
    merged["temperature_f"] = pd.to_numeric(merged["temperature_f"], errors="coerce")
    merged["study_time_days"] = pd.to_numeric(
        merged["study_time_days"], errors="coerce"
    )
    merged = merged.dropna(
        subset=["measurement_dt", "challenge_dt", "temperature_f", "study_time_days"]
    ).copy()
    if merged.empty:
        print("No valid temperature measurements available for participant timelines.")
        return

    challenge_by_pid = merged.groupby("pid", as_index=False).agg(
        challenge_dt=("challenge_dt", "first")
    )
    challenge_map = {
        int(row["pid"]): pd.Timestamp(row["challenge_dt"])
        for _, row in challenge_by_pid.iterrows()
    }

    abx_map: dict[int, float] = {}
    if not abx_df.empty and {"pid", "abx_start_dt"}.issubset(abx_df.columns):
        abx_clean = abx_df[["pid", "abx_start_dt"]].copy()
        abx_clean["abx_start_dt"] = pd.to_datetime(
            abx_clean["abx_start_dt"], errors="coerce"
        )
        abx_clean = abx_clean.dropna(subset=["abx_start_dt"]).copy()
        if not abx_clean.empty:
            abx_clean = abx_clean.sort_values(["pid", "abx_start_dt"])
            first_abx = abx_clean.groupby("pid", as_index=False).first()
            for _, row in first_abx.iterrows():
                pid = int(row["pid"])
                challenge_dt = challenge_map.get(pid)
                if challenge_dt is None or pd.isna(challenge_dt):
                    continue
                abx_dt = pd.Timestamp(row["abx_start_dt"]).to_pydatetime()
                challenge_py = pd.Timestamp(challenge_dt).to_pydatetime()
                _, abx_time_days = study_day_and_fractional_time(abx_dt, challenge_py)
                abx_map[pid] = float(abx_time_days)

    participant_max = (
        merged.groupby(["pid", "treatment", "itx_id"], as_index=False)
        .agg(max_temp_f=("temperature_f", "max"))
        .copy()
    )

    ordered_rows: list[tuple[int, int, str, float]] = []
    group_starts: dict[int, int] = {}
    for treatment in [0, 1]:
        arm_df = participant_max[participant_max["treatment"] == treatment].copy()
        if arm_df.empty:
            continue
        arm_df = arm_df.sort_values(["max_temp_f", "itx_id"], ascending=[False, True])
        group_starts[treatment] = len(ordered_rows)
        for _, row in arm_df.iterrows():
            ordered_rows.append(
                (
                    int(row["treatment"]),
                    int(row["pid"]),
                    str(row["itx_id"]),
                    float(row["max_temp_f"]),
                )
            )

    if not ordered_rows:
        print("No participant timelines available after treatment grouping.")
        return

    n_subplots = len(ordered_rows)
    fig_height = max(8.0, n_subplots * 1.45)
    fig, axes = plt.subplots(
        n_subplots,
        1,
        figsize=(15.5, fig_height),
        sharex=True,
        layout="constrained",
    )
    axes_arr = np.atleast_1d(axes).ravel()

    y_min = float(merged["temperature_f"].min())
    y_max = float(merged["temperature_f"].max())
    y_pad = max(0.4, 0.08 * (y_max - y_min))
    y_low = y_min - y_pad
    y_high = y_max + y_pad

    x_min = float(merged["study_time_days"].min())
    x_max = float(merged["study_time_days"].max())
    if abx_map:
        abx_times = np.asarray(list(abx_map.values()), dtype=float)
        x_min = min(x_min, float(np.min(abx_times)))
        x_max = max(x_max, float(np.max(abx_times)))

    tick_start = int(np.floor(x_min))
    tick_end = int(np.ceil(x_max))
    day_ticks = [day for day in range(tick_start, tick_end + 1) if day != 0]

    for idx, (treatment, pid, itx_id, max_temp_f) in enumerate(ordered_rows):
        ax = axes_arr[idx]
        participant_df = merged[merged["pid"] == pid].copy()
        participant_df = participant_df.sort_values("study_time_days")
        ax.scatter(
            participant_df["study_time_days"],
            participant_df["temperature_f"],
            s=18,
            color=ARM_COLORS[treatment],
            alpha=0.9,
            edgecolors="none",
            label=ARM_LABELS[treatment],
        )

        abx_day = abx_map.get(pid)
        if abx_day is not None:
            ax.axvline(
                abx_day, color="black", linestyle="--", linewidth=1.1, alpha=0.85
            )
            ax.annotate(
                "ABX",
                xy=(abx_day, y_high),
                xytext=(3, -4),
                textcoords="offset points",
                ha="left",
                va="top",
                fontsize=8,
                rotation=90,
                color="black",
            )

        if idx in group_starts.values():
            arm_label = ARM_LABELS[treatment]
            ax.set_title(f"{arm_label} (sorted by max temperature)", loc="left")

        if fever_intervals is not None and not fever_intervals.empty:
            p_interval = fever_intervals[fever_intervals["pid"] == pid]
            if (
                not p_interval.empty
                and p_interval.iloc[0]["fever_status"] == "interval_censored"
            ):
                left_time = float(p_interval.iloc[0]["left_time"])
                right_time = float(p_interval.iloc[0]["right_time"])
                ax.axvspan(left_time, right_time, color="#e45756", alpha=0.2, lw=0)

        if (
            fever_predictions is not None
            and not fever_predictions.empty
            and abx_day is not None
        ):
            p_pred = fever_predictions[fever_predictions["pid"] == pid]
            if not p_pred.empty:
                prob = float(p_pred.iloc[0]["prob_fever_by_tau_mean"])
                ax.annotate(
                    f"P(Fever|ABX)={prob:.0%}",
                    xy=(abx_day, y_low + (y_high - y_low) * 0.1),
                    xytext=(5, 0),
                    textcoords="offset points",
                    ha="left",
                    va="center",
                    fontsize=8,
                    color="#d62728",
                    fontweight="bold",
                )

        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_low, y_high)
        ax.set_xticks(day_ticks)
        ax.set_xticklabels([str(day) for day in day_ticks])
        ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
        ax.grid(axis="x", linestyle="--", linewidth=0.5, alpha=0.4)
        ax.grid(axis="y", linestyle=":", linewidth=0.45, alpha=0.3)
        ax.set_ylabel(f"ITX-{itx_id}", rotation=0, ha="right", va="center", labelpad=18)
        ax.text(
            0.995,
            0.92,
            f"max {max_temp_f:.1f} F",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=8,
            color="#444444",
        )

        if idx != n_subplots - 1:
            ax.tick_params(axis="x", labelbottom=False)

    axes_arr[-1].set_xlabel("Study Day (fractional)")
    fig.supylabel("Temperature (F)")
    plt.show()


ENDPOINT_PLOT_SPECS: list[tuple[str, str, str]] = [
    (
        "appendix_e_moderate_to_severe",
        "Appendix E Moderate/Severe",
        "Appendix E Moderate/Severe",
    ),
    ("any3_maclennan", "MacLennan Consensus Definition", "MacLennan"),
    ("appendix_e_any", "Appendix E Any Shigellosis", "Appendix E Any"),
    (
        "historical_cvd_any_shigellosis",
        "Historical CVD Any Shigellosis",
        "Historical CVD Any",
    ),
    (
        "historical_cvd_severe_shigellosis",
        "Historical CVD Severe Shigellosis",
        "Historical CVD Severe",
    ),
]


def _with_endpoint_aliases(frame: pd.DataFrame, *, value_suffix: str) -> pd.DataFrame:
    aliases = {
        "appendix_e_moderate_to_severe": "any3_strict",
        "appendix_e_any": "any_shigellosis",
    }
    frame_local = frame.copy()
    for canonical, legacy in aliases.items():
        canonical_col = f"{canonical}{value_suffix}"
        legacy_col = f"{legacy}{value_suffix}"
        if (
            canonical_col not in frame_local.columns
            and legacy_col in frame_local.columns
        ):
            frame_local[canonical_col] = frame_local[legacy_col]
    return frame_local


def _available_endpoint_specs(
    frame: pd.DataFrame,
    *,
    value_suffix: str,
) -> list[tuple[str, str, str]]:
    frame_local = _with_endpoint_aliases(frame, value_suffix=value_suffix)

    required_core = {"appendix_e_moderate_to_severe", "any3_maclennan"}
    missing_core = sorted(
        f"{base}{value_suffix}"
        for base in required_core
        if f"{base}{value_suffix}" not in frame_local.columns
    )
    if missing_core:
        raise ValueError(f"endpoint table missing required columns: {missing_core}")

    available: list[tuple[str, str, str]] = []
    for base, full_label, short_label in ENDPOINT_PLOT_SPECS:
        value_col = f"{base}{value_suffix}"
        if value_col in frame_local.columns:
            available.append((value_col, full_label, short_label))
    return available


def plot_endpoint_day_fractions(
    arm_day: pd.DataFrame,
    *,
    vertical_layout: bool = False,
    day_ticks: list[int] | None = None,
) -> None:
    """Plot arm-level average fraction of day meeting endpoint definitions."""
    if arm_day.empty:
        print("No endpoint day-fraction summaries found.")
        return

    required_cols = {"arm", "study_day"}
    if not required_cols.issubset(arm_day.columns):
        missing = sorted(required_cols.difference(arm_day.columns))
        raise ValueError(f"endpoint arm-day table missing required columns: {missing}")

    arm_day_local = _with_endpoint_aliases(arm_day, value_suffix="_frac_day")
    panels = _available_endpoint_specs(arm_day_local, value_suffix="_frac_day")

    apply_plot_style()

    df = arm_day_local.copy()
    df["treatment"] = df["arm"].astype(int)
    df = df[df["study_day"] != 0].copy()
    all_days = sorted(df["study_day"].astype(int).unique().tolist())
    if day_ticks is None:
        plot_days = all_days
    else:
        plot_days = sorted({int(day) for day in day_ticks if int(day) != 0})
        if not plot_days:
            raise ValueError("day_ticks must contain at least one non-zero study day")

    n_panels = len(panels)
    if vertical_layout:
        fig, axes = plt.subplots(
            n_panels, 1, figsize=(8.8, 4.1 * n_panels), sharey=True
        )
    else:
        fig, axes = plt.subplots(
            1, n_panels, figsize=(5.4 * n_panels, 5.8), sharey=True
        )
    axes_arr = np.atleast_1d(axes).ravel()
    bar_width = 0.38
    offsets = {0: -bar_width / 2, 1: bar_width / 2}

    for ax, (value_col, title, _short_label) in zip(axes_arr, panels):
        for t in [0, 1]:
            arm_df = (
                df[df["treatment"] == t]
                .set_index("study_day")
                .reindex(plot_days)
                .reset_index()
            )
            x = (
                _study_day_axis_values(arm_df["study_day"].to_numpy(dtype=int))
                + offsets[t]
            )
            y = arm_df[value_col].fillna(0).to_numpy(dtype=float)
            ax.bar(
                x,
                y,
                width=bar_width,
                color=ARM_COLORS[t],
                alpha=0.85,
                label=ARM_LABELS[t],
            )

        ax.set_title(title)
        ax.set_ylabel("Average Fraction of Day")
        _set_study_day_ticks(ax, plot_days)
        ax.set_xlabel("Study Day")
        ax.grid(axis="x", linestyle="--", linewidth=0.5, alpha=0.4)
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))

    handles = [
        Patch(facecolor=ARM_COLORS[0], edgecolor="black", label=ARM_LABELS[0]),
        Patch(facecolor=ARM_COLORS[1], edgecolor="black", label=ARM_LABELS[1]),
    ]
    axes_arr[0].legend(handles=handles, loc="upper right", frameon=True)
    fig.tight_layout()
    plt.show()


def plot_endpoint_duration_summaries(participant_duration: pd.DataFrame) -> None:
    """Plot participant-level endpoint duration summaries by treatment arm."""
    if participant_duration.empty:
        print("No endpoint participant duration summaries found.")
        return

    required_cols = {"arm"}
    if not required_cols.issubset(participant_duration.columns):
        missing = sorted(required_cols.difference(participant_duration.columns))
        raise ValueError(
            f"endpoint participant table missing required columns: {missing}"
        )

    apply_plot_style()

    participant_duration_local = _with_endpoint_aliases(
        participant_duration,
        value_suffix="_seconds",
    )
    panel_specs = _available_endpoint_specs(
        participant_duration_local,
        value_suffix="_seconds",
    )
    definition_labels = {
        value_col: full_label for value_col, full_label, _ in panel_specs
    }
    panel_order = [full_label for _, full_label, _ in panel_specs]
    panel_short_labels = {
        full_label: short_label for _, full_label, short_label in panel_specs
    }

    df = participant_duration_local.copy()
    df["treatment"] = df["arm"].astype(int)

    long_df = (
        df.melt(
            id_vars=["treatment"],
            value_vars=list(definition_labels.keys()),
            var_name="definition_col",
            value_name="duration_seconds",
        )
        .assign(
            definition=lambda frame: frame["definition_col"].map(definition_labels),
            duration_hours=lambda frame: (
                pd.to_numeric(frame["duration_seconds"], errors="coerce") / 3600.0
            ),
        )
        .dropna(subset=["duration_hours"])
    )

    if long_df.empty:
        print("No non-missing participant durations found for plotting.")
        return

    long_df["duration_hours"] = long_df["duration_hours"].clip(lower=0.0)

    bar_width = 0.32
    offsets = {0: -bar_width / 2, 1: bar_width / 2}

    panel_bins: dict[str, int] = {}
    for definition in panel_order:
        panel_hours = long_df.loc[
            long_df["definition"] == definition,
            "duration_hours",
        ]
        panel_max_hours = float(panel_hours.max()) if not panel_hours.empty else 0.0
        panel_bins[definition] = max(1, int(np.ceil(panel_max_hours / 12.0)))

    n_panels = len(panel_order)
    fig, axes = plt.subplots(
        1,
        n_panels,
        figsize=(5.4 * n_panels, 6.2),
        sharey=True,
        layout="constrained",
    )
    handles = [
        Patch(facecolor=ARM_COLORS[0], edgecolor="white", label=ARM_LABELS[0]),
        Patch(facecolor=ARM_COLORS[1], edgecolor="white", label=ARM_LABELS[1]),
    ]
    for ax, definition in zip(np.atleast_1d(axes).ravel(), panel_order):
        panel_df = long_df[long_df["definition"] == definition]
        n_bins = panel_bins[definition]
        bucket_labels = []
        for bin_idx in range(1, n_bins + 1):
            left = int((bin_idx - 1) * 12)
            right = int(bin_idx * 12)
            bucket_labels.append(f"{left}-{right}")
        n_buckets = len(bucket_labels)
        bucket_x = np.arange(n_buckets, dtype=float) * 1.45

        for treatment in [0, 1]:
            subset_hours = panel_df[panel_df["treatment"] == treatment][
                "duration_hours"
            ].to_numpy(dtype=float)
            counts = np.zeros(n_buckets, dtype=int)
            n_participants = int(subset_hours.size)
            if subset_hours.size > 0:
                bin_idx = np.ceil(subset_hours / 12.0).astype(int)
                bin_idx = np.clip(bin_idx, 1, n_bins)
                bin_counts = np.bincount(bin_idx, minlength=n_bins + 1)
                counts[:] = bin_counts[1 : n_bins + 1]
            pct = (
                (counts * 100.0 / n_participants)
                if n_participants > 0
                else counts.astype(float)
            )
            if n_participants > 0 and not np.isclose(
                float(pct.sum()), 100.0, atol=1e-8
            ):
                raise ValueError(
                    "Duration histogram percentages do not sum to 100. "
                    f"definition={definition}, arm={treatment}, sum={float(pct.sum())}"
                )

            ax.bar(
                bucket_x + offsets[treatment],
                pct,
                width=bar_width,
                color=ARM_COLORS[treatment],
                alpha=0.88,
                edgecolor="white",
                linewidth=0.8,
            )

        ax.set_title(panel_short_labels[definition])
        ax.set_xlabel("Illness Duration (hours)")
        ax.set_ylabel("Percent of Participants")
        ax.set_xticks(bucket_x)
        ax.set_xticklabels(bucket_labels)
        ax.set_xlim(bucket_x[0] - 0.7, bucket_x[-1] + 0.7)
        ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.4)
        ax.set_axisbelow(True)
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=100.0, decimals=0))
        ax.legend(handles=handles, frameon=True, loc="upper right")

    plt.show()

    avg_df = (
        long_df.groupby(["definition", "treatment"], as_index=False)
        .agg(mean_hours=("duration_hours", "mean"))
        .copy()
    )

    fig, ax = plt.subplots(figsize=(3.2 * n_panels + 3.0, 5.6), layout="constrained")
    x = np.arange(len(panel_order), dtype=float) * 1.55
    bar_width = 0.34
    offsets = {0: -bar_width / 2, 1: bar_width / 2}

    containers = []
    for treatment in [0, 1]:
        vals = (
            avg_df[avg_df["treatment"] == treatment]
            .set_index("definition")
            .reindex(panel_order)["mean_hours"]
            .fillna(0.0)
            .to_numpy(dtype=float)
        )
        container = ax.bar(
            x + offsets[treatment],
            vals,
            width=bar_width,
            color=ARM_COLORS[treatment],
            alpha=0.85,
            edgecolor="white",
            linewidth=0.8,
            label=ARM_LABELS[treatment],
        )
        containers.append(container)

    ax.set_xticks(x)
    ax.set_xticklabels([panel_short_labels[name] for name in panel_order])
    ax.set_ylabel("Duration (hours)")
    ax.set_title("Average Illness Duration")
    ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.4)
    ax.set_axisbelow(True)
    ax.legend(frameon=True, loc="upper right")
    for container in containers:
        ax.bar_label(container, fmt="%.1f", padding=3)
    max_avg = float(avg_df["mean_hours"].max()) if not avg_df.empty else 0.0
    ax.set_ylim(0, max(1.0, max_avg * 1.2))
    plt.show()

    never_df = (
        long_df.assign(never_qualified=lambda frame: frame["duration_hours"] <= 0)
        .groupby(["definition", "treatment"], as_index=False)
        .agg(n_never=("never_qualified", "sum"))
        .copy()
    )
    totals_df = long_df.groupby(["definition", "treatment"], as_index=False).agg(
        n_total=("duration_hours", "size")
    )
    never_df = never_df.merge(totals_df, on=["definition", "treatment"], how="left")
    never_df["pct_never"] = np.where(
        never_df["n_total"] > 0,
        never_df["n_never"] * 100.0 / never_df["n_total"],
        0.0,
    )

    fig, ax = plt.subplots(figsize=(3.2 * n_panels + 3.0, 5.6), layout="constrained")
    containers = []
    for treatment in [0, 1]:
        vals = (
            never_df[never_df["treatment"] == treatment]
            .set_index("definition")
            .reindex(panel_order)["pct_never"]
            .fillna(0.0)
            .to_numpy(dtype=float)
        )
        container = ax.bar(
            x + offsets[treatment],
            vals,
            width=bar_width,
            color=ARM_COLORS[treatment],
            alpha=0.85,
            edgecolor="white",
            linewidth=0.8,
            label=ARM_LABELS[treatment],
        )
        containers.append(container)

    ax.set_xticks(x)
    ax.set_xticklabels([panel_short_labels[name] for name in panel_order])
    ax.set_ylabel("Percent of Participants")
    ax.set_title("Never Qualified")
    ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.4)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=100.0, decimals=0))
    ax.legend(frameon=True, loc="upper right")
    for container in containers:
        ax.bar_label(container, fmt="%.1f%%", padding=3)
    max_never = float(never_df["pct_never"].max()) if not never_df.empty else 0.0
    ax.set_ylim(0, max(1.0, max_never * 1.2))
    plt.show()


def plot_maclennan_day_fractions(
    arm_day: pd.DataFrame,
    *,
    vertical_layout: bool = False,
    day_ticks: list[int] | None = None,
) -> None:
    plot_endpoint_day_fractions(
        arm_day,
        vertical_layout=vertical_layout,
        day_ticks=day_ticks,
    )


def plot_maclennan_duration_summaries(participant_duration: pd.DataFrame) -> None:
    plot_endpoint_duration_summaries(participant_duration)


def plot_endpoint_participant_trajectories(
    trajectory_df: pd.DataFrame,
    *,
    max_participants_per_figure: int = 12,
) -> None:
    """Plot participant endpoint trajectories with one line per definition."""
    if trajectory_df.empty:
        print("No endpoint trajectory rows available for plotting.")
        return

    required = {"pid", "study_time", "endpoint_definition", "state"}
    if not required.issubset(trajectory_df.columns):
        missing = sorted(required.difference(trajectory_df.columns))
        raise ValueError(f"trajectory dataframe missing required columns: {missing}")

    apply_plot_style()
    df = trajectory_df.copy()
    df["pid"] = pd.to_numeric(df["pid"], errors="coerce").astype("Int64")
    df["state"] = pd.to_numeric(df["state"], errors="coerce").fillna(0).astype(int)
    df = df.dropna(subset=["pid"]).copy()

    ordered_definitions = [
        spec[0]
        for spec in ENDPOINT_PLOT_SPECS
        if spec[0] in set(df["endpoint_definition"].astype(str))
    ]
    if not ordered_definitions:
        ordered_definitions = sorted(
            df["endpoint_definition"].astype(str).unique().tolist()
        )

    label_map = {spec[0]: spec[2] for spec in ENDPOINT_PLOT_SPECS}
    color_map = {
        "appendix_e_moderate_to_severe": "#1f77b4",
        "appendix_e_any": "#ff7f0e",
        "any3_maclennan": "#2ca02c",
        "historical_cvd_any_shigellosis": "#d62728",
        "historical_cvd_severe_shigellosis": "#8c564b",
    }

    participant_ids = sorted(df["pid"].astype(int).unique().tolist())
    if not participant_ids:
        print("No participant IDs available for endpoint trajectories.")
        return

    total = len(participant_ids)
    batches = [
        participant_ids[i : i + max_participants_per_figure]
        for i in range(0, total, max_participants_per_figure)
    ]

    lane_offsets = np.arange(len(ordered_definitions), dtype=float) * 1.15
    lane_labels = [label_map.get(defn, defn) for defn in ordered_definitions]

    for batch_index, batch_ids in enumerate(batches, start=1):
        n = len(batch_ids)
        fig, axes = plt.subplots(
            n,
            1,
            figsize=(13.5, max(2.0 * n, 4.0)),
            sharex=True,
            layout="constrained",
        )
        axes_arr = np.atleast_1d(axes).ravel()

        for ax, pid in zip(axes_arr, batch_ids, strict=False):
            participant_df = df[df["pid"].astype(int) == int(pid)].copy()
            for lane_idx, definition in enumerate(ordered_definitions):
                line_df = participant_df[
                    participant_df["endpoint_definition"].astype(str) == definition
                ].sort_values("study_time")
                if line_df.empty:
                    continue
                y = line_df["state"].to_numpy(dtype=float) + lane_offsets[lane_idx]
                ax.step(
                    line_df["study_time"].to_numpy(dtype=float),
                    y,
                    where="post",
                    linewidth=1.6,
                    color=color_map.get(definition, "#444444"),
                    alpha=0.95,
                )

            ax.set_yticks(lane_offsets + 0.5)
            ax.set_yticklabels(lane_labels, fontsize=8)
            ax.set_ylim(-0.2, lane_offsets[-1] + 1.2)
            ax.grid(axis="x", linestyle="--", linewidth=0.5, alpha=0.35)
            ax.grid(axis="y", linestyle=":", linewidth=0.4, alpha=0.25)
            ax.set_ylabel(f"PID {int(pid)}", rotation=0, labelpad=24, va="center")

        axes_arr[-1].set_xlabel("Study Day (fractional axis)")
        handles = [
            Line2D(
                [0],
                [0],
                color=color_map.get(defn, "#444444"),
                lw=2,
                label=label_map.get(defn, defn),
            )
            for defn in ordered_definitions
        ]
        axes_arr[0].legend(
            handles=handles, loc="upper right", frameon=True, ncol=min(3, len(handles))
        )
        fig.suptitle(
            f"Participant Endpoint State Trajectories (batch {batch_index}/{len(batches)})",
            fontsize=13,
        )
        plt.show()
