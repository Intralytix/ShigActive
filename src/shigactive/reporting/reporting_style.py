"""Plot styling constants and helpers used across publication figures.

Centralizes arm labels/colors and grade color ramps so that the three
publication reports produce visually consistent output.
"""

from __future__ import annotations

import matplotlib.pyplot as plt

ARM_LABELS = {0: "Placebo", 1: "Treatment"}
ARM_COLORS = {0: "#4c78a8", 1: "#f58518"}
STOOL_GRADE_COLORS = {
    0: {"g3": "#a6bddb", "g4": "#6baed6", "g5": "#2171b5"},
    1: {"g3": "#fdd0a2", "g4": "#f16913", "g5": "#a63603"},
}
AE_GRADE_COLORS = {
    0: {1: "#a6bddb", 2: "#6baed6", 3: "#2171b5"},
    1: {1: "#fdd0a2", 2: "#f16913", 3: "#a63603"},
}


def apply_plot_style() -> None:
    """Apply a consistent matplotlib rcParams theme for publication plots."""
    plt.rcParams.update(
        {
            "font.size": 13,
            "axes.titlesize": 16,
            "axes.labelsize": 14,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "legend.fontsize": 11,
            "legend.title_fontsize": 12,
        }
    )
