"""Higher-level derived tables and contrast computations for the publications.

This module supplies the functions called from the .qmd files to produce
endpoint duration summaries, k-sensitivity tables, treatment contrasts,
and other manuscript numbers that are not simple posterior summaries.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from shigactive.config import CONFIG_PATH, PROJECT_ROOT
from shigactive.analysis.endpoint_cut_model import EndpointCutModel
from shigactive.reporting.plots import ENDPOINT_PLOT_SPECS
from shigactive.reporting.timeseries_glm_reporting import (
    load_timeseries_glm_comparison_fits,
)
from shigactive.study.settings import ShigActiveSettings


PUBLICATION_ENDPOINT_DEFINITIONS = [
    "appendix_e_moderate_to_severe",
    "appendix_e_any",
    "any3_maclennan",
]


def load_publication_settings(*, outputs_dir: Path) -> Any:
    reporting_context_path = outputs_dir / "reports" / "reporting_context.json"
    config_path = CONFIG_PATH
    if reporting_context_path.exists():
        try:
            reporting_context = json.loads(
                reporting_context_path.read_text(encoding="utf-8")
            )
        except json.JSONDecodeError:
            reporting_context = {}
        context_path = str(reporting_context.get("config_path", "")).strip()
        if context_path:
            candidate = Path(context_path)
            config_path = candidate if candidate.is_absolute() else PROJECT_ROOT / candidate

    return ShigActiveSettings.from_yaml(config_path)


def _fallback_label(endpoint_definition: str) -> str:
    words = str(endpoint_definition).strip().replace("_", " ").split()
    if not words:
        return "Endpoint"
    return " ".join(word.capitalize() for word in words)


def configured_endpoint_specs(*, settings: Any) -> list[dict[str, str]]:
    label_map = {
        definition: {"full_label": full_label, "short_label": short_label}
        for definition, full_label, short_label in ENDPOINT_PLOT_SPECS
    }
    endpoint_definitions = [
        str(definition).strip()
        for definition in settings.models.endpoint_cut_model.endpoint_definitions
    ]
    endpoint_definitions = [definition for definition in endpoint_definitions if definition]

    specs: list[dict[str, str]] = []
    for endpoint_definition in endpoint_definitions:
        labels = label_map.get(endpoint_definition, {})
        full_label = str(labels.get("full_label", _fallback_label(endpoint_definition)))
        short_label = str(labels.get("short_label", full_label))
        specs.append(
            {
                "definition": endpoint_definition,
                "full_label": full_label,
                "short_label": short_label,
            }
        )
    return specs


def publication_endpoint_specs(*, settings: Any) -> list[dict[str, str]]:
    settings_specs = {
        spec["definition"]: spec for spec in configured_endpoint_specs(settings=settings)
    }
    publication_specs = [
        settings_specs[endpoint_definition]
        for endpoint_definition in PUBLICATION_ENDPOINT_DEFINITIONS
        if endpoint_definition in settings_specs
    ]
    return publication_specs or list(settings_specs.values())


def _endpoint_cut_model_definition_root(
    *, outputs_dir: Path, endpoint_definition: str, output_tag: str = ""
) -> Path:
    return EndpointCutModel.definition_root(
        outputs_dir=outputs_dir,
        endpoint_definition=endpoint_definition,
        output_tag=output_tag,
    )


def safe_load_timeseries_fits(*, outputs_dir: Path) -> dict[str, Any]:
    try:
        fits = load_timeseries_glm_comparison_fits(outputs_dir=outputs_dir)
    except Exception as exc:  # pragma: no cover - defensive reporting path
        return {"fits": {}, "error": str(exc)}
    return {"fits": fits, "error": ""}


def safe_load_endpoint_duration_bundles(
    *,
    outputs_dir: Path,
    endpoint_specs: list[dict[str, str]],
    output_suffix: str = "",
) -> dict[str, dict[str, Any]]:
    bundles: dict[str, dict[str, Any]] = {}
    for spec in endpoint_specs:
        endpoint_definition = spec["definition"]
        try:
            bundle = EndpointCutModel.load_latest_duration_bundle(
                outputs_dir=outputs_dir,
                endpoint_definition=endpoint_definition,
                output_suffix=output_suffix,
            )
            bundles[endpoint_definition] = {
                "bundle": bundle,
                "error": "",
                **spec,
            }
        except Exception as exc:  # pragma: no cover - defensive reporting path
            bundles[endpoint_definition] = {
                "bundle": None,
                "error": str(exc),
                **spec,
            }
    return bundles


def endpoint_duration_summary_table(
    *, endpoint_bundles: dict[str, dict[str, Any]]
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for endpoint_definition, payload in endpoint_bundles.items():
        row = {
            "endpoint_definition": endpoint_definition,
            "endpoint_label": payload["full_label"],
            "status": "available" if payload.get("bundle") is not None else "missing",
            "mean_duration_placebo_hours": np.nan,
            "mean_duration_treatment_hours": np.nan,
            "mean_duration_contrast_hours": np.nan,
            "contrast_q025_hours": np.nan,
            "contrast_q975_hours": np.nan,
            "probability_direction": np.nan,
            "working_draw_count": np.nan,
            "manifest_path": "",
            "error": payload.get("error", ""),
        }
        bundle = payload.get("bundle")
        if bundle is not None:
            summary = bundle.get("duration_summary", {}).get(
                "duration_posterior_summaries", {}
            )
            placebo = summary.get("duration_mean_placebo", {})
            treatment = summary.get("duration_mean_treatment", {})
            contrast = summary.get("duration_mean_contrast", {})
            row.update(
                {
                    "mean_duration_placebo_hours": placebo.get("mean", np.nan),
                    "mean_duration_treatment_hours": treatment.get("mean", np.nan),
                    "mean_duration_contrast_hours": contrast.get("mean", np.nan),
                    "contrast_q025_hours": contrast.get("q025", np.nan),
                    "contrast_q975_hours": contrast.get("q975", np.nan),
                    "probability_direction": contrast.get(
                        "probability_direction", np.nan
                    ),
                    "working_draw_count": bundle.get("duration_summary", {}).get(
                        "working_draw_count", np.nan
                    ),
                    "manifest_path": bundle.get("manifest_path", ""),
                }
            )
        rows.append(row)
    return pd.DataFrame(rows)


def endpoint_duration_k_sensitivity_table(
    *, outputs_dir: Path, settings: Any, endpoint_specs: list[dict[str, str]]
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    def _pick_value(summary_row: pd.Series, *keys: str) -> Any:
        for key in keys:
            value = summary_row.get(key, np.nan)
            if not pd.isna(value):
                return value
        return np.nan

    output_tag = str(getattr(settings.models.endpoint_cut_model, "cut_output_tag", ""))
    for spec in endpoint_specs:
        endpoint_definition = spec["definition"]
        definition_root = _endpoint_cut_model_definition_root(
            outputs_dir=outputs_dir,
            endpoint_definition=endpoint_definition,
            output_tag=output_tag,
        )
        candidate_paths = sorted(
            definition_root.glob("k_sensitivity_eval/**/cut_k_sensitivity_summary.csv"),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        summary_path = candidate_paths[0] if candidate_paths else (definition_root / "cut_k_sensitivity_summary.csv")
        if not summary_path.exists():
            continue
        try:
            summary_df = pd.read_csv(summary_path)
        except Exception:
            continue
        if summary_df.empty:
            continue
        for _, summary_row in summary_df.iterrows():
            row = {
                "Definition": spec["full_label"],
                "K": int(summary_row.get("K", np.nan)),
                "Placebo mean duration (h)": _pick_value(
                    summary_row,
                    "expected_duration_mean_placebo_mean",
                    "gcomp_duration_mean_placebo",
                    "main_duration_mean_placebo",
                ),
                "Placebo MCSE (h)": _pick_value(
                    summary_row,
                    "expected_duration_mean_placebo_mcse",
                    "gcomp_duration_mean_placebo_mcse",
                    "main_duration_mean_placebo_mcse",
                ),
                "Treatment mean duration (h)": _pick_value(
                    summary_row,
                    "expected_duration_mean_treatment_mean",
                    "gcomp_duration_mean_treatment",
                    "main_duration_mean_treatment",
                ),
                "Treatment MCSE (h)": _pick_value(
                    summary_row,
                    "expected_duration_mean_treatment_mcse",
                    "gcomp_duration_mean_treatment_mcse",
                    "main_duration_mean_treatment_mcse",
                ),
                "Duration contrast (h)": _pick_value(
                    summary_row,
                    "expected_duration_mean_contrast_mean",
                    "gcomp_duration_mean_contrast",
                    "main_duration_mean_contrast",
                ),
                "Contrast MCSE (h)": _pick_value(
                    summary_row,
                    "expected_duration_mean_contrast_mcse",
                    "gcomp_duration_mean_contrast_mcse",
                    "main_duration_mean_contrast_mcse",
                ),
            }
            placebo_q025 = _pick_value(
                summary_row,
                "expected_duration_mean_placebo_q025",
                "gcomp_duration_mean_placebo_q025",
                "main_duration_mean_placebo_q025",
            )
            placebo_q975 = _pick_value(
                summary_row,
                "expected_duration_mean_placebo_q975",
                "gcomp_duration_mean_placebo_q975",
                "main_duration_mean_placebo_q975",
            )
            treatment_q025 = _pick_value(
                summary_row,
                "expected_duration_mean_treatment_q025",
                "gcomp_duration_mean_treatment_q025",
                "main_duration_mean_treatment_q025",
            )
            treatment_q975 = _pick_value(
                summary_row,
                "expected_duration_mean_treatment_q975",
                "gcomp_duration_mean_treatment_q975",
                "main_duration_mean_treatment_q975",
            )
            q025_value = _pick_value(
                summary_row,
                "expected_duration_mean_contrast_q025",
                "gcomp_duration_mean_contrast_q025",
                "main_duration_mean_contrast_q025",
            )
            q975_value = _pick_value(
                summary_row,
                "expected_duration_mean_contrast_q975",
                "gcomp_duration_mean_contrast_q975",
                "main_duration_mean_contrast_q975",
            )
            if not pd.isna(placebo_q025) and not pd.isna(placebo_q975):
                row["Placebo 95% CrI (h)"] = f"[{placebo_q025:.1f}, {placebo_q975:.1f}]"
            if not pd.isna(treatment_q025) and not pd.isna(treatment_q975):
                row["Treatment 95% CrI (h)"] = f"[{treatment_q025:.1f}, {treatment_q975:.1f}]"
            if not pd.isna(q025_value) and not pd.isna(q975_value):
                row["Contrast 95% CrI (h)"] = f"[{q025_value:.1f}, {q975_value:.1f}]"
            rows.append(row)
    return pd.DataFrame(rows)


def endpoint_contrast_draws(
    *, endpoint_bundles: dict[str, dict[str, Any]], endpoint_definition: str
) -> np.ndarray | None:
    payload = endpoint_bundles.get(endpoint_definition, {})
    bundle = payload.get("bundle")
    if bundle is None:
        return None
    duration_draws = bundle.get("duration_draws")
    if duration_draws is None or "duration_mean_contrast" not in duration_draws:
        return None
    return duration_draws["duration_mean_contrast"].to_numpy(dtype=float)
