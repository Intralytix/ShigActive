"""Core execution context and result dataclasses for the ShigActive workflow.

These are used by the CLI, models, and reporting layers to thread study
configuration and the resolved outputs directory through the run, and to
collect outcomes from fit, validate, reporting, and regeneration actions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class StudyExecutionContext:
    """Study-level execution state passed to actions.

    Attributes:
        study_name: Short identifier for the study (e.g. "shigactive").
        config_path: Absolute path to the resolved YAML config, or None.
        outputs_dir: Absolute directory under which model artifacts are written.
        settings: The loaded and validated ShigActiveSettings instance.
        action_results: List of ActionResult objects appended during the run.
    """

    study_name: str
    config_path: Path
    outputs_dir: Path
    settings: Any
    action_results: list[Any] = field(default_factory=list)


@dataclass
class ModelExecutionContext:
    """Per-model execution context derived from a study context.

    Attributes:
        study_context: The parent StudyExecutionContext.
        model_name: The name of the model being run (e.g. "timeseries_glm").
    """

    study_context: StudyExecutionContext
    model_name: str


@dataclass
class ActionResult:
    """Outcome of a top-level action (fit, validate, render, regenerate, ...).

    Attributes:
        action: Short action name (e.g. "fit", "validate", "reporting").
        study: Study identifier.
        model: Model name when the action is model-specific, else None.
        message: Human-readable summary.
        artifacts: List of Path objects written by the action.
        metadata: Arbitrary extra information for debugging or reporting.
    """

    action: str
    study: str
    model: str | None = None
    message: str = ""
    artifacts: list[Path] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
