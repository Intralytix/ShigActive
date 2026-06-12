"""Quarto-driven publication rendering for the ShigActive reports.

Provides the CLI action that writes a small JSON context payload and
then invokes `quarto render` on the three committed self-contained
( embed-resources ) .qmd files. The resulting HTMLs are the canonical
publication artifacts for this reduced repo.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess

from shigactive.config import PROJECT_ROOT
from shigactive.workflow import ActionResult


def publication_targets() -> list[Path]:
    """Return the list of .qmd files that constitute the publication reports."""
    publication_dir = Path(__file__).resolve().parent
    return [
        publication_dir / "timeseries_glm_observed_data.qmd",
        publication_dir / "timeseries_glm_methods.qmd",
        publication_dir / "timeseries_glm_results.qmd",
    ]


def write_reporting_context(
    *,
    outputs_dir: Path,
    config_path: Path,
    action_results: list[ActionResult] | None = None,
) -> Path:
    """Write the JSON payload consumed by the publication .qmd files.

    The payload contains recent action metadata and validation run info so
    that the Quarto reports can render numbers, tables, and figure references
    without hard-coding study-specific values.
    """
    report_dir = outputs_dir / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    recent_actions = action_results or []
    payload = {
        "study": "shigactive",
        "config_path": str(config_path),
        "recent_actions": [
            {
                "action": result.action,
                "model": result.model,
                "message": result.message,
                "metadata": dict(result.metadata),
            }
            for result in recent_actions
        ],
        "validation": {},
    }
    for result in reversed(recent_actions):
        if result.action != "validate":
            continue
        payload["validation"] = {
            "model": result.model,
            "run_group_uuid": str(result.metadata.get("run_group_uuid", "")),
            "manifest_path": str(result.metadata.get("validation_manifest_path", "")),
            "validation_root": str(result.metadata.get("validation_root", "")),
            "run_count": int(result.metadata.get("run_count", 0) or 0),
        }
        break
    report_path = report_dir / "reporting_context.json"
    report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return report_path


def publication_output_dir(outputs_dir: Path) -> Path:
    return outputs_dir / "reports" / "publication"


def rendered_publication_outputs(target: Path) -> list[Path]:
    outputs = [target.with_suffix(".html")]
    if target.name == "timeseries_glm_methods.qmd":
        outputs.append(target.with_suffix(".docx"))
    return outputs


def copy_rendered_publication_outputs(
    *,
    targets: list[Path],
    outputs_dir: Path,
) -> list[Path]:
    destination_dir = publication_output_dir(outputs_dir)
    destination_dir.mkdir(parents=True, exist_ok=True)
    copied: list[Path] = []
    for target in targets:
        for source_path in rendered_publication_outputs(target):
            if not source_path.exists():
                continue
            destination_path = destination_dir / source_path.name
            shutil.copy2(source_path, destination_path)
            copied.append(destination_path)
    return copied


def copy_generated_publication_assets(
    *, outputs_dir: Path, publication_dir: Path
) -> list[Path]:
    destination_dir = publication_output_dir(outputs_dir)
    copied: list[Path] = []
    for dirname in ("_generated_figures", "_generated_pgms"):
        source_dir = publication_dir / dirname
        destination_asset_dir = destination_dir / dirname
        if not source_dir.exists():
            continue
        destination_asset_dir.mkdir(parents=True, exist_ok=True)
        for source_path in source_dir.iterdir():
            if not source_path.is_file():
                continue
            destination_path = destination_asset_dir / source_path.name
            shutil.copy2(source_path, destination_path)
            copied.append(destination_path)
    return copied


def render_publications(
    *,
    outputs_dir: Path,
    config_path: Path,
    action_results: list[ActionResult] | None = None,
    include_code_appendix: bool = False,
) -> ActionResult:
    """Render the three publication reports via Quarto.

    Writes reporting_context.json into outputs_dir/reports, sets the
    INCLUDE_CODE_APPENDIX env var for the optional appendix, then runs
    `quarto render` for each target .qmd (from the repo root so that
    relative includes and src/ references resolve).

    Returns an ActionResult listing the rendered .qmd/.html paths plus the
    context JSON.
    """
    report_path = write_reporting_context(
        outputs_dir=outputs_dir,
        config_path=config_path,
        action_results=action_results,
    )
    env = os.environ.copy()
    env["INCLUDE_CODE_APPENDIX"] = "1" if include_code_appendix else "0"
    env["SHIGACTIVE_OUTPUTS_DIR"] = str(outputs_dir)
    env["SHIGACTIVE_PUBLICATION_FIGURE_DIR"] = "_generated_figures"
    env["SHIGACTIVE_PUBLICATION_PGM_DIR"] = "_generated_pgms"
    rendered_targets: list[Path] = []
    targets = publication_targets()
    for target in targets:
        subprocess.run(
            ["quarto", "render", str(target)],
            cwd=target.parent,
            env=env,
            check=True,
        )
        rendered_targets.append(target)
    copied_outputs = copy_rendered_publication_outputs(
        targets=rendered_targets,
        outputs_dir=outputs_dir,
    )
    copied_assets = copy_generated_publication_assets(
        outputs_dir=outputs_dir,
        publication_dir=targets[0].parent,
    )
    return ActionResult(
        action="reporting",
        study="shigactive",
        message="rendered publication reports",
        artifacts=[report_path, *copied_outputs, *copied_assets],
        metadata={
            "rendered_targets": [str(path) for path in rendered_targets],
            "publication_output_dir": str(publication_output_dir(outputs_dir)),
            "copied_outputs": [str(path) for path in copied_outputs],
            "copied_assets": [str(path) for path in copied_assets],
        },
    )
