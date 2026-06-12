"""Top-level CLI for the ShigActive reproducibility workflow.

After `pip install -e .` this module is exposed as `python -m shigactive`
(and the console script `shigactive`).

Commands:
  fit-timeseries / validate-timeseries
  fit-endpoint-cut / validate-endpoint-cut
  fit-aggregate-glm / fit-cfu-estimator
  regenerate-endpoint-timeseries   (writes to cwd or --output-dir by default)
  render-publications
  run-all

All path resolution goes through the central config helpers so that the
package works when installed from an arbitrary working directory. Workflow
outputs default to ./outputs relative to the caller's current working directory.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from shigactive.config import CONFIG_PATH, resolve_outputs_dir
from shigactive.munging.endpoint_rolling import write_endpoint_timeseries_artifacts
from shigactive.release_archives import build_release_archives
from shigactive.analysis.aggregate_glm import AggregateGlmModel
from shigactive.analysis.cfu_estimator import CfuEstimatorModel
from shigactive.analysis.endpoint_cut_model import EndpointCutModel
from shigactive.analysis.timeseries_glm import TimeseriesGlmModel
from shigactive.reporting.publication.render import render_publications
from shigactive.study.settings import ShigActiveSettings
from shigactive.workflow import ActionResult, ModelExecutionContext, StudyExecutionContext


def build_study_context(
    config_path: Path | None,
    *,
    outputs_dir_override: Path | None = None,
    caller_cwd: Path | None = None,
) -> StudyExecutionContext:
    """Create the StudyExecutionContext used by all run_* actions."""
    resolved_config = config_path.resolve() if config_path is not None else CONFIG_PATH
    settings = ShigActiveSettings.from_yaml(resolved_config)
    outputs_dir = resolve_outputs_dir(
        outputs_dir_override or settings.study.outputs_dir,
        cwd=caller_cwd,
    )
    settings.study.outputs_dir = outputs_dir
    return StudyExecutionContext(
        study_name="shigactive",
        config_path=resolved_config,
        outputs_dir=outputs_dir,
        settings=settings,
    )


def _model_context(
    context: StudyExecutionContext,
    *,
    model_name: str,
) -> ModelExecutionContext:
    return ModelExecutionContext(study_context=context, model_name=model_name)


def run_fit_timeseries(context: StudyExecutionContext) -> ActionResult:
    model = TimeseriesGlmModel()
    result = model.fit(_model_context(context, model_name=model.name), context.settings)
    context.action_results.append(result)
    return result


def run_validate_timeseries(context: StudyExecutionContext) -> ActionResult:
    model = TimeseriesGlmModel()
    result = model.validate(_model_context(context, model_name=model.name), context.settings)
    context.action_results.append(result)
    return result


def run_fit_endpoint_cut(context: StudyExecutionContext) -> ActionResult:
    model = EndpointCutModel()
    result = model.fit(_model_context(context, model_name=model.name), context.settings)
    context.action_results.append(result)
    return result


def run_validate_endpoint_cut(context: StudyExecutionContext) -> ActionResult:
    model = EndpointCutModel()
    result = model.validate(_model_context(context, model_name=model.name), context.settings)
    context.action_results.append(result)
    return result


def run_fit_aggregate_glm(context: StudyExecutionContext) -> ActionResult:
    model = AggregateGlmModel()
    result = model.fit(_model_context(context, model_name=model.name), context.settings)
    context.action_results.append(result)
    return result


def run_fit_cfu_estimator(context: StudyExecutionContext) -> ActionResult:
    model = CfuEstimatorModel()
    result = model.fit(_model_context(context, model_name=model.name), context.settings)
    context.action_results.append(result)
    return result


def run_regenerate_endpoint_timeseries(
    context: StudyExecutionContext,
    *,
    variant: str,
    output_dir: Path | None,
    write_dataset_artifacts: bool,
    caller_cwd: Path | None = None,
) -> ActionResult:
    """Regenerate the 60-minute rolling endpoint time series artifacts.

    Writes to the caller's current working directory (or --output-dir)
    by default. The canonical dataset/ is treated as immutable input.
    """
    variants = ("adjud", "non") if variant == "both" else (variant,)

    if write_dataset_artifacts:
        raise RuntimeError(
            "Writing regenerated artifacts directly into the canonical "
            "dataset/ directory is not supported in the publishable "
            "ShigActive artifact. dataset/ is treated as immutable input. "
            "Use --output-dir to choose an explicit destination, or omit "
            "the flag to write next to your current working directory."
        )

    base = caller_cwd or Path.cwd()
    target_dir = (
        (output_dir.resolve() if output_dir is not None else None)
        or (base / "regenerated_dataset")
    )

    artifacts = write_endpoint_timeseries_artifacts(
        output_dataset_dir=target_dir,
        outputs_dir=context.outputs_dir,
        variants=variants,
    )
    result = ActionResult(
        action="regenerate",
        study=context.study_name,
        message=(
            "regenerated endpoint timeseries artifacts "
            f"for {', '.join(variants)} into {target_dir}"
        ),
        artifacts=artifacts,
        metadata={
            "variants": list(variants),
            "output_dataset_dir": str(target_dir),
            "write_dataset_artifacts": bool(write_dataset_artifacts),
        },
    )
    context.action_results.append(result)
    return result


def run_build_release_archives(
    context: StudyExecutionContext,
    *,
    output_dir: Path,
    source_outputs_dir: Path | None,
    allow_empty: bool,
) -> ActionResult:
    archive_outputs_dir = (
        source_outputs_dir.resolve()
        if source_outputs_dir is not None
        else context.outputs_dir
    )
    archives = build_release_archives(
        outputs_dir=archive_outputs_dir,
        output_dir=output_dir,
        allow_empty=allow_empty,
    )
    artifacts: list[Path] = []
    for archive in archives:
        artifacts.extend(
            [archive.archive_path, archive.checksum_path, archive.manifest_path]
        )
    result = ActionResult(
        action="archive",
        study=context.study_name,
        message=f"built {len(archives)} release archive(s) in {output_dir}",
        artifacts=artifacts,
        metadata={
            "outputs_dir": str(archive_outputs_dir),
            "output_dir": str(output_dir),
            "allow_empty": bool(allow_empty),
            "archives": [str(archive.archive_path) for archive in archives],
        },
    )
    context.action_results.append(result)
    return result


def _print_result(result: ActionResult) -> None:
    model_suffix = f" [{result.model}]" if result.model else ""
    message = result.message or "completed"
    print(f"{result.action}{model_suffix}: {message}")
    for artifact in result.artifacts:
        print(f"- {artifact}")


def build_parser() -> argparse.ArgumentParser:
    """Construct the argparse parser for all documented shigactive subcommands."""
    parser = argparse.ArgumentParser(
        description="Run the ShigActive reproducibility workflow."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Config YAML path. Defaults to the bundled configs/shigactive.yaml.",
    )
    parser.add_argument(
        "--outputs-dir",
        type=Path,
        default=None,
        help=(
            "Directory for workflow outputs. Defaults to ./outputs relative to "
            "the current working directory and overrides study.outputs_dir."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("fit-timeseries", help="Fit the main timeseries_glm model")
    subparsers.add_parser(
        "validate-timeseries",
        help="Run timeseries_glm validation workflows",
    )
    subparsers.add_parser(
        "fit-endpoint-cut",
        help="Fit endpoint_cut_model cut-posterior duration workflows",
    )
    subparsers.add_parser(
        "validate-endpoint-cut",
        help="Run endpoint_cut_model cut-posterior validation workflows",
    )
    subparsers.add_parser("fit-aggregate-glm", help="Fit the supporting aggregate_glm model")
    subparsers.add_parser("fit-cfu-estimator", help="Fit the supporting cfu_estimator model")
    render_parser = subparsers.add_parser(
        "render-publications",
        help="Render publication reports and copy artifacts to outputs/reports/publication",
    )
    render_parser.add_argument(
        "--include-code-appendix",
        action="store_true",
        help="Render the optional code appendix in the methods report",
    )
    regen_parser = subparsers.add_parser(
        "regenerate-endpoint-timeseries",
        help="Regenerate endpoint_timeseries_60min parquet artifacts from cleaned inputs",
    )
    regen_parser.add_argument(
        "--variant",
        choices=["adjud", "non", "both"],
        default="both",
        help="Which endpoint artifact variant to regenerate",
    )
    regen_parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Directory where regenerated endpoint parquet artifacts should be "
            "written. Defaults to ./regenerated_dataset."
        ),
    )
    regen_parser.add_argument(
        "--write-dataset-artifacts",
        action="store_true",
        help="Overwrite the bundled dataset endpoint_timeseries parquet artifacts",
    )
    archive_parser = subparsers.add_parser(
        "release-archives",
        help="Create GitHub Release-ready fit artifact archives",
    )
    archive_parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("release_dist"),
        help=(
            "Directory where release tarballs, checksums, and manifests are "
            "written. Defaults to ./release_dist."
        ),
    )
    archive_parser.add_argument(
        "--source-outputs-dir",
        type=Path,
        default=None,
        help=(
            "Outputs directory to archive from. Defaults to the global "
            "--outputs-dir value or ./outputs."
        ),
    )
    archive_parser.add_argument(
        "--outputs-dir",
        dest="source_outputs_dir",
        type=Path,
        default=None,
        help=argparse.SUPPRESS,
    )
    archive_parser.add_argument(
        "--allow-empty",
        action="store_true",
        help="Skip models with no release fit artifacts instead of failing",
    )
    run_all_parser = subparsers.add_parser(
        "run-all",
        help="Run timeseries fit, validations, endpoint cut workflows, and publications",
    )
    run_all_parser.add_argument(
        "--include-code-appendix",
        action="store_true",
        help="Render the optional code appendix in the methods report",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Main entry point for the shigactive CLI.

    Captures the caller's cwd early (for regeneration policy), parses
    args, builds the study context, dispatches to the requested command,
    prints results, and returns an exit code.
    """
    caller_cwd = Path.cwd()

    parser = build_parser()
    args = parser.parse_args(argv)
    context = build_study_context(
        args.config,
        outputs_dir_override=args.outputs_dir,
        caller_cwd=caller_cwd,
    )

    results: list[ActionResult] = []
    if args.command == "fit-timeseries":
        results.append(run_fit_timeseries(context))
    elif args.command == "validate-timeseries":
        results.append(run_validate_timeseries(context))
    elif args.command == "fit-endpoint-cut":
        results.append(run_fit_endpoint_cut(context))
    elif args.command == "validate-endpoint-cut":
        results.append(run_validate_endpoint_cut(context))
    elif args.command == "fit-aggregate-glm":
        results.append(run_fit_aggregate_glm(context))
    elif args.command == "fit-cfu-estimator":
        results.append(run_fit_cfu_estimator(context))
    elif args.command == "render-publications":
        results.append(
            render_publications(
                outputs_dir=context.outputs_dir,
                config_path=context.config_path,
                action_results=context.action_results,
                include_code_appendix=bool(args.include_code_appendix),
            )
        )
    elif args.command == "regenerate-endpoint-timeseries":
        results.append(
            run_regenerate_endpoint_timeseries(
                context,
                variant=str(args.variant),
                output_dir=args.output_dir,
                write_dataset_artifacts=bool(args.write_dataset_artifacts),
                caller_cwd=caller_cwd,
            )
        )
    elif args.command == "release-archives":
        results.append(
            run_build_release_archives(
                context,
                output_dir=args.output_dir,
                source_outputs_dir=args.source_outputs_dir,
                allow_empty=bool(args.allow_empty),
            )
        )
    elif args.command == "run-all":
        results.append(run_fit_timeseries(context))
        results.append(run_validate_timeseries(context))
        results.append(run_fit_endpoint_cut(context))
        results.append(run_validate_endpoint_cut(context))
        results.append(
            render_publications(
                outputs_dir=context.outputs_dir,
                config_path=context.config_path,
                action_results=context.action_results,
                include_code_appendix=bool(args.include_code_appendix),
            )
        )
    else:
        parser.error(f"Unsupported command: {args.command}")

    for result in results:
        _print_result(result)
    return 0


def run() -> None:
    raise SystemExit(main())
