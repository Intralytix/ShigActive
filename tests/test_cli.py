from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from shigactive import cli
from shigactive.config import resolve_outputs_dir
from shigactive.workflow import ActionResult, StudyExecutionContext


class _Settings:
    class _Study:
        outputs_dir = resolve_outputs_dir()

    study = _Study()


def test_run_all_order(monkeypatch):
    calls: list[str] = []
    context = StudyExecutionContext(
        study_name="shigactive",
        config_path=Path("configs/shigactive.yaml"),
        outputs_dir=resolve_outputs_dir(),
        settings=_Settings(),
    )

    monkeypatch.setattr(cli, "build_study_context", lambda *args, **kwargs: context)
    monkeypatch.setattr(
        cli,
        "run_fit_timeseries",
        lambda ctx: calls.append("fit-timeseries")
        or ActionResult(action="fit", study="shigactive", model="timeseries_glm"),
    )
    monkeypatch.setattr(
        cli,
        "run_validate_timeseries",
        lambda ctx: calls.append("validate-timeseries")
        or ActionResult(action="validate", study="shigactive", model="timeseries_glm"),
    )
    monkeypatch.setattr(
        cli,
        "run_fit_endpoint_cut",
        lambda ctx: calls.append("fit-endpoint-cut")
        or ActionResult(action="fit", study="shigactive", model="endpoint_cut_model"),
    )
    monkeypatch.setattr(
        cli,
        "run_validate_endpoint_cut",
        lambda ctx: calls.append("validate-endpoint-cut")
        or ActionResult(action="validate", study="shigactive", model="endpoint_cut_model"),
    )
    monkeypatch.setattr(
        cli,
        "render_publications",
        lambda **kwargs: calls.append("render-publications")
        or ActionResult(action="reporting", study="shigactive"),
    )

    assert cli.main(["run-all"]) == 0
    assert calls == [
        "fit-timeseries",
        "validate-timeseries",
        "fit-endpoint-cut",
        "validate-endpoint-cut",
        "render-publications",
    ]


def test_render_publications_passes_include_code_appendix(monkeypatch):
    context = StudyExecutionContext(
        study_name="shigactive",
        config_path=Path("configs/shigactive.yaml"),
        outputs_dir=resolve_outputs_dir(),
        settings=_Settings(),
    )
    seen: dict[str, object] = {}

    monkeypatch.setattr(cli, "build_study_context", lambda *args, **kwargs: context)

    def fake_render_publications(**kwargs):
        seen.update(kwargs)
        return ActionResult(action="reporting", study="shigactive")

    monkeypatch.setattr(cli, "render_publications", fake_render_publications)

    assert cli.main(["render-publications", "--include-code-appendix"]) == 0
    assert seen["include_code_appendix"] is True
    assert seen["outputs_dir"] == context.outputs_dir


def test_regenerate_endpoint_timeseries_passes_options(monkeypatch, tmp_path):
    context = StudyExecutionContext(
        study_name="shigactive",
        config_path=Path("configs/shigactive.yaml"),
        outputs_dir=resolve_outputs_dir(),
        settings=_Settings(),
    )
    seen: dict[str, object] = {}

    monkeypatch.setattr(cli, "build_study_context", lambda *args, **kwargs: context)

    def fake_regenerate_endpoint_timeseries(ctx, **kwargs):
        seen["context"] = ctx
        seen.update(kwargs)
        return ActionResult(action="regenerate", study="shigactive")

    monkeypatch.setattr(
        cli,
        "run_regenerate_endpoint_timeseries",
        fake_regenerate_endpoint_timeseries,
    )

    output_dir = tmp_path / "regenerated"
    assert (
        cli.main(
            [
                "regenerate-endpoint-timeseries",
                "--variant",
                "non",
                "--output-dir",
                str(output_dir),
                "--write-dataset-artifacts",
            ]
        )
        == 0
    )
    assert seen["context"] is context
    assert seen["variant"] == "non"
    assert seen["output_dir"] == output_dir
    assert seen["write_dataset_artifacts"] is True


def test_release_archives_passes_options(monkeypatch, tmp_path):
    context = StudyExecutionContext(
        study_name="shigactive",
        config_path=Path("configs/shigactive.yaml"),
        outputs_dir=resolve_outputs_dir(),
        settings=_Settings(),
    )
    seen: dict[str, object] = {}

    monkeypatch.setattr(cli, "build_study_context", lambda *args, **kwargs: context)

    def fake_build_release_archives(ctx, **kwargs):
        seen["context"] = ctx
        seen.update(kwargs)
        return ActionResult(action="archive", study="shigactive")

    monkeypatch.setattr(cli, "run_build_release_archives", fake_build_release_archives)

    output_dir = tmp_path / "release_dist"
    outputs_dir = tmp_path / "outputs"
    assert (
        cli.main(
            [
                "release-archives",
                "--output-dir",
                str(output_dir),
                "--source-outputs-dir",
                str(outputs_dir),
                "--allow-empty",
            ]
        )
        == 0
    )
    assert seen["context"] is context
    assert seen["output_dir"] == output_dir
    assert seen["source_outputs_dir"] == outputs_dir
    assert seen["allow_empty"] is True


def test_build_study_context_resolves_default_outputs_from_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    context = cli.build_study_context(None, caller_cwd=tmp_path)

    assert context.outputs_dir == tmp_path / "outputs"
    assert context.settings.study.outputs_dir == tmp_path / "outputs"


def test_build_study_context_outputs_override_wins(tmp_path):
    context = cli.build_study_context(
        None,
        outputs_dir_override=Path("custom_outputs"),
        caller_cwd=tmp_path,
    )

    assert context.outputs_dir == tmp_path / "custom_outputs"
    assert context.settings.study.outputs_dir == tmp_path / "custom_outputs"


def test_main_passes_global_outputs_dir_to_context(monkeypatch, tmp_path):
    seen: dict[str, object] = {}
    context = StudyExecutionContext(
        study_name="shigactive",
        config_path=Path("configs/shigactive.yaml"),
        outputs_dir=tmp_path / "override",
        settings=_Settings(),
    )

    def fake_build_study_context(config_path, **kwargs):
        seen["config_path"] = config_path
        seen.update(kwargs)
        return context

    monkeypatch.setattr(cli, "build_study_context", fake_build_study_context)
    monkeypatch.setattr(
        cli,
        "run_fit_timeseries",
        lambda ctx: ActionResult(action="fit", study="shigactive", model="timeseries_glm"),
    )

    assert cli.main(["--outputs-dir", str(tmp_path / "override"), "fit-timeseries"]) == 0
    assert seen["outputs_dir_override"] == tmp_path / "override"
    assert seen["caller_cwd"] == Path.cwd()


def test_cli_help_documents_global_outputs_dir(capsys):
    with pytest.raises(SystemExit) as exc_info:
        cli.main(["--help"])

    assert exc_info.value.code == 0
    captured = capsys.readouterr()
    assert "--outputs-dir" in captured.out
    assert "Defaults to ./outputs" in captured.out


def test_release_archives_help_documents_source_outputs_dir(capsys):
    with pytest.raises(SystemExit) as exc_info:
        cli.main(["release-archives", "--help"])

    assert exc_info.value.code == 0
    captured = capsys.readouterr()
    assert "--source-outputs-dir" in captured.out
    assert "--outputs-dir OUTPUTS_DIR" not in captured.out


def test_cli_smoke_all_commands(tmp_path, monkeypatch):
    pytest.importorskip("cmdstanpy")
    if shutil.which("quarto") is None:
        pytest.skip("quarto not installed")

    mini_yaml = tmp_path / "mini.yaml"
    mini_yaml.write_text(
        "\n".join(
            [
                "study:",
                "  outputs_dir: outputs",
                "  variant: adjud",
                "models:",
                "  timeseries_glm:",
                "    runner: {chains: 1, warmup: 20, sampling: 20, parallel_chains: 1}",
                "    validation:",
                "      max_lopo_participants: 1",
                "      prior_profiles: [optimistic]",
                "  aggregate_glm:",
                "    runner: {chains: 1, warmup: 20, sampling: 20, parallel_chains: 1}",
                "  cfu_estimator:",
                "    runner: {chains: 1, warmup: 20, sampling: 20, parallel_chains: 1}",
                "  endpoint_cut_model:",
                "    endpoint_definitions: [appendix_e_moderate_to_severe]",
                "    cut_posterior_draw_count: 4",
                "    cut_fit_concurrency: 4",
                "    cut_duration_working_draws: 20",
                "    runner: {chains: 1, warmup: 20, sampling: 20, parallel_chains: 1}",
                "    validation:",
                "      k_grid: [1, 2]",
            ]
        ),
        encoding="utf-8",
    )

    monkeypatch.chdir(tmp_path)

    assert cli.main(["--config", str(mini_yaml), "run-all"]) == 0
