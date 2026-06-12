from __future__ import annotations

import json
from pathlib import Path

from shigactive.reporting.publication import render as publication_render
from shigactive.reporting.publication.render import publication_targets, write_reporting_context
from shigactive.workflow import ActionResult


def test_reporting_context_written_for_publication_render(tmp_path):
    outputs_dir = tmp_path / "outputs"
    config_path = Path("configs/shigactive.yaml")
    action_results = [
        ActionResult(
            action="validate",
            study="shigactive",
            model="timeseries_glm",
            metadata={
                "run_group_uuid": "group-123",
                "validation_manifest_path": str(
                    outputs_dir
                    / "stan_results"
                    / "timeseries_glm_validation"
                    / "validation_manifest.json"
                ),
                "validation_root": str(
                    outputs_dir / "stan_results" / "timeseries_glm_validation"
                ),
                "run_count": 3,
            },
        )
    ]

    context_path = write_reporting_context(
        outputs_dir=outputs_dir,
        config_path=config_path,
        action_results=action_results,
    )

    assert context_path.exists()
    payload = json.loads(context_path.read_text(encoding="utf-8"))
    assert payload["config_path"] == str(config_path)
    assert payload["validation"]["run_group_uuid"] == "group-123"
    assert payload["validation"]["run_count"] == 3


def test_publication_targets_render_observed_data_first():
    targets = publication_targets()

    assert [path.name for path in targets] == [
        "timeseries_glm_observed_data.qmd",
        "timeseries_glm_methods.qmd",
        "timeseries_glm_results.qmd",
    ]


def test_render_publications_sets_outputs_dir_env(monkeypatch, tmp_path):
    outputs_dir = tmp_path / "outputs"
    config_path = Path("configs/shigactive.yaml")
    publication_dir = tmp_path / "publication"
    publication_dir.mkdir()
    generated_figures = publication_dir / "_generated_figures"
    generated_figures.mkdir()
    (generated_figures / "figure.tiff").write_bytes(b"tiff")
    generated_pgms = publication_dir / "_generated_pgms"
    generated_pgms.mkdir()
    (generated_pgms / "pgm.tiff").write_bytes(b"tiff")
    targets = [
        publication_dir / "timeseries_glm_observed_data.qmd",
        publication_dir / "timeseries_glm_methods.qmd",
        publication_dir / "timeseries_glm_results.qmd",
    ]
    for target in targets:
        target.write_text("---\ntitle: test\n---\n", encoding="utf-8")
    seen_envs: list[dict[str, str]] = []

    def fake_run(*args, **kwargs):
        seen_envs.append(dict(kwargs["env"]))
        assert kwargs["cwd"] == publication_dir
        target = Path(args[0][2])
        target.with_suffix(".html").write_text("<html></html>", encoding="utf-8")
        if target.name == "timeseries_glm_methods.qmd":
            target.with_suffix(".docx").write_bytes(b"docx")

    monkeypatch.setattr(publication_render.subprocess, "run", fake_run)
    monkeypatch.setattr(publication_render, "publication_targets", lambda: targets)

    result = publication_render.render_publications(
        outputs_dir=outputs_dir,
        config_path=config_path,
    )

    assert result.action == "reporting"
    assert len(seen_envs) == len(targets)
    assert all(env["SHIGACTIVE_OUTPUTS_DIR"] == str(outputs_dir) for env in seen_envs)
    assert all(
        env["SHIGACTIVE_PUBLICATION_FIGURE_DIR"] == "_generated_figures"
        for env in seen_envs
    )
    assert all(
        env["SHIGACTIVE_PUBLICATION_PGM_DIR"] == "_generated_pgms"
        for env in seen_envs
    )
    publication_output_dir = outputs_dir / "reports" / "publication"
    assert (publication_output_dir / "timeseries_glm_observed_data.html").exists()
    assert (publication_output_dir / "timeseries_glm_methods.html").exists()
    assert (publication_output_dir / "timeseries_glm_methods.docx").exists()
    assert (publication_output_dir / "timeseries_glm_results.html").exists()
    assert (publication_output_dir / "_generated_figures" / "figure.tiff").exists()
    assert (publication_output_dir / "_generated_pgms" / "pgm.tiff").exists()
    assert result.artifacts == [
        outputs_dir / "reports" / "reporting_context.json",
        publication_output_dir / "timeseries_glm_observed_data.html",
        publication_output_dir / "timeseries_glm_methods.html",
        publication_output_dir / "timeseries_glm_methods.docx",
        publication_output_dir / "timeseries_glm_results.html",
        publication_output_dir / "_generated_figures" / "figure.tiff",
        publication_output_dir / "_generated_pgms" / "pgm.tiff",
    ]
