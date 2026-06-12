from __future__ import annotations

from pathlib import Path
import importlib.util

from shigactive.config import CONFIG_PATH, resolve_outputs_dir
from shigactive.study.settings import ShigActiveSettings


def test_settings_load_default_yaml_from_any_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    settings = ShigActiveSettings.from_yaml()

    assert CONFIG_PATH.exists()
    assert settings.models.timeseries_glm.endpoint_bin_width_hours == 6.0
    assert settings.models.timeseries_glm.gcomp_reps == 100
    assert settings.models.timeseries_glm.validation.gcomp_reps == 0


def test_settings_load_single_yaml_and_env_override(tmp_path, monkeypatch):
    cfg = tmp_path / "study.yaml"
    cfg.write_text(
        "\n".join(
            [
                "study:",
                "  outputs_dir: custom/outputs",
                "  variant: adjud",
                "models:",
                "  timeseries_glm:",
                "    max_study_day: 7",
            ]
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("SHIGACTIVE_STUDY__VARIANT", "non")

    settings = ShigActiveSettings.from_yaml(cfg)

    assert settings.study.outputs_dir == Path("custom/outputs")
    assert settings.study.variant == "non"
    assert settings.models.timeseries_glm.max_study_day == 7


def test_resolve_outputs_dir_defaults_to_cwd_outputs(tmp_path):
    assert resolve_outputs_dir(cwd=tmp_path) == tmp_path / "outputs"


def test_resolve_outputs_dir_resolves_relative_paths_from_cwd(tmp_path):
    assert resolve_outputs_dir(Path("custom/outputs"), cwd=tmp_path) == tmp_path / "custom" / "outputs"


def test_resolve_outputs_dir_preserves_absolute_paths(tmp_path):
    absolute = tmp_path / "absolute_outputs"
    assert resolve_outputs_dir(absolute, cwd=tmp_path / "ignored") == absolute


def test_plain_settings_use_model_defaults():
    settings = ShigActiveSettings()

    assert settings.models.timeseries_glm.endpoint_bin_width_hours == 8.0
    assert settings.models.timeseries_glm.gcomp_reps == 100
    assert settings.models.timeseries_glm.validation.gcomp_reps == 0
    assert settings.models.timeseries_glm.runner.chains == 6
    assert settings.models.timeseries_glm.runner.warmup == 1500
    assert settings.models.timeseries_glm.runner.sampling == 1000
    assert settings.models.timeseries_glm.runner.parallel_chains == 6
    assert settings.models.aggregate_glm.runner.chains == 4
    assert settings.models.aggregate_glm.runner.warmup == 1000
    assert settings.models.aggregate_glm.runner.sampling == 1000
    assert settings.models.aggregate_glm.runner.parallel_chains == 4
    assert settings.models.endpoint_cut_model.cut_main_draw_selection_method == "random"
    assert settings.models.endpoint_cut_model.cut_working_draw_selection_method == "random"


def test_config_falls_back_to_cwd_project_root_for_installed_package(tmp_path, monkeypatch):
    installed_package = tmp_path / "venv" / "lib" / "python3.13" / "site-packages" / "shigactive"
    installed_package.mkdir(parents=True)
    config_source = Path(__file__).parents[1] / "src" / "shigactive" / "config.py"
    installed_config = installed_package / "config.py"
    installed_config.write_text(config_source.read_text(encoding="utf-8"), encoding="utf-8")

    repo_root = tmp_path / "repo"
    (repo_root / "configs").mkdir(parents=True)
    (repo_root / "dataset").mkdir()
    (repo_root / "configs" / "shigactive.yaml").write_text("study: {}\n", encoding="utf-8")
    monkeypatch.chdir(repo_root)

    spec = importlib.util.spec_from_file_location("installed_config", installed_config)
    assert spec is not None
    assert spec.loader is not None
    installed_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(installed_module)

    assert installed_module.PROJECT_ROOT == repo_root
    assert installed_module.DATASET_DIR == repo_root / "dataset"
