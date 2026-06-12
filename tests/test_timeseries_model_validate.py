from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from shigactive.analysis.stan import RunArtifacts
from shigactive.analysis.timeseries_glm.model import TimeseriesGlmModel
from shigactive.study.dataset import ShigActiveStudyDataset
from shigactive.study.settings import ShigActiveSettings
from shigactive.workflow import ModelExecutionContext, StudyExecutionContext


def _make_settings(outputs_dir: Path) -> ShigActiveSettings:
    return ShigActiveSettings.model_validate(
        {
            "study": {
                "outputs_dir": str(outputs_dir),
                "variant": "adjud",
                "default_workflow": ["fit:timeseries_glm"],
            },
            "models": {
                "timeseries_glm": {
                    "prior_profile": "baseline",
                    "validation": {
                        "run_leave_one_participant_out": True,
                        "max_lopo_participants": 2,
                        "prior_profiles": ["optimistic", "pessimistic"],
                    },
                }
            },
        }
    )


def test_validate_writes_manifest(monkeypatch, tmp_path):
    outputs_dir = tmp_path / "outputs"
    settings = _make_settings(outputs_dir)

    run_counter = {"n": 0}
    call_kwargs: list[dict[str, object]] = []

    def fake_run_fit(self, **kwargs):
        run_counter["n"] += 1
        call_kwargs.append(kwargs)
        output_dir = kwargs["output_dir"]
        output_dir.mkdir(parents=True, exist_ok=True)
        idx = run_counter["n"]
        return RunArtifacts(
            output_dir=output_dir,
            model_name="timeseries_glm",
            model_path=Path("timeseries_glm.stan"),
            data_path=outputs_dir,
            summary_path=output_dir / f"summary_{idx}.csv",
            diagnose_path=output_dir / f"diagnose_{idx}.txt",
            netcdf_path=output_dir / f"fit_{idx}.nc",
            prior_diagnose_path=None,
            profile_paths=[],
            profile_summary_paths=[],
            run_metadata={
                "fit_uuid": f"fit-{idx}",
                "run_group_uuid": "group-1",
            },
        )

    dataset = ShigActiveStudyDataset(
        participants=pd.DataFrame({"pid": [1, 2, 3], "treatment": [0, 1, 0]}),
        stool_daily=pd.DataFrame(),
        stool_events=pd.DataFrame(),
        cfu_samples=pd.DataFrame(),
        cfu_colony_counts=pd.DataFrame(),
        abx=pd.DataFrame(),
        participant_cohort=pd.DataFrame(),
        study_calendar=pd.DataFrame(),
        endpoint_dataframe=pd.DataFrame(),
        variant="adjud",
    )

    monkeypatch.setattr(
        TimeseriesGlmModel,
        "_run_fit",
        fake_run_fit,
    )
    monkeypatch.setattr(
        "shigactive.analysis.timeseries_glm.model.load_shigactive_study_dataset",
        lambda **kwargs: dataset,
    )

    study_context = StudyExecutionContext(
        study_name="shigactive",
        config_path=Path("configs/shigactive.yaml"),
        outputs_dir=outputs_dir,
        settings=settings,
    )
    model_context = ModelExecutionContext(
        study_context=study_context,
        model_name="timeseries_glm",
    )

    model = TimeseriesGlmModel()
    result = model.validate(model_context, settings)

    assert result.action == "validate"
    assert result.model == "timeseries_glm"
    manifest_path = result.artifacts[0]
    assert manifest_path.exists()

    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    # 2 prior-profile runs + 2 LOPO runs
    assert len(payload["records"]) == 4
    run_kinds = sorted({record["run_kind"] for record in payload["records"]})
    assert run_kinds == ["leave_one_participant_out", "prior_sensitivity"]
    assert all(record["run_group_uuid"] == "group-1" for record in payload["records"])
    assert all(record["fit_uuid"].startswith("fit-") for record in payload["records"])

    assert len(call_kwargs) == 4
    for kwargs in call_kwargs:
        output_dir_name = Path(str(kwargs["output_dir"])).name
        overrides = dict(kwargs["prior_overrides"])
        if output_dir_name == "prior_optimistic":
            assert overrides["prior_treatment_effect_mean"] == -1.0
        elif output_dir_name == "prior_pessimistic":
            assert overrides["prior_treatment_effect_mean"] == 1.0
        else:
            assert output_dir_name.startswith("lopo_pid_")
            assert overrides["prior_treatment_effect_mean"] == 0.0

        assert kwargs["compute_log_lik"] is False
        assert kwargs["compute_posterior_predictive"] is False
        assert kwargs["compute_prior_predictive"] is False
        assert kwargs["compute_expected_values"] is True
        assert kwargs["compute_gcomp"] is False
        assert kwargs["gcomp_reps"] == 0
