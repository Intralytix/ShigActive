from __future__ import annotations

import json

import pandas as pd

from shigactive.analysis.endpoint_cut_model import EndpointCutModel


def test_endpoint_cut_loader_discovers_output_root(tmp_path):
    outputs_dir = tmp_path / "outputs"
    root = outputs_dir / "stan_results" / "endpoint_cut_model_appendix_e_any"
    root.mkdir(parents=True)

    (root / "cut_manifest_combined.json").write_text(
        json.dumps({"ok": True}),
        encoding="utf-8",
    )
    (root / "cut_duration_working_posterior_gcomp.csv").write_text(
        "draw,value\n1,0.0\n",
        encoding="utf-8",
    )
    (root / "cut_duration_summary_gcomp.json").write_text(
        json.dumps({"working_draw_count": 1}),
        encoding="utf-8",
    )

    bundle = EndpointCutModel.load_latest_duration_bundle(
        outputs_dir=outputs_dir,
        endpoint_definition="appendix_e_any",
    )

    assert bundle["definition_root"] == root
    assert bundle["duration_summary"]["working_draw_count"] == 1
    assert isinstance(bundle["duration_draws"], pd.DataFrame)
