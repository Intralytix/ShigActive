from __future__ import annotations

import pandas as pd
import pytest

from shigactive.munging.cfu_tables import prepare_cfu_measurement_tables_from_dataframes
from shigactive.munging.endpoint_process import resolve_endpoint_column
from shigactive.munging.stool_tables import raise_if_day_zero


def test_raise_if_day_zero_rejects_zero():
    with pytest.raises(ValueError, match="Day 0 detected"):
        raise_if_day_zero([1, 0, -1], "field")


def test_resolve_endpoint_column_uses_aliases_and_fallbacks():
    endpoint_dataframe = pd.DataFrame(
        columns=["appendix_e_any", "any3_strict", "appendix_e_moderate_to_severe"]
    )

    assert resolve_endpoint_column(endpoint_dataframe, "any_shigellosis") == "appendix_e_any"
    assert resolve_endpoint_column(endpoint_dataframe, "any3_strict") == "appendix_e_moderate_to_severe"


def test_prepare_cfu_measurement_tables_from_dataframes_contract():
    samples, counts, dilution = prepare_cfu_measurement_tables_from_dataframes(
        cfu_samples=pd.DataFrame(
            {
                "sample_index": [2, 1],
                "pid": [1, 1],
                "day": [1, 2],
                "direct": [0, 1],
                "enrichment": [1, 0],
            }
        ),
        cfu_colony_counts=pd.DataFrame(
            {
                "sample_index": [1, 2],
                "agar_type": ["SS", "MAC"],
                "dilution": [1.0, 2.0],
                "count": [5, 6],
            }
        ),
    )

    assert samples["sample_index"].tolist() == [1, 2]
    assert counts["sample_index"].tolist() == [1, 2]
    assert dilution.tolist() == [1.0, 2.0]
