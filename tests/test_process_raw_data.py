import polars as pl
import pytest

from teus.process_raw_data import percentage_weight


def test_percentage_weight_converts_percent_values_to_multipliers() -> None:
    assert percentage_weight(53.0) == pytest.approx(0.53)
    assert percentage_weight(0.04) == pytest.approx(0.0004)


def test_percentage_weight_scales_rainfall_contribution() -> None:
    rainfall = pl.DataFrame({"Yagis": [10.0]}).select(
        (pl.col("Yagis") * percentage_weight(25.0)).alias("weighted")
    )

    assert rainfall[0, "weighted"] == pytest.approx(2.5)
