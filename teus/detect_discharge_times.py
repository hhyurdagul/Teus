import polars as pl
from datetime import datetime, timedelta

def split_data(
    df: pl.DataFrame, start_date: datetime, end_date: datetime
) -> tuple[pl.DataFrame, pl.DataFrame]:
    train_df = df.filter(pl.col("Tarih") < start_date)
    test_df = df.filter(
        pl.col("Tarih").is_between(start_date, end_date, closed="both")
    )
    return train_df, test_df


def build_peak_date_ranges(
    df: pl.DataFrame,
    value_col: str = "Debi",
    time_col: str = "Tarih",
    range_days: int = 3,
    n_ranges: int = 5,
    peak_quantile: float = 0.99,
) -> pl.DataFrame:
    if range_days % 2 == 0:
        raise ValueError("range_days must be odd to center on the peak day.")

    half_window = range_days // 2
    peak_threshold = df[value_col].quantile(peak_quantile)

    sorted_peaks = (
        df.select(
            pl.col(time_col).alias("peak_time"),
            pl.col(value_col).alias("peak_value"),
        )
        .drop_nulls(subset=["peak_time", "peak_value"])
        .sort("peak_value", descending=True)
    )

    selected_ranges: list[dict[str, object]] = []
    for peak_time, peak_value in sorted_peaks.iter_rows():
        if peak_value <= peak_threshold:
            continue
        range_start = (peak_time - timedelta(days=half_window)).replace(hour=0)
        range_end = (peak_time + timedelta(days=half_window)).replace(hour=23)

        if any(
            selection["range_start"] <= peak_time <= selection["range_end"]
            for selection in selected_ranges
        ):
            continue

        selected_ranges.append(
            {
                "peak_time": peak_time,
                "peak_value": peak_value,
                "range_start": range_start,
                "range_end": range_end,
            }
        )

        if len(selected_ranges) >= n_ranges:
            break

    if not selected_ranges:
        return pl.DataFrame(
            schema={
                "peak_time": pl.Datetime,
                "peak_value": pl.Float64,
                "range_start": pl.Datetime,
                "range_end": pl.Datetime,
            }
        )

    return (
        pl.DataFrame(selected_ranges)
        .with_columns(
            pl.col("range_start"),
            pl.col("range_end"),
        )
        .sort("range_start")
    )


