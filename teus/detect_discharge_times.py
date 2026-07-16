from datetime import datetime, timedelta

import polars as pl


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
    n_ranges: int | None = None,
    peak_quantile: float = 0.99,
) -> pl.DataFrame:
    """Return strongest, non-overlapping extreme-flow events in time order.

    The quantile selects candidate extremes. Within overlapping event ranges, the
    highest candidate is retained. ``n_ranges=None`` returns every detected event.
    """

    if range_days < 1 or range_days % 2 == 0:
        raise ValueError("range_days must be a positive odd number.")
    if n_ranges is not None and n_ranges < 1:
        raise ValueError("n_ranges must be at least 1 or None.")
    if not 0 < peak_quantile < 1:
        raise ValueError("peak_quantile must be between 0 and 1.")
    missing = [column for column in (time_col, value_col) if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    half_window = range_days // 2
    peak_threshold = df[value_col].quantile(peak_quantile)
    if peak_threshold is None:
        return pl.DataFrame(
            schema={
                "peak_time": pl.Datetime,
                "peak_value": pl.Float64,
                "range_start": pl.Datetime,
                "range_end": pl.Datetime,
            }
        )

    sorted_peaks = (
        df.select(
            pl.col(time_col).alias("peak_time"),
            pl.col(value_col).alias("peak_value"),
        )
        .drop_nulls(subset=["peak_time", "peak_value"])
        .sort(["peak_value", "peak_time"], descending=[True, False])
    )

    selected_ranges: list[dict[str, object]] = []
    for peak_time, peak_value in sorted_peaks.iter_rows():
        if peak_value <= peak_threshold:
            continue
        range_start = (peak_time - timedelta(days=half_window)).replace(
            hour=0, minute=0, second=0, microsecond=0
        )
        range_end = (peak_time + timedelta(days=half_window)).replace(
            hour=23, minute=0, second=0, microsecond=0
        )

        if any(
            range_start <= selection["range_end"]
            and range_end >= selection["range_start"]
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

        if n_ranges is not None and len(selected_ranges) >= n_ranges:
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
