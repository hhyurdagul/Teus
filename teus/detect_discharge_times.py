from datetime import datetime, timedelta

import polars as pl


def split_data(
    df: pl.DataFrame, start_date: datetime, end_date: datetime
) -> tuple[pl.DataFrame, pl.DataFrame]:
    train_df = df.filter(pl.col("Tarih") < start_date)
    test_df = df.filter(pl.col("Tarih").is_between(start_date, end_date, closed="both"))
    return train_df, test_df


def build_peak_date_ranges(
    df: pl.DataFrame,
    value_col: str = "Debi",
    time_col: str = "Tarih",
    range_days: int | None = None,
    range_hours: int | None = None,
    n_ranges: int | None = None,
    peak_quantile: float = 0.99,
    minimum_range_start: datetime | None = None,
) -> pl.DataFrame:
    """Return strongest centered extreme-flow windows in chronological order.

    After selecting the largest remaining value, rows inside its centered window
    are removed from a temporary selection frame. ``n_ranges=None`` returns every
    available above-threshold window.
    """

    if range_days is not None and range_hours is not None:
        raise ValueError("Provide range_days or range_hours, not both.")
    if range_hours is None:
        days = 3 if range_days is None else range_days
        if days < 1:
            raise ValueError("range_days must be positive.")
        range_hours = days * 24
    if range_hours < 1:
        raise ValueError("range_hours must be positive.")
    if n_ranges is not None and n_ranges < 1:
        raise ValueError("n_ranges must be at least 1 or None.")
    if not 0 < peak_quantile < 1:
        raise ValueError("peak_quantile must be between 0 and 1.")
    missing = [column for column in (time_col, value_col) if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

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

    remaining = (
        df.select(
            pl.col(time_col).alias("peak_time"),
            pl.col(value_col).alias("peak_value"),
        )
        .drop_nulls(subset=["peak_time", "peak_value"])
        .filter(pl.col("peak_value") > peak_threshold)
    )

    selected_ranges: list[dict[str, object]] = []
    minimum_time = df[time_col].min()
    maximum_time = df[time_col].max()
    before_peak = range_hours // 2
    while not remaining.is_empty():
        peak_time, peak_value = remaining.sort(
            ["peak_value", "peak_time"], descending=[True, False]
        ).row(0)
        range_start = peak_time - timedelta(hours=before_peak)
        range_end = range_start + timedelta(hours=range_hours - 1)
        complete = (
            range_start >= minimum_time
            and range_end <= maximum_time
            and (minimum_range_start is None or range_start >= minimum_range_start)
        )
        if not complete:
            remaining = remaining.filter(pl.col("peak_time") != peak_time)
            continue

        selected_ranges.append(
            {
                "peak_time": peak_time,
                "peak_value": peak_value,
                "range_start": range_start,
                "range_end": range_end,
            }
        )
        remaining = remaining.filter(
            ~pl.col("peak_time").is_between(range_start, range_end, closed="both")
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
