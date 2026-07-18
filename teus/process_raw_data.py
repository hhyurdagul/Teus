from typing import cast, Literal
import json
from datetime import timedelta, datetime
import polars as pl

import glob
from pathlib import Path


def percentage_weight(value: float) -> float:
    """Convert a percentage rainfall weight to its numeric multiplier."""

    return float(value) / 100.0


def read_data(path: Path) -> pl.DataFrame:
    if path.suffix == ".csv":
        return pl.read_csv(path, infer_schema_length=100000, truncate_ragged_lines=True)
    else:
        return pl.read_excel(path)


def cut_dates(df: pl.DataFrame) -> pl.DataFrame:
    """Drift the data to align with day start, and day end"""
    if "Tarih" not in df.columns:
        raise ValueError("The column `Tarih` not found in the dataset")
    if not df["Tarih"].dtype.is_temporal():
        raise ValueError("The type of column `Tarih` is not temporal")

    min_timestamp = cast(datetime, df["Tarih"].min())
    max_timestamp = cast(datetime, df["Tarih"].max())

    min_timestamp += timedelta(hours=(24 - min_timestamp.hour) % 24)
    max_timestamp -= timedelta(hours=(max_timestamp.hour + 1) % 24)

    return df.filter(pl.col("Tarih").is_between(min_timestamp, max_timestamp))


def clean_hourly_files(
    pattern: Literal["OMGI*", "AGI*"], value_column: Literal["Yagis", "Debi"]
):
    """Clean the data, order using date column, and upsample for continuity"""
    raw_dir = Path("data/raw")
    cleaned_dir = Path("data/cleaned")
    cleaned_dir.mkdir(exist_ok=True)
    for path in raw_dir.glob(pattern):
        (
            read_data(path)
            .rename(
                {"YAGIS": "Yagis", "DATATARIH": "Tarih", "Zaman": "Tarih"}, strict=False
            )
            .select("Tarih", value_column)
            .with_columns(pl.selectors.string().str.to_datetime(time_unit="ms"))
            .sort(by="Tarih")
            .pipe(cut_dates)
            .group_by("Tarih")
            .first()
            .sort(by="Tarih")
            .upsample(time_column="Tarih", every="1h")
        ).write_parquet(cleaned_dir / Path(path.stem).with_suffix(".parquet"))


def clean_omgis():
    clean_hourly_files("OMGI*", "Yagis")


def clean_agis():
    clean_hourly_files("AGI*", "Debi")


def process_already_merged_agis():
    merged_agis = ["D08A071", "D08A084", "D08A115"]

    Path("data/processed").mkdir(exist_ok=True)
    for data in merged_agis:
        df = read_data(Path(f"data/raw/MERGED_AGI_{data}.csv"))
        try:
            df = df.with_columns(
                pl.col("saatlik").str.to_datetime(
                    format="%m/%d/%Y %H:%M", time_unit="ms"
                )
            )
        except pl.exceptions.InvalidOperationError:
            df = df.with_columns(pl.col("saatlik").str.to_datetime(time_unit="ms"))

        df = (
            df.sort(by="saatlik")
            .group_by("saatlik")
            .first()
            .sort(by="saatlik")
            .upsample(time_column="saatlik", every="1h")
            .select(
                pl.col("saatlik").alias("Tarih"),
                pl.col("yagis_toplam").alias("Yagis"),
                pl.col("qdeger").alias("Debi"),
            )
        )

        df = cut_dates(df).select(
            "Tarih",
            pl.col("Yagis").cast(pl.Float64).round(3),
            pl.col("Debi").cast(pl.Float64).round(3),
        )
        df.write_parquet(f"data/processed/{data}.parquet")


def process_agis():
    with open("data/raw/agi.json", "r") as f:
        agi_dict = json.load(f)

    for _, agi in enumerate(list(agi_dict.keys())):
        agi_df = pl.read_parquet(f"data/cleaned/AGI_{agi}.parquet")

        cols_to_sum = []
        omgi_dict = agi_dict[agi]
        for j, omgi in enumerate(list(omgi_dict.keys())):
            omgi_value = omgi_dict[omgi]

            omgi_df = pl.read_parquet(f"data/cleaned/OMGI_{omgi}.parquet").select(
                "Tarih",
                (pl.col("Yagis") * percentage_weight(omgi_value))
                .round(2)
                .alias(f"Yagis_{j}"),
            )

            cols_to_sum.append(f"Yagis_{j}")

            agi_df = agi_df.join(
                omgi_df,
                on="Tarih",
                how="left",
            )
        agi_df = (
            agi_df.select("Tarih", "Debi")
            .hstack([agi_df.select(cols_to_sum).sum_horizontal().rename("Yagis")])
            .with_columns(pl.selectors.numeric().round(3))
        ).select(
            "Tarih",
            pl.col("Yagis").cast(pl.Float64).round(3),
            pl.col("Debi").cast(pl.Float64).round(3),
        )

        agi_df.write_parquet(f"data/processed/{agi}.parquet")


def over_process():
    Path("data/overprocessed").mkdir(exist_ok=True)
    for i in glob.glob("data/processed/*"):
        path = Path(i)

        df = (
            pl.read_parquet(path)
            .with_columns((pl.col("Debi").is_null()).alias("is_null"))
            .with_columns(
                (pl.col("is_null") != pl.col("is_null").shift(1))
                .fill_null(True)
                .cum_sum()
                .alias("run_id")
            )
            .with_columns(pl.len().over("run_id").alias("run_count"))
            .filter(~(pl.col("is_null") & (pl.col("run_count") > 24)))
            .drop("is_null", "run_id", "run_count")
        )

        end_date = df[-1]["Tarih"].item()
        start_date = end_date - timedelta(hours=len(df) - 1)
        df = (
            df.with_columns(
                Tarih=pl.datetime_range(start_date, end_date, interval="1h"),
            )
            .with_columns(pl.selectors.numeric().forward_fill().backward_fill())
            .pipe(cut_dates)
        )

        df.write_parquet(f"data/overprocessed/{path.stem}.parquet")


if __name__ == "__main__":
    clean_omgis()
    clean_agis()

    process_already_merged_agis()
    process_agis()
    over_process()
