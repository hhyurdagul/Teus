from __future__ import annotations

import math
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field, field_validator

from .service import SeriesRecord


class ValueRecord(BaseModel):
    timestamp: datetime
    values: dict[str, float]

    @field_validator("values", mode="before")
    @classmethod
    def validate_values(cls, value: Any) -> Any:
        if not isinstance(value, dict) or not value:
            raise ValueError("values must be a non-empty object")
        if any(
            isinstance(item, bool)
            or not isinstance(item, (int, float))
            or not math.isfinite(float(item))
            for item in value.values()
        ):
            raise ValueError("values must contain only finite numbers")
        return value

    def to_domain(self) -> SeriesRecord:
        return SeriesRecord(timestamp=self.timestamp, values=self.values)


class ForecastRequest(BaseModel):
    history: list[ValueRecord] = Field(min_length=1)
    future_covariates: list[ValueRecord] = Field(default_factory=list)


class LatestForecastRequest(BaseModel):
    future_covariates: list[ValueRecord] = Field(default_factory=list)
