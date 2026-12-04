from __future__ import annotations

from typing import Literal

from pydantic import BaseModel
from pydantic.json_schema import SkipJsonSchema

ChartType = Literal[
    "vertical_bar", "grouped_bar", "stacked_bar", "horizontal_bar", "line", "scatter", "dot", "pie", "none"
]


class Point(BaseModel):
    x: str | float
    y: float


class Series(BaseModel):
    name: str
    points: list[Point]


class ChartData(BaseModel):
    chart_type: ChartType
    log_scale: bool
    series: list[Series]
    # the model's judgment whether the image holds enough to read the chart; None = not judged
    # (CV readings, older replies). The schema sent to the model requires both, without null.
    information: Literal["sufficient", "insufficient"] | SkipJsonSchema[None] = None
    missing_information: str | SkipJsonSchema[None] = None
