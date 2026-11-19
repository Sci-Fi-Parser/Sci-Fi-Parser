from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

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
