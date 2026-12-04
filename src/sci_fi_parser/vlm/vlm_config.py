"""VLM endpoint configuration and its loading from .toml files."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Literal

_INFORMATION_RULES = (
    '\n- information: "sufficient" or "insufficient". "insufficient" means nobody could recover the '
    "values from this image alone to within about 5% of the axis range, for example: no value "
    "axis and no printed values; axis numbers missing, cut off or illegible; several lines that "
    "cannot be told apart and no legend to name them; resolution too low to read. A chart that "
    'is merely hard or tedious to read is "sufficient". Give your best reading in series either way.\n'
    '- missing_information: when "insufficient", one sentence naming what is missing; else "".'
)

DEFAULT_PROMPT = (
    "Extract the data from this chart.\n"
    "Rules:\n"
    "- chart_type: one of vertical_bar, grouped_bar, stacked_bar, "
    "horizontal_bar, line, scatter, dot, pie, none\n"
    "- A pie or doughnut chart is one series: x is each slice's label, y its share "
    "in percent as printed.\n"
    "- log_scale: true if the chart is on the log scale, else false.\n"
    "- Use the x-axis category labels EXACTLY as printed. Do not invent "
    "dates, years, or names.\n"
    "- `text_around_chart`, when given, is text from the document around the chart "
    "(caption, neighbouring lines or table). Use it for names and labels the chart "
    "itself does not print; never take a value from it that the chart contradicts.\n"
    "- Series naming: if there is a legend, use the legend labels. "
    "If there is NO legend (single-series chart), use the y-axis title "
    "as the series name. Never leave the name blank.\n"
    "- Read each y-value from the y-axis scale and the bar / marker height. "
    "If numeric labels are printed on the bars, prefer those.\n"
    "- Watch y-axis units: '200K' = 200000, '1.5M' = 1500000, "
    "'2.3B' = 2300000000. Return plain numbers, no suffixes, no extra zeros.\n"
    "- Line charts: give every line a point at EVERY labelled x-axis tick, never only the "
    "first and last. Always include the line's starting point at the left edge (in a "
    "growth-of-$10,000 chart it is usually the initial amount, e.g. 10000, at the start "
    "date, even when that point has no tick label) and its end point; when an end value "
    "is printed, use it. Read each intermediate value where the line crosses that tick, "
    "from the y-axis gridlines, including peaks and troughs. Follow each line by its colour "
    "and dash style so values are never swapped between lines; where lines cross, check "
    "which is on top on each side.\n"
    "- Do not output series, categories, or values that do not appear on "
    'the chart. If the image is not a chart, set chart_type to "none" and series to an empty list.'
) + _INFORMATION_RULES

DEFAULT_REPAIR_PROMPT = (
    "Below is the chart image and what OCR and computer vision measured from it. "
    "`measured_series` was measured from the drawn line to a fraction of a pixel: "
    "keep those numbers unless the image clearly contradicts them. On a chart with "
    "several lines it is a list, one entry per line, with how the line is `drawn` and "
    "the `printed_end_value` the chart shows at its end; give every unnamed line its "
    "legend name. For a pie chart its points are the slice labels with their printed "
    "shares.\n"
    "- Fix x labels that OCR misread, so they match the axis as printed.\n"
    "- Give a y value for every label listed in `labels_without_point` that the "
    "line reaches, read from the y-axis scale.\n"
    "- Name the series from the legend, or from the y-axis title if there is no legend; "
    "`text_around_chart`, when given, is text from the document around the chart and may "
    "name what the chart does not.\n"
    "- Plain numbers only (no suffixes like K or M). Do not add points that are not "
    "on the chart.\n"
    "Return the complete chart data."
) + _INFORMATION_RULES


@dataclass(slots=True)
class VLMProfile:
    """Connection and prompt settings for a VLM endpoint.

    Defaults target a local Ollama instance.

    Attributes:
        model: Name of the model to request.
        prompt: Prompt sent with each extraction request.
        base_url: Server root, API root ending in a version segment, or the full
            `.../chat/completions` URL; the client completes it.
        api_key_env: Name of an environment variable holding the key; wins over
            `api_key` when set.
        api_key: Literal API key; a dummy value if none is required.
        timeout: Seconds to wait for one request.
        max_retries: Retries after connection errors, timeouts, 429 and 5xx.
        max_tokens: Completion limit; not sent when None.
        seed: Sampling seed; not sent when None.
        temperature: Sampling temperature; not sent when None.
        structured_output: "json_schema", "json_object" or "none". In the last two
            the schema goes into the prompt instead.
        send_image: False sends text only, for a plain LLM.
        extra_body: Merged into the request body (e.g. Ollama `options`).
        extra_headers: Merged into the request headers.
        repair_prompt: Prompt used instead of `prompt` when a CV result exists.
    """

    model: str = "qwen2.5vl:7b"
    prompt: str = DEFAULT_PROMPT
    base_url: str = "http://localhost:11434"
    api_key_env: str | None = None
    api_key: str = "sk-no-key"
    timeout: float = 600.0
    max_retries: int = 2
    max_tokens: int | None = None
    seed: int | None = 1
    temperature: float | None = 0
    structured_output: Literal["json_schema", "json_object", "none"] = "json_schema"
    send_image: bool = True
    extra_body: dict[str, Any] = field(default_factory=dict)
    extra_headers: dict[str, str] = field(default_factory=dict)
    repair_prompt: str = DEFAULT_REPAIR_PROMPT


def load_profile(path: Path) -> VLMProfile:
    """Loads a `VLMProfile` from a .toml file.

    Keys missing from the file keep their `VLMProfile` defaults.

    Args:
        path: Path to the config .toml file.

    Returns:
        A `VLMProfile` with the loaded settings.

    Raises:
        ValueError: If the file contains keys that are not `VLMProfile` fields.
    """
    with path.open("rb") as fh:
        raw = tomllib.load(fh)
    valid = {f.name for f in fields(VLMProfile)}
    unknown = set(raw) - valid
    if unknown:
        raise ValueError(f"unknown key(s) in {path}: {sorted(unknown)}; valid: {sorted(valid)}")
    profile = VLMProfile(**raw)
    if profile.structured_output not in ("json_schema", "json_object", "none"):
        raise ValueError(
            f'structured_output in {path} must be "json_schema", "json_object" or "none", '
            f"got {profile.structured_output!r}"
        )
    return profile
