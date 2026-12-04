"""VLM client for extracting structured chart data from images."""

from __future__ import annotations

import base64
import io
import json
import os
import re
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from PIL import Image

from sci_fi_parser.vlm.vlm_config import VLMProfile
from sci_fi_parser.vlm.vlm_schema import ChartData

_MIME_BY_SUFFIX = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}

_RETRY_BACKOFF_SECONDS = 1.0
_THINK_BLOCK = re.compile(r"\A\s*<think>.*?</think>", re.DOTALL)
_VERSION_SEGMENT = re.compile(r"v\d")


def _completions_url(base_url: str) -> str:
    """Completes a server root, API root or full URL to the chat completions URL."""
    url = base_url.rstrip("/")
    if url.endswith("/chat/completions"):
        return url
    last = urlsplit(url).path.rsplit("/", 1)[-1]
    if _VERSION_SEGMENT.match(last) or last == "openai":
        return f"{url}/chat/completions"
    return f"{url}/v1/chat/completions"


def _content_text(content: Any) -> str:
    """Message content as one string; accepts a string or a list of text parts."""
    if isinstance(content, list):
        return "".join(part if isinstance(part, str) else str(part.get("text", "")) for part in content)
    return content or ""


def _parse_chart_data(content: Any) -> ChartData:
    """Validates the first JSON object in a reply, ignoring a leading <think> block and fences."""
    text = _THINK_BLOCK.sub("", _content_text(content), count=1)
    start = text.find("{")
    if start < 0:
        raise ValueError(f"no JSON object in reply: {text[:200]!r}")
    obj, _ = json.JSONDecoder().raw_decode(text, start)
    # some models write points as [x, y] pairs rather than {"x": ..., "y": ...}
    for series in obj.get("series") or [] if isinstance(obj, dict) else []:
        points = series.get("points") if isinstance(series, dict) else None
        if isinstance(points, list):
            series["points"] = [
                {"x": p[0], "y": p[1]} if isinstance(p, list | tuple) and len(p) == 2 else p for p in points
            ]
    return ChartData.model_validate(obj)


def _prompt_with_suffix(prompt: str, suffix: str) -> str:
    return prompt + (f"\n\n{suffix}" if suffix else "")


def _inlined_chartdata_schema() -> dict[str, Any]:
    # Nested $refs problematic
    # https://github.com/ggml-org/llama.cpp/issues/8073
    schema = ChartData.model_json_schema()
    defs = schema.get("$defs", {})

    def inline(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node:
                return inline(defs[node["$ref"].split("/")[-1]])
            return {k: inline(v) for k, v in node.items() if k != "$defs"}
        if isinstance(node, list):
            return [inline(item) for item in node]
        return node

    schema = inline(schema)
    # every field required, or models leave out the optional ones (seen with gpt-6-luna)
    for prop in schema["properties"].values():
        prop.pop("default", None)
    schema["required"] = list(schema["properties"])
    return schema


class ChatCompletionsVLM:
    """Extracts chart data from images via an OpenAI-compatible chat completions API.

    Sends the image and a prompt to the endpoint configured in the given
    `VLMProfile` and validates the reply as `ChartData`. Depending on
    `structured_output` the schema is sent as `response_format` or put in the prompt.

    Args:
        profile: Connection and prompt settings. Defaults to `VLMProfile()`.
        model_override: Model name to use instead of the profile's model.
    """

    def __init__(self, profile: VLMProfile | None = None, model_override: str | None = None):
        profile = profile or VLMProfile()
        self._profile = profile
        self._model = model_override or profile.model
        self._url = _completions_url(profile.base_url)
        self._api_key = (profile.api_key_env and os.environ.get(profile.api_key_env)) or profile.api_key
        self._schema = _inlined_chartdata_schema()

    def _payload(self, text: str, image_url: str | None) -> dict[str, Any]:
        profile = self._profile
        if profile.structured_output != "json_schema":
            text += "\n\nReply with only a JSON object matching this JSON schema:\n" + json.dumps(
                self._schema
            )
        content: Any = text
        if image_url:
            content = [
                {"type": "text", "text": text},
                {"type": "image_url", "image_url": {"url": image_url}},
            ]
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": [{"role": "user", "content": content}],
        }
        if profile.structured_output == "json_schema":
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "ChartData", "schema": self._schema},
            }
        elif profile.structured_output == "json_object":
            payload["response_format"] = {"type": "json_object"}
        for key in ("seed", "temperature", "max_tokens"):
            if getattr(profile, key) is not None:
                payload[key] = getattr(profile, key)
        return payload | profile.extra_body

    def _post(self, payload: dict[str, Any]) -> dict:
        import httpx  # pylint: disable=import-outside-toplevel

        headers = {"Authorization": f"Bearer {self._api_key}"} | self._profile.extra_headers
        for attempt in range(self._profile.max_retries + 1):
            try:
                resp = httpx.post(self._url, headers=headers, json=payload, timeout=self._profile.timeout)
                resp.raise_for_status()
                return resp.json()
            except (httpx.TransportError, httpx.HTTPStatusError) as exc:
                if isinstance(exc, httpx.HTTPStatusError):
                    status = exc.response.status_code
                    if status != 429 and status < 500:
                        raise
                if attempt == self._profile.max_retries:
                    raise
                time.sleep(_RETRY_BACKOFF_SECONDS * 2**attempt)
        raise AssertionError("unreachable")

    def extract(self, image_path: Path, prompt_suffix: str = "", repair: bool = False) -> tuple[dict, dict]:
        """Extracts chart data from a single image.

        Args:
            image_path: Path to a PNG or JPEG image of a chart.
            prompt_suffix: Extra text appended to the prompt.
            repair: Use the profile's `repair_prompt` instead of its `prompt`, for a
                suffix that carries a CV measurement to correct.

        Returns:
            A tuple of (extracted `ChartData` as a dict, raw API response).

        Raises:
            httpx.HTTPStatusError: If the API returns an error status (after retries
                for 429 and 5xx).
            httpx.TransportError: If the server stays unreachable or times out.
            ValueError: If the reply holds no JSON object, or was cut off at the
                token limit before any content.
            pydantic.ValidationError: If the JSON does not match `ChartData`.
        """
        image_url = None
        if self._profile.send_image:
            mime = _MIME_BY_SUFFIX.get(image_path.suffix.lower())
            raw_bytes = image_path.read_bytes()
            if mime is None:  # GIF and others: sent as PNG, which every vision API takes
                mime = "image/png"
                try:
                    buffer = io.BytesIO()
                    with Image.open(io.BytesIO(raw_bytes)) as im:
                        im.convert("RGB").save(buffer, format="PNG")
                    raw_bytes = buffer.getvalue()
                except OSError:
                    pass  # not an image Pillow reads: sent as it is
            data = base64.b64encode(raw_bytes).decode("ascii")
            image_url = f"data:{mime};base64,{data}"
        prompt = self._profile.repair_prompt if repair else self._profile.prompt
        payload = self._payload(_prompt_with_suffix(prompt, prompt_suffix), image_url)
        raw_data = self._post(payload)
        choice = raw_data["choices"][0]
        content = choice["message"]["content"]
        if not content and choice.get("finish_reason") == "length":
            # Seen with thinking models on Ollama's default 4096-token context.
            raise ValueError(
                "the reply reached the token limit before any JSON was written; "
                "give the model a larger context or max_tokens, or turn its reasoning down"
            )
        return (_parse_chart_data(content).model_dump(exclude_none=True), raw_data)
