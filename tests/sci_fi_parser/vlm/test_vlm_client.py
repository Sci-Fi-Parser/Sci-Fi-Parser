from __future__ import annotations

import json

import httpx
import pytest

from sci_fi_parser.vlm import vlm as vlm_module
from sci_fi_parser.vlm.vlm import ChatCompletionsVLM, _completions_url
from sci_fi_parser.vlm.vlm_config import VLMProfile

CHART = {
    "chart_type": "line",
    "log_scale": False,
    "series": [{"name": "s", "points": [{"x": "2001", "y": 1.0}]}],
}


def _raw(content, finish_reason="stop"):
    return {"choices": [{"message": {"content": content}, "finish_reason": finish_reason}]}


class _Response:
    def __init__(self, status=200, raw=None):
        self.status = status
        self._raw = raw if raw is not None else _raw(json.dumps(CHART))

    def raise_for_status(self):
        if self.status >= 400:
            request = httpx.Request("POST", "http://x")
            raise httpx.HTTPStatusError(
                "err", request=request, response=httpx.Response(self.status, request=request)
            )

    def json(self):
        return self._raw


@pytest.fixture
def image(tmp_path):
    path = tmp_path / "chart.png"
    path.write_bytes(b"png")
    return path


class _Sent(list):
    replies: list


@pytest.fixture
def sent(monkeypatch):
    """Replies to every POST with `replies` in turn and records (url, kwargs)."""
    calls = _Sent()
    replies = [_Response()]

    def fake_post(url, **kwargs):
        calls.append((url, kwargs))
        reply = replies[min(len(calls), len(replies)) - 1]
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(httpx, "post", fake_post)
    monkeypatch.setattr(vlm_module.time, "sleep", lambda seconds: None)
    calls.replies = replies
    return calls


@pytest.mark.parametrize(
    ("base_url", "expected"),
    [
        ("http://localhost:11434", "http://localhost:11434/v1/chat/completions"),
        ("http://localhost:11434/", "http://localhost:11434/v1/chat/completions"),
        ("http://localhost:11434/v1", "http://localhost:11434/v1/chat/completions"),
        ("https://api.openai.com/v1/", "https://api.openai.com/v1/chat/completions"),
        ("https://api.z.ai/api/paas/v4", "https://api.z.ai/api/paas/v4/chat/completions"),
        (
            "https://generativelanguage.googleapis.com/v1beta/openai",
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        ),
        ("http://host/custom/chat/completions", "http://host/custom/chat/completions"),
        ("http://host/custom/chat/completions/", "http://host/custom/chat/completions"),
        ("http://host/prefix", "http://host/prefix/v1/chat/completions"),
    ],
)
def test_completions_url(base_url, expected):
    assert _completions_url(base_url) == expected


def _headers(profile, image, sent):
    ChatCompletionsVLM(profile).extract(image)
    return sent[0][1]["headers"]


def test_key_from_env_wins_over_literal(monkeypatch, image, sent):
    monkeypatch.setenv("MY_KEY", "from-env")
    profile = VLMProfile(api_key_env="MY_KEY", api_key="literal")
    assert _headers(profile, image, sent) == {"Authorization": "Bearer from-env"}


def test_literal_key_used_when_env_unset(monkeypatch, image, sent):
    monkeypatch.delenv("MY_KEY", raising=False)
    profile = VLMProfile(api_key_env="MY_KEY", api_key="literal")
    assert _headers(profile, image, sent) == {"Authorization": "Bearer literal"}


def test_extra_headers_are_merged(image, sent):
    headers = _headers(VLMProfile(extra_headers={"X-Org": "abc"}), image, sent)
    assert headers == {"Authorization": "Bearer sk-no-key", "X-Org": "abc"}


def test_default_body_keys(image, sent):
    ChatCompletionsVLM(VLMProfile()).extract(image)
    payload = sent[0][1]["json"]
    assert set(payload) == {"model", "messages", "response_format", "seed", "temperature"}
    assert (payload["seed"], payload["temperature"]) == (1, 0)
    assert sent[0][1]["timeout"] == 600.0


def test_unset_parameters_are_not_sent_and_set_ones_are(image, sent):
    ChatCompletionsVLM(VLMProfile(seed=None, temperature=None, max_tokens=512)).extract(image)
    payload = sent[0][1]["json"]
    assert "seed" not in payload and "temperature" not in payload
    assert payload["max_tokens"] == 512


def test_extra_body_is_merged_and_timeout_used(image, sent):
    profile = VLMProfile(extra_body={"options": {"num_ctx": 8192}}, timeout=30)
    ChatCompletionsVLM(profile).extract(image)
    assert sent[0][1]["json"]["options"] == {"num_ctx": 8192}
    assert sent[0][1]["timeout"] == 30


def test_json_object_mode_puts_schema_in_prompt(image, sent):
    ChatCompletionsVLM(VLMProfile(structured_output="json_object")).extract(image, "ocr")
    payload = sent[0][1]["json"]
    text = payload["messages"][0]["content"][0]["text"]
    assert payload["response_format"] == {"type": "json_object"}
    assert "JSON schema" in text and '"chart_type"' in text and "ocr" in text


def test_none_mode_sends_no_response_format(image, sent):
    ChatCompletionsVLM(VLMProfile(structured_output="none")).extract(image)
    payload = sent[0][1]["json"]
    assert "response_format" not in payload
    assert '"chart_type"' in payload["messages"][0]["content"][0]["text"]


def test_json_schema_mode_keeps_schema_out_of_prompt(image, sent):
    ChatCompletionsVLM(VLMProfile()).extract(image)
    assert "JSON schema" not in sent[0][1]["json"]["messages"][0]["content"][0]["text"]


def test_text_only_mode_sends_a_string_without_the_image(image, sent):
    ChatCompletionsVLM(VLMProfile(send_image=False)).extract(image, "ocr")
    content = sent[0][1]["json"]["messages"][0]["content"]
    assert content == VLMProfile().prompt + "\n\nocr"


def test_repair_uses_the_repair_prompt(image, sent):
    profile = VLMProfile(prompt="extract", repair_prompt="repair")
    ChatCompletionsVLM(profile).extract(image, "ev", repair=True)
    assert sent[0][1]["json"]["messages"][0]["content"][0]["text"] == "repair\n\nev"


@pytest.mark.parametrize(
    "content",
    [
        "```json\n" + json.dumps(CHART) + "\n```",
        '<think>maybe {"a": 1}</think>\n' + json.dumps(CHART),
        [{"type": "text", "text": json.dumps(CHART)}],
        [{"type": "text", "text": json.dumps(CHART)[:20]}, {"type": "text", "text": json.dumps(CHART)[20:]}],
        "Here you go: " + json.dumps(CHART) + " Hope that helps.",
    ],
)
def test_lenient_reply_parsing(content, image, sent):
    sent.replies[:] = [_Response(raw=_raw(content))]
    parsed, _ = ChatCompletionsVLM(VLMProfile(structured_output="none")).extract(image)
    assert parsed == CHART


def test_reply_without_json_raises_value_error(image, sent):
    sent.replies[:] = [_Response(raw=_raw("sorry, no"))]
    with pytest.raises(ValueError, match="no JSON"):
        ChatCompletionsVLM(VLMProfile()).extract(image)


def test_reply_cut_off_before_any_content_says_so(image, sent):
    # what a thinking model returns when its reasoning uses up the context
    sent.replies[:] = [_Response(raw=_raw("", finish_reason="length"))]
    with pytest.raises(ValueError, match="token limit"):
        ChatCompletionsVLM(VLMProfile()).extract(image)


@pytest.mark.parametrize("status", [429, 500, 503])
def test_retries_on_429_and_5xx(status, image, sent):
    sent.replies[:] = [_Response(status), _Response(status), _Response()]
    parsed, _ = ChatCompletionsVLM(VLMProfile()).extract(image)
    assert parsed == CHART
    assert len(sent) == 3


@pytest.mark.parametrize("error", [httpx.ReadTimeout("slow"), httpx.ConnectError("down")])
def test_retries_on_timeouts_and_connection_errors(error, image, sent):
    sent.replies[:] = [error, _Response()]
    parsed, _ = ChatCompletionsVLM(VLMProfile()).extract(image)
    assert parsed == CHART
    assert len(sent) == 2


def test_gives_up_after_max_retries(image, sent):
    sent.replies[:] = [_Response(503)]
    with pytest.raises(httpx.HTTPStatusError):
        ChatCompletionsVLM(VLMProfile(max_retries=2)).extract(image)
    assert len(sent) == 3


def test_no_retry_on_client_error(image, sent):
    sent.replies[:] = [_Response(400)]
    with pytest.raises(httpx.HTTPStatusError):
        ChatCompletionsVLM(VLMProfile()).extract(image)
    assert len(sent) == 1


def test_max_retries_zero_sends_once(image, sent):
    sent.replies[:] = [httpx.ReadTimeout("slow")]
    with pytest.raises(httpx.ReadTimeout):
        ChatCompletionsVLM(VLMProfile(max_retries=0)).extract(image)
    assert len(sent) == 1
