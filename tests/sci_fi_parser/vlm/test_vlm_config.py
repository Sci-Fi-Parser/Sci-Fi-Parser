from __future__ import annotations

import pytest

from sci_fi_parser.vlm.vlm_config import DEFAULT_PROMPT, VLMProfile, load_profile


def test_load_profile_reads_toml_and_keeps_defaults(tmp_path):
    config = tmp_path / "vlm.toml"
    config.write_text('model = "test-model"\nbase_url = "http://example.test/v1"\n')

    profile = load_profile(config)

    assert profile.model == "test-model"
    assert profile.base_url == "http://example.test/v1"
    assert profile.prompt == DEFAULT_PROMPT
    assert profile.api_key == "sk-no-key"


def test_load_profile_rejects_unknown_keys(tmp_path):
    config = tmp_path / "vlm.toml"
    config.write_text('model = "test-model"\ntypo_key = "oops"\n')

    with pytest.raises(ValueError, match="typo_key"):
        load_profile(config)


def test_profile_defaults():
    profile = VLMProfile()

    assert profile.model == "qwen2.5vl:7b"
    assert profile.prompt == DEFAULT_PROMPT
    assert profile.base_url == "http://localhost:11434"
    assert profile.api_key == "sk-no-key"


def test_load_profile_reads_connection_keys(tmp_path):
    config = tmp_path / "vlm.toml"
    config.write_text(
        'api_key_env = "MY_KEY"\ntimeout = 30\nmax_retries = 0\nmax_tokens = 2000\n'
        'seed = 7\ntemperature = 0.2\nstructured_output = "json_object"\nsend_image = false\n'
        'repair_prompt = "fix it"\n[extra_body.options]\nnum_ctx = 8192\n'
        '[extra_headers]\nX-Org = "abc"\n'
    )

    profile = load_profile(config)

    assert (profile.api_key_env, profile.timeout, profile.max_retries) == ("MY_KEY", 30, 0)
    assert (profile.max_tokens, profile.seed, profile.temperature) == (2000, 7, 0.2)
    assert profile.structured_output == "json_object"
    assert profile.send_image is False
    assert profile.extra_body == {"options": {"num_ctx": 8192}}
    assert profile.extra_headers == {"X-Org": "abc"}
    assert profile.repair_prompt == "fix it"


def test_load_profile_rejects_unknown_structured_output(tmp_path):
    config = tmp_path / "vlm.toml"
    config.write_text('structured_output = "xml"\n')

    with pytest.raises(ValueError, match="structured_output"):
        load_profile(config)


def test_new_profile_defaults_keep_todays_behaviour():
    profile = VLMProfile()

    assert (profile.api_key_env, profile.timeout, profile.max_retries) == (None, 600.0, 2)
    assert (profile.max_tokens, profile.seed, profile.temperature) == (None, 1, 0)
    assert profile.structured_output == "json_schema"
    assert profile.send_image is True
    assert profile.extra_body == {} and profile.extra_headers == {}
    assert "measured_series" in profile.repair_prompt
