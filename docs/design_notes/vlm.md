# VLM

VLM stage of the pipeline requires an endpoint using OpenAI Chat Completions API.

We used local VLM models through Ollama and llama.cpp, so the program has been tested using those two runners, but should work for any LLM server that provides a Chat Completions endpoint.

We decided to not have the program run the VLM itself, to keep swapping models easy and lightweight.

VLM output is constrained by a pydantic schema which is sent in the request's response_format field to the VLM runner.

The schema does not allow for thinking before the JSON-formatted output, but implementing this shouldn't be too hard. 

## Configuration

`config/vlm.toml` is a `VLMProfile`; every key is optional and the file documents all of them with examples for Ollama, llama.cpp and a hosted API.

- `base_url` may be a server root, an API root ending in a version segment (`/v1`, `/api/paas/v4`, `/v1beta/openai`) or the full `.../chat/completions` URL; the client completes it.
- The key comes from the environment variable named by `api_key_env`, falling back to `api_key`.
- `max_tokens` is only sent when set. `seed` and `temperature` default to 1 and 0.
- `structured_output`: `json_schema` (default) sends the schema in `response_format`; `json_object` and `none` put it in the prompt. In every mode the reply is parsed leniently (text or list-of-parts content, `<think>` block and code fences dropped, first JSON object validated as `ChartData`).
- `send_image = false` sends text only. `extra_body` and `extra_headers` are merged into the request. Connection errors, timeouts, 429 and 5xx are retried `max_retries` times with backoff; other errors are not.

## Routing

For each chart `start_vlm` looks at `cv_result` in the stored OCR/CV record (absent or invalid means none):

1. `skip_confident` on (`--skip-confident`, off by default) and `needs_llm` false: the CV `chart_data` is stored, no request.
2. A CV result otherwise: the model gets `repair_prompt` plus the evidence, to correct and complete the measured series.
3. No CV result: the normal extraction prompt.

Charts whose axes are flagged as risky still go to the review model, if one is configured.
