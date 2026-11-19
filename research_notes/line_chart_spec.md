# Line-chart extraction: review findings and implementation spec

Written 2026-11-12 from a review of the line-chart path on branch `axis-fixes`
(uncommitted work included). Numbers are from the real ("extracted") Benetech line
charts: 204 in the dev split, 219 in the held-out test split.

## 1. Goal

A line chart goes in; a list of `(x, y)` data points comes out, produced by OCR and
computer vision alone, fast, with a trustworthy statement of how sure we are. An LLM
or VLM is called only when that statement says it is needed, and then it repairs the
measured table instead of re-reading the chart from scratch.

```
OCR -> axis roles -> axis scales -> plot box -> series trace -> points at ticks
                                                                    |
                                              quality gate ---------+
                                             /      |       \
                                 accept CV result   |    no CV result
                                  (no LLM call)  LLM repair   VLM extraction
```

## 2. What is wrong today (measured)

What the pipeline hands on is `series_evidence.proposed_points`. Scored against the
annotated `data-series` by x label, per chart:

| split | every truth point present, no extra | ... and all within 5 % | ... within 2 % | point recall | point precision |
|---|---|---|---|---|---|
| dev  | 67.2 % | 43.6 % | 18.6 % | 92.4 % | 98.6 % |
| test | 68.5 % | 52.5 % | 21.5 % | 86.2 % | 97.6 % |

Errors are a share of the series' data range. The existing `line_*` metrics look much
better (median error 1 %) because they score single points, and they read the trace at
the annotated x, which the pipeline does not know.

The annotations themselves cap this: reading the annotated pixels through the
annotated ticks puts 86 % of dev charts within 2 % and 93 % within 5 %.

Where the rest goes (dev, charts kept after each step, all points within 2 %):
annotation ceiling 86 % -> value scale alone at true pixels 81 % -> trace read at the
true x 26 % -> trace read at the label centre 20 % -> labels matched too 19 %.

### 2.1 Benetech truth sits about 0.8 px above the drawn line

Relative to the gridlines, the annotated line points lie a constant ~0.8 px above the
ink centre. It is the same on Benetech's *generated* charts, whose values are exact
(median -0.92 px over 250 charts; -0.78 px over 250 extracted ones), and it does not
depend on line thickness (correlation 0.05). The tracer is not the cause: it sits on
the ink centroid (median difference -0.02 px). So this is a dataset convention. It
must not be baked into the product; the scorer compensates for it and reports both.
One pixel is 1 % of the data range on a typical chart, so without this every chart
looks worse than it is, and real improvements are hidden.

### 2.2 Points are read at one column, the label's centre

`_proposed_points` reads `trace.y_at(round(label.center_x))`.

- The label centre is not the tick: 24 % of labels are more than 2 px off, and
  diagonal labels (50 of 204 dev charts) are 7-10 px off because their anchor is the
  end of the text (`68306913c57c`).
- A steep segment multiplies any x error. First points lying on the left spine are off
  by 11-65 px (`01b655fbe28a`, `08254b843a2e`, `0c240c3d7f65`, `3700b52d7400`).
- At a vertex a single column is the least reliable place on the line: peaks read
  0.4 px low and valleys 0.3 px high, on top of 2.1.
- `y_at` falls back to the nearest column up to 6 px away, which invents points for
  labels the line never reaches (`aa7f0639f043`, `665ebcbad177`).

### 2.3 The trace has holes exactly where it is read

Columns that are more than 85 % ink are deleted as gridlines. Vertical gridlines stand
on the x ticks, which is where every data point is. 38 dev charts lose points this way
although their labels are right (`4fd28d25db0e`, `1d9a8fda551a`, `4eb18031b58f`).
Gaps of up to ten columns are filled by a straight line, which cuts corners off
vertices.

### 2.4 Tracer robustness

- Ink is "darker than the image's 90th-percentile brightness". A shaded plot area is
  then all ink and the whole plot is deleted as gridlines: `461ee8643fce` traces 4 px.
- The tracer never looks at OCR. The widest component seeds the chain, so a line of
  annotation text inside the plot wins over a dashed series (`402e23008565`).
- Grayscale only. About 40 % of series are coloured and trivially separable from grey
  gridlines and black text. It is also the only way to more than one series.
- `LineTrace.confidence` is the share of columns that were not interpolated. It is
  1.0 for the 4 px trace above and 0.85 for the traced text; it says nothing.

### 2.5 Bugs in the hand-off

- Wrapped labels are joined only when their rounded centres are *equal*; `OCT` over
  `2019` at 44 and 41 px become two points (`49c9dae0459d`).
- `float(f"{value:.4g}")` rounds to four significant digits. An axis from 0.11981 to
  0.11987 loses all its data: errors of 26-50 % of the range (`3700b52d7400`).
- Only label text is emitted, never a numeric x, although the x scale is fitted.

### 2.6 Scope limits

- One series only; no legend, no series name.
- Points exist only at labelled ticks. A dense curve (`49e636e6d853`, `aa7f0639f043`)
  is reduced to a handful of samples and the rest of the line is thrown away.
- There is no judgement of the series at all. The risk model scores the axes only
  (held-out AUC 0.775), so every chart still goes to a VLM.

### 2.7 LLM/VLM connection

- `base_url` always gets `/v1/chat/completions` appended, while `config/vlm.toml`
  documents the default as `.../v1`. Endpoints with another prefix cannot be used.
- `vlm.toml` documents `api_key_env`; `load_profile` rejects it as an unknown key.
  A key can only be written into the file in plain text.
- `max_tokens: -1` is a llama.cpp convention that hosted APIs reject.
- `response_format: json_schema` is assumed; no fallback for endpoints without it.
- No retry, a fixed 600 s timeout, and failures are swallowed with a warning.
- The evidence is about 4.8k tokens of JSON (every OCR token with box and reasons,
  the whole calibration dump). It overflowed Ollama's default context before.
- The image is always sent, so a text-only LLM cannot be used.
- The VLM is asked to extract everything again; the CV points are a hint.

## 3. Target design

### 3.1 Data model (`object_detection/models.py`)

```python
class SeriesPoint(StageModel):
    x: str  # label text as printed; wrapped lines joined by a space
    x_value: float | None = None  # the label as a number, when it parses
    value: float  # y in axis units, at full precision
    pixel_x: float  # where the point was read
    pixel_y: float
    method: Literal["vertex", "two_sided", "one_sided", "column"]
    residual: float = 0.0  # rms of the local line fit(s), pixels


class LineSeries(StageModel):
    points: list[SeriesPoint] = []
    # The centreline simplified to its vertices, in pixels and, when both axes have a
    # scale, in data coordinates. This is the dense (x, y) list of the drawn curve.
    polyline_pixels: list[tuple[float, float]] = []
    polyline_values: list[tuple[float, float]] | None = None
    diagnostics: dict[str, float] = {}
    risk: SeriesRisk | None = None  # work package 4


class SeriesRisk(StageModel):
    probability: float  # that the series is not fully right
    needs_llm: bool
```

`OcrCvStageResult.line_series: LineSeries | None`. `LineTrace` stays as it is.

All pixel coordinates in the CV stage are row/column indices, as they are today.
Do not add half-pixel corrections anywhere in the product code.

### 3.2 Reading points (`computer_vision/series_points.py`, new)

Input: image, OCR, roles, both calibrations, plot region, trace.

1. **Labels.** Group x-label tokens into labels. A token whose role reason is
   `wrapped line of x label <id>` belongs to that label; so do tokens stacked on each
   other with overlapping x extents. Text is the lines top to bottom.
2. **Tick x for each label.** Collect evidence of where ticks are: tick marks on the
   bottom spine (short vertical strokes just below or just above
   `plot_region.box.bottom`) and vertical gridlines inside the box. For each label take
   the nearest evidence within 0.35 of the label pitch. If most labels have evidence
   and their offsets agree (spread of a pixel or two), use the evidence position, and
   the common offset for labels without evidence. Otherwise keep the label centre.
   Labels printed *between* tick marks (`49e636e6d853`) have evidence half a pitch
   away on both sides; that is not an offset and must leave the centres alone.
   Diagonal labels without evidence: measure which anchor is closest to the truth on
   dev (centre, or the upper end of the text) and use that.
3. **Value at a tick.** Do not read one column. Fit a straight line to the observed
   (not interpolated) trace columns on each side of the tick, from a guard of a pixel
   or two out to about 0.45 of the pitch. If a fit is curved (rms above ~0.75 px), drop
   its far end and refit.
   - Both sides fit and their slopes differ: the lines' intersection is the vertex. If
     it lies within `min(0.3 * pitch, 6 px)` of the tick, the point is the vertex
     (`method="vertex"`), with its own x and y.
   - Both sides fit, no usable vertex: the mean of the two fits at the tick x
     (`two_sided`), if they agree to ~1.5 px; if they do not, fall back to the column
     read (`column`).
   - One side only (the series starts or ends here): that fit at the tick x
     (`one_sided`), but only if the trace comes within about 3 px of the tick.
     Otherwise there is no point: the line does not reach this label.
   - Neither: no point.
4. **Value.** `calibration.value_at(pixel_y)`, unrounded. Where a rounded value is
   shown to a model, round to a tenth of one pixel's worth of value, never to
   significant digits.
5. **Polyline.** Simplify the traced centreline (for instance `cv2.approxPolyDP`,
   about 1 px tolerance, at most ~60 vertices); map through both calibrations when the
   label axis has a numeric scale. Shift the label scale by the tick offset from
   step 2 first.

Every threshold above is a starting value. Tune on dev, keep what the benchmark
supports, and say what changed.

### 3.3 Tracer (`computer_vision/line_series.py`)

Hypotheses, in the order to try them. Each is kept only if dev improves and nothing
else gets worse; measure them one at a time.

- H1 Background from inside the plot box (median of the box), ink as the absolute
  difference from it, so shaded and dark plot areas work. Fixes `461ee8643fce`.
- H2 A component that lies almost entirely inside OCR text boxes and is no taller than
  that text is text: never a seed, never chained. Do not blank the boxes; the line may
  pass through them. Fixes `402e23008565`.
- H3 Where a gridline column or row was cut, the series is still there underneath.
  With section 3.2 reading from both sides this may no longer matter; check before
  building anything.
- H4 If the series is clearly coloured and the grid is grey, trace on the colour mask.
  Only worth it if failures remain that H1-H3 do not explain.

Known traps, from earlier rounds: a free-running walker locks onto gridlines; the
biggest component is only a fragment of a dashed series; "densest thin band" per
column is biased against the plain median; seed by x reach, not area.

### 3.4 Benchmark (`benchmark/axes.py`)

Score `stage.line_series.points` against `chart.series`, matching x by `_series_key`:

- `series_recall`, `series_precision`: matched / truth, matched / predicted points.
- `series_exact_x`: charts with every truth point matched and no extra point.
- `series_err`, `series_err_p90`: point error as a share of the data range.
- `series_ok_2`, `series_ok_5`: charts that are `exact_x` with every error within
  2 % / 5 %.
- `series_bias_px`: median signed error in pixels (value error over `|slope|`,
  linear axes), negative when values read low.
- `series_ok_2_raw`, `series_ok_5_raw`, `series_err_raw`: the same without the
  compensation below.
- `tick_x_ok`: matched points whose `pixel_x` is within 2 px of the annotated tick.

`TRUTH_LINE_OFFSET_PX = 0.8`: before comparing, re-read each point 0.8 px higher,
`calibration.value_at(point.pixel_y - 0.8)`. Explain in the module docstring and the
README why (section 2.1). The `_raw` metrics skip it. If `series_bias_px` computed
after compensation is not within about +-0.3 px on dev, report it; do not retune the
constant.

Keep every existing metric and its meaning.

### 3.5 Quality gate and CV result (work package 4)

- `computer_vision/risk.py`: `series_risk_features(stage)` from what the stage knows
  without truth. Candidates: share of labels with a point; share of points by method;
  median and worst fit residual; disagreement of the two sides; tick-evidence share
  and offset spread; trace coverage of the plot width and number of pieces; the
  *reconstruction residual* (mean and worst distance between the polyline through the
  points and the traced centreline, which is large when the line has structure
  between labels or the points are wrong); plot-region confidence; calibration
  confidence, residual and whether ticks were aligned; axis-risk probability; points
  outside the calibration's extrapolation limits.
- Fit with the existing numpy logistic (`benchmark/train_axis_risk.py`, generalised as
  little as possible). Label: the chart is not `series_ok_5`. Fit on dev with
  cross-validation, report on test: AUC, and for a few thresholds the share of charts
  accepted and how many of the accepted are right. Pick the threshold where accepted
  charts are about 95 % right on dev cross-validation. Weights go in
  `object_detection/series_risk_model.json`.
- `cv_result` in the stored OCR/CV record (`OcrExtractionResult.to_dict()`, top level,
  next to `stage_result`):

  ```json
  {"chart_data": {"chart_type": "line", "log_scale": false,
                  "series": [{"name": "...", "points": [{"x": "2001", "y": 12.3}]}]},
   "needs_llm": false, "probability": 0.07}
  ```

  `chart_data` validates as `vlm_schema.ChartData` or is `null` when there is no
  series. The name is the y-axis title if simple geometry finds one (text left of the
  value ticks, alongside the plot), else `"series"`.
- Evidence for the model (`format_ocr_output`), line charts with a series only; bar
  charts and line charts without a series keep today's format. Target under about
  1,200 tokens:

  ```json
  {"chart_type": "line_chart", "image_size": [512, 320],
   "y_axis": {"scale": "linear", "range": [0, 8000], "tick_labels": ["0", "1000"]},
   "x_axis": {"labels": ["1978", "1980"], "numeric": true},
   "other_text": ["Inflation rate", "Time"],
   "measured_series": {"points": [["1978", 5150.0]], "labels_without_point": ["2009"],
                       "needs_review": true, "doubts": ["..."]}}
  ```

### 3.6 LLM/VLM connection (work package 5)

`VLMProfile` (all optional in the TOML, defaults keep today's behaviour unless noted):

| field | meaning |
|---|---|
| `base_url` | Server root (`http://localhost:11434`), API root ending in a version segment (`https://api.openai.com/v1`, `https://api.z.ai/api/paas/v4`, `.../v1beta/openai`), or the full `.../chat/completions` URL. The client completes it: ends with `/chat/completions` -> as is; last segment is `v<digit>...` or `openai` -> append `/chat/completions`; else append `/v1/chat/completions`. |
| `api_key_env` | Name of an environment variable holding the key. Wins over `api_key` when the variable is set. |
| `api_key` | Literal key, as today. |
| `timeout` | Seconds, default 600. |
| `max_retries` | Default 2; retry connection errors, timeouts, 429 and 5xx with backoff. |
| `max_tokens` | Default unset, and then **not sent** (today `-1` is sent). |
| `seed`, `temperature` | Defaults 1 and 0 as today; unset means not sent. |
| `structured_output` | `"json_schema"` (default, today's behaviour), `"json_object"`, or `"none"`. In the last two the schema goes into the prompt and the reply is parsed leniently. |
| `send_image` | Default true. False sends text only, for a plain LLM. |
| `extra_body`, `extra_headers` | Tables merged into the request, for provider options such as Ollama's `options.num_ctx`. |
| `repair_prompt` | Prompt used when a CV result exists (below). |

Reply parsing in every mode: accept content as a string or a list of text parts,
drop a leading `<think>...</think>` block and Markdown code fences, take the first
JSON object, validate as `ChartData`. Never log the key.

Routing in `start_vlm`, per chart, from `image_set.get_ocrcv_raw(id)["cv_result"]`
(absent or malformed means no CV result):

1. `skip_confident` is on, `chart_data` validates and `needs_llm` is false: store
   `chart_data` as the result and `{"source": "cv", "probability": ...}` as raw. No
   request.
2. `chart_data` exists otherwise: send `repair_prompt` plus the evidence. The prompt
   tells the model that `measured_series` was measured from the drawn line to a
   fraction of a pixel, to keep those numbers unless the image clearly contradicts
   them, to fix label text OCR misread, to supply points listed in
   `labels_without_point`, and to name the series from the legend or y-axis title.
3. No CV result: today's extraction.

The existing axis-risk routing to `review_vlm` stays. `skip_confident` defaults to
**off**: `start_vlm(..., skip_confident=False)`, `parse_folder(...,
skip_confident_charts=False)`, CLI `--skip-confident`.

## 4. Work packages

| | what | files |
|---|---|---|
| WP0 | `SeriesPoint`/`LineSeries`, a reader that reproduces today's behaviour, the section 3.4 metrics; confirm the section 2 baseline (raw) | models, series_points, axis_analysis, detection_pipeline, benchmark/axes |
| WP1 | Section 3.2 | series_points, debug overlay |
| WP2 | Section 3.3 | line_series |
| WP4 | Section 3.5 | risk, train script, detection_pipeline, model json |
| WP5 | Section 3.6 | vlm/*, config/vlm.toml, api.py, cli.py, docs/design_notes/vlm.md |

WP0-WP2 then WP4 are one line of work; WP5 is independent and only shares the
`cv_result` contract.

Targets for WP0-WP2 on dev, with test within about five points of dev:
`series_exact_x` >= 80 %, `series_ok_5` >= 65 %, `series_ok_2` >= 45 %,
`tick_x_ok` >= 90 %. These are aims, not gates. Report what was reached and what the
remaining failures are; a number reached by fitting dev charts one by one is worth
nothing.

Correction after the first round: the value targets were set too high. An ideal
reader (ink centroid at the annotated x, annotated ticks as the scale, 0.8 px offset)
reaches only 77 % of dev charts within 5 % and 54 % within 2 %, because the annotated
points are human clicks that sit a median 0.76 px (p90 2.7 px) from the ink. The
86 % in section 2 measured the annotations against themselves, not against the image.
`tick_x_ok` tops out near 92 % for the same reason.

## 5. Rules

- Tune on dev. Run test for the aggregate table only; never open a test chart or its
  record. Earlier rounds showed one-off dev rules do not transfer.
- Measure every change on the whole pipeline, and remove changes that do not help.
- Axis recognition is out of scope: `ocr.py`, `roles.py`, `calibration.py`,
  `ticks.py`, `normalization.py` are not to be changed, and every existing
  `bench-axes` metric outside `series_*`/`line_*`/`plot_*` must stay identical.
- OCR is cached in `reports/axes/paddle_cache`; a bench run takes about 20 s. If one
  takes minutes, Paddle is loading (2.4 GB per worker): stop and find out why.
- No new dependencies. Keep the CV stage fast: it is about 24 ms a chart without OCR
  today; report the new figure.
- Follow `CLAUDE.md` at the repository's parent: the least code that does the job, no
  speculative options, changes confined to the task, existing style. Module docstrings
  here state the method and the measurement behind it; keep that up.
- Tests: synthetic images as in `tests/sci_fi_parser/object_detection/test_line_series.py`
  for new CV behaviour, mocked HTTP as in `tests/sci_fi_parser/vlm/test_vlm.py` for
  the client. `ruff check` and `ruff format` on the files you touch. All 308 existing
  tests keep passing, changed only where behaviour is meant to change.
- No commits, no branch or stash operations.
- Do not call hosted models or any endpoint outside this machine.

## 6. Status, 2026-11-12 (end of the session)

All five work packages are in the tree, uncommitted. 385 tests pass; `ruff check` and
`ruff format --check` are clean. Line charts, compensated metrics:

| | dev before | dev now | test before | test now |
|---|---|---|---|---|
| `series_exact_x` | 67.2 | 83.8 | 68.5 | 77.2 |
| `series_ok_5` | 46.6 | 60.3 | 52.1 | 60.7 |
| `series_ok_2` | 22.5 | 34.3 | 24.2 | 30.6 |

Differences from the design above:

- Vertex snapping (3.2 step 3) is gone: the intersection sits 1.7 px from the
  annotated tick in the median and made results worse. A point is the two sides' mean
  at the tick, one side at a series end, or the column read.
- One-sided reach is 5 px, not 3, and a tick with no fit on either side still reads
  the column when the trace is within 2 px.
- The value scale is refitted on the drawn tick rows when three or more are found
  (`ticks.py`), which section 5 had ruled out of scope before the user opened it.
- The tracer widens a plot edge known only from a label by 12 px.
- H4 (colour mask) was not built. Special handling of sharp peaks and of series that
  start on a steep stroke was tried and removed: better per point, no chart-level gain.
- The series name is the y-axis title only when OCR read it with confidence >= 0.98.

Quality gate (`series_risk_model.json`, 26 features, fitted on 203 dev charts): AUC
0.821 in dev cross-validation, 0.756 on test. At the chosen threshold it accepts
15 % of dev charts (96.8 % of them `series_ok_5`, cross-validated) and 16 % of test
charts (88.6 % `series_ok_5`, 91.4 % `series_exact_x`). It does not reach 95 % on
test, so `--skip-confident` stays off by default.

Not measured: what the repair prompt does to accuracy. One live call (`gemma4:e4b`,
33 s, 1,272 tokens) kept the measured values and added a point for a label the
annotation has none for.

Remaining dev failures of the reader: annotation quirks (16 charts), label text OCR
did not deliver (9), plot box too small (4), a confidence band or dark gridlines traced
instead of the series (2); among charts with every point found, steep strokes at the
spine (21) and points read at an x more than 2 px off (14).
