# Benchmarks

Developer tooling for measuring extraction against annotated chart images. It is
not part of normal parsing. Four commands are installed with the package:

| Command | Module | Measures |
|---|---|---|
| `bench-pipeline` | `bench_pipeline.py` | End-to-end: pipeline stages + VLM, scored `ChartData` |
| `bench-ocr-cv` | `ocr_cv.py` | OCR/CV component metrics, no VLM |
| `bench-axes` | `axes.py` | Axis recognition on real Benetech charts, no VLM |
| `bench-funds` | `funds.py` | Multi-series line charts and pies from SEC fund filings, no VLM |

## Datasets

`bench-pipeline` and `bench-ocr-cv` read a directory with chart images in `images/` and ground truth in
one of two layouts (`--dataset`):

- `synthetic` (default): `truth.jsonl`, one record per image, written by the
  synthetic generator. Values, and optionally pixel geometry, are known by
  construction.
- `benetech`: `annotations/<image stem>.json` in the
  [Benetech](https://www.kaggle.com/competitions/benetech-making-graphs-accessible)
  format. `scripts/filter_benetech_vertical_bars.py` copies one chart type out of
  the extracted Benetech set.

Generate a synthetic dataset from the repository root:

```bash
uv run python -m scripts.synthetic.cli --config scripts/synthetic/synthetic_bars.toml --out train_data/synthetic
```

`--preview` renders one sample of every chart type, `--overlay` draws the truth
over each image, `--augment` adds JPEG/noise/blur. `scripts/synthetic/ocr_cv_stage.toml`
is a fixed vertical-bar set with full geometry for `bench-ocr-cv`. Every knob is
documented in `scripts/synthetic/config.py`.

## `bench-pipeline`

```bash
bench-pipeline --data train_data/synthetic --out reports/run1
bench-pipeline --data train_data/benetech --dataset benetech --model qwen3-vl:8b --limit 50
```

Images go through the same stage functions as `parse_folder`
(`start_classification`, `start_ocr`, `start_vlm`), so prompts and stage
behaviour match a real parsing run. Only charts the pipeline would send to the
VLM (classified as bar or line charts) get a prediction; the rest are scored as
"no prediction".

| Flag | Effect |
|---|---|
| `--vlm-config PATH` | VLM profile TOML (default: the packaged `config/vlm.toml`) |
| `--model NAME` | Override the profile's model, e.g. to compare models |
| `--no-classify` | Take the chart class from the truth instead of the classifier |
| `--no-ocr` | Send no OCR/CV context to the VLM |
| `--limit N` | Only the first N images, sorted by file name |

The VLM needs an OpenAI-compatible chat completions endpoint (see
`docs/design_notes/vlm.md`). To compare models or prompts, run once per
`--model` or `--vlm-config` into separate `--out` directories.

### Metrics

Truth and predicted points are matched on (series name, x label), ignoring case
and surrounding whitespace. When both sides have a single series, its name is
ignored.

- **Error**: `|predicted − true|` as a percentage of the truth data range,
  reported as mean, median, p95 and the share within 5 %. It only covers
  matched points, so a run that misses many points can still show a low
  error. Always read it together with recall and precision.
- **Recall**: matched / true points. **Precision**: matched / predicted points.
- **Missed / extra**: true points without a match / predicted points without a match.
- **Type accuracy**: share of charts whose predicted `chart_type` equals the
  truth; charts without a prediction count as wrong.
- **No prediction**: charts that were not sent to the VLM or whose extraction failed.

### Outputs

- `results.json`: `run` (start time, package version, dataset, enabled stages,
  VLM model, endpoint and prompt, seconds per stage), `summary`, `breakdowns`
  by synthetic `preset` / `density` / `labels_on`, and one row per chart.
- `report.html`: self-contained report with summary cards, breakdowns, the
  distribution of signed deviations, chart cards from best to worst with
  thumbnails, and a sortable per-chart table.

## `bench-ocr-cv`

```bash
bench-ocr-cv --data train_data/ocr_cv_stage --ocr-mode both --out reports/ocr_cv
```

Runs bar detection and axis analysis on vertical bar charts and scores the
intermediate OCR/CV results. `--ocr-mode oracle` feeds the synthetic truth OCR
tokens to the analysis, so role and calibration errors can be told apart from
OCR errors; `detected` runs PaddleOCR; `both` runs each. Oracle mode needs
synthetic data with full geometry.

Metrics per mode:

- **Role P/R/F1**: Y-tick and X-label role assignment of OCR tokens matched to truth tokens.
- **Y-tick recall**: true Y-axis ticks recognised with the correct text.
- **Calibration**: fit rate, success rate (normalized MAE < 0.01), and mean
  tick value error of the fitted linear Y-axis, normalised by the tick span.
- **Bars**: precision/recall of detected bar boxes at IoU ≥ 0.5, and exact bar
  count accuracy. Benetech data only has the bar count.

Outputs `results.json` (summary per mode plus per-sample records) and a small `report.html`.

## `bench-axes`

```bash
bench-axes --split dev                   # tune here
bench-axes --split dev --ocr-mode oracle # role errors only: annotated text as OCR
bench-axes --split test                  # report here; don't study its failures
```

Reads the extracted Benetech charts under `train_data/benetech_raw/train` and scores
each axis against the annotated tick labels. Charts are split by a hash of their name.
`both_clean` is the share of charts with every tick and label right; `both_clean_strict`
gives up the tolerance for typos in the truth text. `value_range_ok` and `label_range_ok`
compare each axis's reported range with its annotated ticks, the latter over the axes with
numeric labels (`numeric_label_axes`); `label_scale_ok` checks their pixel scale. A true log
axis is one whose annotated ticks lie on a straight line only in log space: `log_axes`
counts them, across both axes, for `log_recall` and `log_precision`.

Line charts also score the detected plotting area against the annotated `plot-bb`:
`plot_iou` (mean) and `plot_iou_median` (line charts only, so bar groups show `-`),
`plot_ok` the share at IoU >= 0.9, `plot_exact` at >= 0.95, and `plot_abstain` the
share with no box returned. Each chart record carries per-edge pixel errors and the
signal that produced each edge (`plot_edge_errors`, `plot_edge_sources`).

Line charts additionally score the traced series against its annotated polyline
(`visual-elements.lines`): `line_found` the share with a trace, `line_recall` the
share of annotated points with a traced column at their x, `line_y_ok` the share of
those within 5 px, `line_value_err` the median error of the point values mapped
through the value calibration as a share of the series' data range, and
`line_value_ok` the share of points within 2%. Every annotated point sits on an
x-tick, so each value pairs the traced height at that tick's column with the
data-series entry of the tick's text.

The points the pipeline hands on (`stage.line_series.points`) are scored against the
annotated `data-series`, matched by x label, as `series_*`. `series_recall` and
`series_precision` count matched points; `series_exact_x` is the share of charts with
every truth point matched and no extra one (a truth that repeats an x label cannot be);
`series_err` and `series_err_p90` are point errors as a share of the data range;
`series_ok_2` and `series_ok_5` the share of charts that are `exact_x` with every point
within 2 % / 5 %; `series_bias_px` the median signed error in pixels (linear axes,
negative when values read low); `tick_x_ok` the share of matched points read within
2 px of the annotated tick.

Benetech's annotated line points lie about 0.8 px above the centre of the drawn line,
relative to the gridlines. That also holds on its generated charts, whose values are
exact, so it is a convention of the dataset and not a tracing error. The scorer
therefore re-reads every point `TRUTH_LINE_OFFSET_PX` (0.8) higher before comparing;
the product code never shifts anything. `series_ok_2_raw`, `series_ok_5_raw`,
`series_err_raw` and `series_bias_px_raw` are the same metrics without that correction.

`review_share` is the share of charts the axis-risk model flags for a stronger VLM,
`review_caught` the share of wrong charts among those flagged, and `clean_unreviewed` how
clean the rest are. After changing the pipeline, refit the model on the dev results:

```bash
python -m sci_fi_parser.benchmark.train_axis_risk --review-share 0.3 \
    --out src/sci_fi_parser/object_detection/axis_risk_model.json
```

The series gate (`series_risk_model.json`) decides per line chart whether the CV series
needs an LLM (`needs_llm`). `gate_accepted` is the share of line charts it accepts,
`gate_ok_5` and `gate_exact_x` the shares of the accepted ones that are `series_ok_5`
and `series_exact_x`. Charts with no points are never accepted. Its label is "not
`series_ok_5`", and it reads `axis_risk`, so refit it after the axis model and after any
change to the series reader, from results written without a series model or with the old
one (the features do not depend on it), then run again for the gate numbers. The trainer
prints cross-validated and held-out tables of accepted share and cleanliness per
threshold and chooses the largest accepted set that is at least `--clean` (0.95) right:

```bash
python -m sci_fi_parser.benchmark.train_axis_risk --model series \
    --out src/sci_fi_parser/object_detection/series_risk_model.json
```

Paddle's raw output is cached in `<out>/paddle_cache`, so changes after OCR re-score in
minutes. Each worker holds about 2.4 GB, and a chart costs up to four OCR passes.

## `bench-funds`

```bash
bench-funds --data train_data/mf_filings/dev    # tune here
bench-funds --data train_data/mf_filings/test   # report here; don't study its failures
```

Charts from SEC mutual-fund shareholder reports: growth-of-$10,000 line charts with two to
six series, and allocation pies. The folder holds `images/`, `meta.jsonl` (one record per
image with its `label`), `ocr/<name>.json` (OCR tokens, written on first use, so later runs
need no Paddle) and `truth_lines.json`.

Nobody has typed in the data behind these charts. The truth is what can be read off them
with certainty: the number of drawn series and the end value the chart prints for each.

| Metric | Meaning |
|---|---|
| `count_ok` | every drawn series found and no extra one |
| `ends_ok` | every printed end value matched by a series' end within 2 % of the labelled axis span |
| `full_ok` | both |
| `end_agreement` | series paired with a printed end value whose *measured* end is within 1 % of the axis span of it |
| `shade_kept` | grey series (of charts with several) that keep one shade of grey from their first half to their second; one that changes shade has switched lines |
| `named` | series given a legend name (not checked against a truth) |
| `verified`, `verified_full_ok` | charts let off the LLM by `series_verified`, and how many of them are `full_ok` |

`ends_ok` mostly tests reading and pairing the printed values, since a paired value is
reported as printed. `end_agreement` is the test of tracing and scale; the scale's one free
shift is fitted on the same pairs, so it is not fully independent. Points between the first
and the last have no truth at all; `shade_kept` is the one check on them, and only for
grey lines. Charts marked `hard` in the truth (coinciding lines,
filled areas) are also reported apart.

Pies have no truth file. A record's `before` and `after` texts, when present, are passed
to the pie reader as hints. `total_is_100`, `pie_measured` (a round pie was found and its
slices measured) and `verified` (shares add up, each has a drawn slice of its size) are
what the reader can check on its own. Bar charts likewise: `rows_read` counts the charts
that are rows of a label, a bar and its printed percentage, `verified` those whose bars are
as long as their values say; bar charts with a value axis are not read by the CV stage.
