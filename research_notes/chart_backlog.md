# Engineering backlog for unsupported chart kinds

This is the working note for the coverage gap: the chart kinds our mf corpus actually
contains that the chart reader cannot parse today. It follows the coverage survey
(`reports/coverage/unsupported_charts.md` + `mf_coverage.{md,json}`, scanner:
`src/sci_fi_parser/benchmark/coverage.py`, commit `684f0d1`). Every item below needs
real engineering time — solutions, not patches. Ranked by (frequency ∧ parse-worth).

Evidence basis: a visual survey of 129 sampled images from `label_pool` + `det_eval`
(never `test`/`tagged`), plus quantitative self-check scans. Counts are a sampling
basis, not a census.

| # | kind | where it hides | status |
|---|---|---|---|
| 1 | Stacked bar charts | `bar_chart` (right class, missed kind) | **to engineer** |
| 2 | Area / filled-region line charts | `line_chart` | **to engineer** |
| 3 | Dark-background web screenshots | `line_chart` | **to engineer** |
| 4 | Table pages posing as charts | all three chart classes | **to engineer** (routing) |
| 5 | Donut / ring charts | `pie_chart` | **test first**, then engineer |
| 6 | Grouped (clustered) bar charts | `bar_chart` | **to engineer** |

Not observed anywhere in the sampled corpus (weak evidence, keep an eye out): scatter,
waterfall, candlestick, true dual-axis, 3D, semi-circle gauges, multi-panel boards.
No engineering planned until sightings exist.

Facts to keep in mind while planning:

* The bar-chart family (items 1 + 6) is where the self-check scan shows the reader
  truly *breaks*: 17 of 53 cached label_pool bars produce no labelled bars at all
  (`not_read`), and the "half of viewed bar charts are stacked" finding says a large
  share of those are stacked charts the reader has no path for.
* The line-chart `readable_but_unverified` mass (119 of 204 in label_pool) is normal
  for multi-line charts without printed end values — items 2 and 3 are hypotheses for
  part of it, not proven causes.
* A bar chart plot-region detector is in flight (child agent, scores plot_iou for
  vertical/horizontal bars against Benetech truth). Items 1 and 6 build on that
  region + the existing `computer_vision/bars.py` rect detection: once "the chart
  area" is known, segment tracing inside it becomes tractable.

## 1. Stacked bar charts — RESOLVED (2026-11-19); the prevalence claim was wrong

The survey estimated ~half of viewed bar charts stacked ("seen 14 of 30"). Careful
re-reading found the three named sightings are NOT stacked (a pos/neg sector chart,
a plain allocation layout the existing reader verifies, a plain bucket chart), and
a full-path sweep of 70 cached mf bar charts fired the stacked path twice, one
verified end-to-end (`0001398344-19-022147_10`, 3 columns x 2 series, agreement 1.0).
Stacked bars are REAL but RARE in the corpus, not dominant.

Engineered anyway (computer_vision/stacked_bars.py, models.StackedBars): kind
detector, segment tracing with span-weighted baseline voting, legend pairing,
gap-free-tiling self-check. Synthetic grid 160 variants: recall 120/120, zero
false-stacked, band-value MAE 0.19. Benetech carries no stacked truth, so truth
scoring is impossible there (verified: 0/19,262 bar files with segment geometry).

Why it fails: `labelled_bars.py` expects one printed value per bar and checks bar
length against it. A stacked column is several segments with no per-segment printed
values, so verification has nothing to check against, and the reader bails.

Engineering direction (own problem class, like `series` is for lines):
* kind detector: columns split into stacked segments (one column rect, N color bands)
  vs simple bars — color-band structure inside the plot region;
* segment tracing: per column, per color band, from the plot baseline up;
* legend pairing: legend text ↔ band color (reuse the line-series legend machinery);
* data model: per-category per-series values, cumulative from lengths + calibrated
  axis (like stacked data-series truth in Benetech train annotations);
* self-check: band lengths must tile the column exactly (gap-free, same order as the
  legend); printed totals when present verified against column length.

## 2. Area / filled-region line charts

Filled fills under/around series (seen 2 of 25 sampled lines; class total 267).
Examples: `train_data/mf_filings/label_pool/images/0001193125-25-047441_6.jpg` (grey
fill under curve), `0000810305-23-000002_3.jpg` (shaded region).

Why it fails (hypothesis): the fill boundary reads as a series line; `funds.py`'s
truth files already flag "filled areas" `hard`.

Engineering direction:
* pre-trace fill detection: large uniform-color region whose top edge follows the
  series; treat it as an *area band*, track its top edge as the series and suppress
  the band as a line candidate;
* feeds the tracer's candidate filtering (foreground mask minus filled regions),
  not a separate chart kind;
* regression corpus: keep the flagged `hard` examples as fixed test images.

## 3. Dark-background web screenshots

Navy/black plot backgrounds, thin anti-aliased series, right-hand axis labels, small
rasters (~480 px; seen 2 of 25 sampled lines). Examples:
`train_data/mf_filings/det_eval/images/0001398344-26-005988_4.jpg` (red on navy),
`0000030162-24-000001_3.jpg` (green/red volume bars + line, 479x308).

Why it fails: CV stages assume a light plot region; heuristics invert on dark
backgrounds.

Engineering direction: a cheap, global luminance probe of the plot region
(background luminance < foreground); when dark, invert/normalize the foreground mask
before tracing (and possibly upscale small rasters). Should be a preprocessing flag
propagated into the line/bar/tick stages, not per-stage branching.

## 4. Table pages posing as charts — GATED (2026-11-19)

The survey's 4 clear sightings were partly wrong too (the two "table" det_eval
pages are descending-bar infographics; the true chart-class tables are e.g.
0001635295-21-000009_2, 0001398344-19-021826_4, 0001193125-17-194529_2). Engineered
as a model-free gate (computer_vision/table_gate.py): 0/48 charts misflagged at the
default threshold on a 136-image hand-checked set, full-cached-corpus flag rate 2.3%,
and ZERO flags in the supported chart classes -- wired into the pipeline
(OcrExtractionResult.table_gate, chart reading skipped when gated) and the coverage
scan (table_page segment) so misfiled tables no longer count as broken charts.
Original sighting record:
`train_data/mf_filings/det_eval/images/0000897569-25-000004_10.jpg` (labeled
pie_chart), `_8.jpg` (labeled bar_chart), `train_data/mf_filings/label_pool/images/
0001635295-21-000009_2.jpg` (labeled line_chart).

Why it fails: not a chart; the reader produces garbage or nothing on a table grid.

Engineering direction: a pre-parse gate — grid/table detector (texture of aligned
row/column gutters, no plot geometry, many horizontal rules) that reroutes the image
to the table reader (out of chart scope) or marks it `not-a-chart`, so chart metrics
stop being polluted by misfiles and the table data stops being lost. Needs a small
hand-checked routing set to score the gate (precision/recall).

## 5. Donut / ring charts — RESOLVED (2026-11-19)

The original sighting record was wrong: `0001104659-26-071260_9.jpg` is a solid
5-slice pie with no center text (no "Cash 3%" token anywhere in its OCR); the note's
described candidate does not exist. A sweep of all 103 labelled pie_chart images
found the real hollow rings: **7 donuts, all in label_pool filing 0001398344**
(hole radius 0.40–0.60 R). `read_pie` handled holes up to ~0.65 R natively (ring
sampling absorbs them); above 0.70 R it collapsed to a single 100% "white slice".
Patched (`pie.py` `_measure`: ink-probe hole radius + band sampling around large
holes, off OCR text pixels) — now correct across the whole 0.15–0.85 R sweep, and
the unverified real donuts fail on text pairing (bare "63%" tokens, "25–35%"
ranges), never on the hole. Tests in `test_pie_donut.py`; details in
`reports/pie/donut.md`. No further engineering needed on this item.

## 6. Grouped (clustered) bar charts

Side-by-side columns per category with a legend (seen 2 of 30 viewed).
Example: `train_data/mf_filings/det_eval/images/0000894189-24-003554_4.jpg`.

Why it fails: no legend-to-name pairing exists for bars; the printed-value check
fails because typically only one column of the pair prints a value.

Engineering direction: subsumed by the stacked-bar work (same ingredients: columns
grouped by x-position across the plot region, group-size = columns per category,
legend color pairing); build after #1, sharing its legend and calibration machinery.

## Sequencing proposal

1. **#5 donut test** — hours, decides if engineering is even needed.
2. **#4 table gate** — small, unblocks clean metrics for everything else.
3. **#1 stacked bars** — biggest parse win in the corpus; needs the bar plot-region
   detector (in flight) as a base.
4. **#6 grouped bars** — reuses #1's machinery.
5. **#2 area fills** and **#3 dark backgrounds** — line-chart robustness; #3 likely
   small, #2 moderate.
