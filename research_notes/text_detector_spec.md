# Spec: fine-tuning the text detector on real charts

Status: approved plan, to be built step by step. Author of the plan: Claude (2026-11-19).
Builder: GLM 5.3. Human labeller: the project owner ("the labeller").

Read this whole file before starting. Each step ends with a written report and, where
stated, a STOP / PROCEED decision. Do not start a step before the previous step's report
exists and its criterion says PROCEED.

---

## 1. Why this work exists (measured facts, do not re-derive)

- Axis reading on real Benetech charts: `bench-axes --split test` gives `both_clean` 76.8 %
  (470 charts: horizontal_bar 39, line 219, vertical_bar 212). Dev split: 83.0 % (483).
- With perfect text (`--ocr-mode oracle`) the same logic reaches about 95 %. The gap is
  text, not role or calibration logic.
- The recogniser is not the problem: `PP-OCRv6_medium_rec` is the best tested (94.3 % on
  dev crops); its errors are mostly crops holding two text lines.
- The detector is the problem: neighbouring labels merged into one box ("Jan Feb Mar"),
  missed single-digit ticks (~9 px tall), two-line crops, vertical text.
- Tuning detector thresholds and zooming has been tried and loses charts end to end. Do
  not retry it. The lever is fine-tuning the detection model (`PP-OCRv6_medium_det`,
  a DBNet-style detector) on chart images.
- Lesson that governs every evaluation here: a change that finds more text boxes can still
  lose charts, because it also finds junk. **Every decision is made on the full pipeline
  benchmarks, never on detection scores alone.**

Model choice is fixed: fine-tune the Paddle text detector. Do not substitute a vision
transformer, DETR, YOLO, Florence, Donut or any end-to-end OCR model.

## 2. Ground rules

1. Work on a new branch `text-detector` created from `axis-fixes`. Commit code only.
   Never commit anything under `train_data/`, `reports/`, model weights, or the
   Benetech zip.
2. Do not change role, calibration, tick, plot-region, series, pie or bar logic, nor any
   constant in `object_detection/ocr.py`. The only production change allowed is letting
   `Ocr` load a different detection model (section 4.1). If you believe another change is
   needed, stop and ask.
3. Split hygiene (strict):
   - Benetech `test` split charts: never in training data, never in the labelling pool,
     except the 24 charts of the detection eval set (section 6), which are labelled but
     never trained on.
   - `train_data/mf_filings/test`: never labelled, never trained on, never inspected
     image by image. Only scored.
   - `train_data/mf_filings/dev`: never labelled or trained on. It is the fund selection set.
   - `train_data/mf_filings/tagged`: do not use at all. It holds 28 line charts whose
     plotted values are known from the filings' XBRL data, and it is reserved as a future
     evaluation set for line values.
   - Test-split benchmarks run only where this spec says (Step 0 baseline, final gate).
4. Never report a number that was not produced by a run on the committed code of this
   branch. Every report lists the exact commands and the commit hash.
5. Before every OCR run or training run: check `free -m` (need ≥ 8 GB available) and
   `nvidia-smi` (other processes may use at most 4 GB of GPU memory). If either fails,
   wait or ask; do not start.
6. mffilings database: only via `train_data/mf_filings/tools/fetch_mf.py`. Read only,
   autocommit, `statement_timeout` 60 s, never leave a transaction open, no full scans of
   `raw_images` or `raw_filing_documents`, no requests to sec.gov.
7. Every new Python module gets pytest tests. `uv run pytest -q` must pass at the end of
   every step.

## 3. Step 0: baseline and detector ceiling (STOP / PROCEED)

Goal: measure how much a perfect detector would gain before anyone labels anything.

### 3.1 Fresh baselines (current production detector)

Run and save under `reports/detector/step0/baseline/`:

```
uv run bench-axes --split dev  --ocr-mode detected -o reports/detector/step0/baseline
uv run bench-axes --split test --ocr-mode detected -o reports/detector/step0/baseline
uv run bench-funds --data train_data/mf_filings/dev  --out reports/detector/step0/baseline/funds_dev
uv run bench-funds --data train_data/mf_filings/test --out reports/detector/step0/baseline/funds_test
```

(Adjust flags to what the CLIs accept; record the exact commands.) These numbers are the
baseline for every later comparison. Also record the median OCR milliseconds per chart on
the test split, with the `--jobs`/`--threads` used.

### 3.2 New OCR mode `oracle-det` in `bench-axes`

Add `--ocr-mode oracle-det` to `src/sci_fi_parser/benchmark/axes.py`:

- Boxes: every annotated text polygon of the chart (all roles), exactly as `_oracle_ocr`
  builds boxes and `text_height`.
- Text and confidence: the production recogniser (`PP-OCRv6_medium_rec`, same settings as
  production) applied to a crop of each polygon. Crop with the crop routine the installed
  paddleocr/paddlex uses for its own pipeline (find and import it; do not reimplement it).
  Before relying on it, render 20 crops of rotated polygons (45° and 90° labels) to
  `reports/detector/step0/crops/` and check that they read upright. Benetech's polygon
  point order must be confirmed on these samples.
- Everything after OCR is unchanged.

### 3.3 Sanity check (must pass before the decision)

On dev `tick_label` crops, the recogniser's exact match with the annotated text
(`label_matches(..., tolerant=False)`) must be ≥ 0.90. If it is lower, the crops are wrong;
fix them, do not proceed.

### 3.4 Decision

Run `bench-axes --split dev --ocr-mode oracle-det`. Do not run `oracle-det` on test.

Δ = `both_clean`(oracle-det, dev) − `both_clean`(detected, dev, from 3.1), in percentage points.

- **PROCEED** if Δ ≥ 5.0 points.
- **STOP** if Δ < 5.0 points. Write the report and end the project; do not build anything
  in later steps.

Why 5 points: a fine-tuned detector will recover only part of the perfect-detector gain.
Below 5 points, the likely real gain (about 2 points) does not justify 10–20 hours of
labelling.

Known biases of this ceiling, to state in the report: Benetech labels little text other
than ticks and titles (no junk tokens enter, so it is optimistic). Wrapped labels are single
multi-line polygons (the recogniser misreads them, so it is pessimistic). Count the
multi-line polygons involved.

### 3.5 Step 0 report

`reports/detector/step0/summary.md`, containing: baseline table (bench-axes per chart type
on dev and test: `both_clean`, `both_clean_strict`, `calibration_ok`, `plot_ok`, `series_*`
chart-level metrics; bench-funds dev and test: lines `count_ok`, `ends_ok`, `full_ok`,
`end_agreement`, `verified`, `verified_full_ok`, pies `verified`, bars `verified`), the
sanity check value, Δ overall and per chart type, the "fixable" list (dev charts failing
in detected mode but clean in oracle-det, with counts per type; also the reverse), and the
decision. Save the fixable list as `reports/detector/step0/fixable_dev.json`; Step 1 uses it.

## 4. Step 1: plumbing, data pools and labelling tool

### 4.1 Detector selection in production code

- `Ocr.__init__` gets a keyword-only `det_model_dir: str | Path | None = None`. When set,
  it passes `text_detection_model_dir` (and the matching `text_detection_model_name`, read
  from the exported model's config) to `PaddleOCR`. When None, behaviour is byte-identical
  to today. Verify the PaddleOCR 3.7 argument names against the installed package.
- `bench-axes` and `bench-funds` get `--det-model-dir`. bench-axes' `_CachedPaddle` keys on
  the settings, so a new model must produce cache misses; add a test proving it.
  bench-funds caches OCR by image name in `<data>/ocr/`, so with `--det-model-dir` it must
  read and write `<data>/ocr_<model_id>/` instead (`model_id` = model directory name).
  Never overwrite existing `ocr/` caches.

### 4.2 Data pools

Benetech labelling pool, 120 charts, all from the **dev** split, `source == "extracted"`,
types vertical_bar, line, horizontal_bar:
- Tier A: charts in `fixable_dev.json` (failing now, clean with perfect detection).
- Tier B: other dev charts with `both_clean` false.
- Tier C: random dev charts with `both_clean` true (seed 0).
- Take 90 from A, then B, keeping each chart type at least 20 % of the 90 where the tiers
  allow (all failing horizontal bars are welcome). Then add 30 from C.

Fund labelling pool, 180 charts:
- Sources: `train_data/mf_filings/dev2` (all usable charts) plus a new sample
  `train_data/mf_filings/label_pool` fetched with `fetch_mf.py` (new seed), excluding every
  filing_id present in dev, dev2, test or tagged. Classify with `classify_mf.py`; keep line,
  pie and bar charts. Fetch until at least 260 candidate charts exist, to leave room for
  prioritising. OCR them with the production pipeline (cached).
- Tier A: pipeline self-check fails: line chart with `series_verified` false or a printed
  end value left unpaired; pie not verified; bars read but not verified.
- Tier B: any token with confidence < 0.8.
- Tier C: random (seed 0).
- Take 140 from A, then B, then 40 from C. Keep chart types roughly in the pool's proportion.

Queue order (`train_data/text_labels/queue_train.json`): interleave sources in the repeating
pattern F B F B F (60 % funds / 40 % Benetech), tiers in order within each source, so that
**every prefix of the queue keeps the 60/40 mix and the worst failures come first.**

### 4.3 Labelling tool (`label-text`)

Purpose: correct pre-filled text boxes as fast as possible. Ergonomics decide every design
question; the labeller does 300+ charts.

Stack: Python standard-library HTTP server in `src/sci_fi_parser/labelling/server.py`,
console script `label-text` in `pyproject.toml`, static `index.html`, `app.js`, `style.css`
in `src/sci_fi_parser/labelling/static/`. Vanilla JS on a `<canvas>`, no build step, no CDN,
works offline. Usage: `uv run label-text --queue train_data/text_labels/queue_train.json`,
opens on `http://127.0.0.1:8765`.

**Pre-fill**
- Fund charts: the final tokens of the production `Ocr.run_ocr` (after its splits and
  merges), as quads where the token came from a rotated pass, else as axis-aligned boxes,
  with their text. Origin `ocr`.
- Benetech charts: annotated polygons and text (origin `benetech`), plus production OCR
  tokens that overlap no annotated polygon (IoU < 0.3), drawn in a different colour as
  suggestions (origin `ocr`).

**Screen**
- Chart fills the available area, scaled by an integer factor where possible, with
  pixelated rendering (toggle smooth). Mouse-wheel zoom around the cursor, space+drag pan.
- Loupe: a 4× magnifier following the cursor, toggled with `L`.
- Side panel: chart id, queue position, progress (done / skipped / unsure per source),
  median seconds per chart, the selected box's text field, warnings (below), and the failure
  context: for Benetech, the annotated tick texts the baseline missed (clicking one
  highlights its polygon); for funds, which self-check failed.
- Box colours by origin and by state (selected, edited, ignore). `H` hides all boxes; `T`
  toggles drawing the text above each box.

**Box model**: oriented rectangle (centre, width, height, angle). Stored and exported as 4
points in native image pixels, clockwise starting at the top-left corner of the text in its
reading direction.

**Keyboard map** (shown in a help overlay on `?`):

| Key | Action |
|---|---|
| click / Tab / Shift+Tab | select box / next / previous in reading order |
| Shift+click | add to selection |
| drag on empty area, or `D` then drag | draw a new box at the current angle preset |
| `S` | split the selected box at the cursor, across the text direction; text split at the nearest space to the cut (editable) |
| `M` | merge selected boxes into one (first box's angle); texts joined with a space |
| Delete / Backspace | delete selected boxes |
| `F` / Shift+`F` | tighten the selected box / all boxes to their ink (below) |
| `1` `2` `3` `4` `5` | angle preset 0°, +45°, −45°, +90°, −90° for the selection and for new boxes |
| Alt+drag handle | free rotation |
| arrows / Shift+arrows | move the selection 1 px / 5 px (image pixels) |
| drag edge handles | resize |
| Enter | edit text of selected box (Enter to confirm, Esc to cancel) |
| `I` | toggle "ignore" (illegible text, logos: exported as `###`) |
| Ctrl+Z / Ctrl+Shift+Z | undo / redo, unlimited within the chart |
| Ctrl+Enter | mark chart done, save, go to next |
| `K` | mark skipped (not usable), next |
| `U` | mark unsure (saved, flagged for review), next |
| `N` / `P` | next / previous without changing status |

**Tighten** (server endpoint, Python, unit-tested): warp the oriented box grown by 3 px to
an upright crop, grayscale, Otsu threshold, ink = the minority class, discard components
under 2 px area, new box = ink extent + 1 px padding on every side, mapped back to the
original angle. If no ink is found, the box is unchanged. Test: text drawn with
`cv2.putText` on a blank image at 0°, 45° and 90° is tightened to within 1 px of its ink
bounds.

**Warnings before Ctrl+Enter** (shown, never blocking): boxes overlapping each other by more
than 30 % of the smaller one; boxes with empty text and not ignored; boxes shorter than 4 px;
OCR suggestions still untouched (Benetech charts).

**Persistence**: autosave 500 ms after the last change and on every navigation, atomic write
(temporary file + rename) to `train_data/text_labels/charts/<source>/<name>.json`. On start,
resume at the first chart that is not done/skipped/unsure. The next image is prefetched;
switching charts takes under 150 ms on this machine.

Per-chart file schema:

```json
{
  "chart_id": "funds/0000030146-26-000398_1.jpg",
  "image": "train_data/mf_filings/label_pool/images/0000030146-26-000398_1.jpg",
  "width": 480, "height": 320,
  "status": "todo | done | skipped | unsure",
  "guideline_version": 1,
  "seconds_spent": 0.0,
  "updated": "ISO-8601",
  "boxes": [
    {"points": [[x, y], [x, y], [x, y], [x, y]], "text": "Jan", "ignore": false,
     "origin": "ocr | benetech | manual", "edited": false}
  ]
}
```

`seconds_spent` counts only time while the tab is focused and the user acted within the
last 60 s.

### 4.4 Labelling guidelines (version 1; shown in the tool on `G`)

1. **One box per text line.** A label wrapped over two lines gets two boxes.
2. **Box every legible text**: tick labels, axis titles, chart titles, legend entries, data
   labels, notes, footnotes, source lines. Not legend swatches, not markers.
3. **Separate labels get separate boxes, even when they touch**: "Jan Feb Mar" as three
   ticks is three boxes. One phrase on one line is one box ("Wave 1", "S&P 500 Index",
   "$10,000", "-2.5%").
4. The box follows the text baseline angle and is tight (use `F`).
5. Transcribe exactly as printed: keep typos, case, signs, currency and percent symbols.
   Superscripts are written inline with `^` ("10^3").
6. Illegible text, logos and decorative text: one box, marked ignore (`I`).
7. When unsure whether two pieces are one label or two: separate if they are different
   ticks or legend entries, otherwise one.

### 4.5 Exporter (`build-det-dataset`)

Console script. Reads done charts from the label files and writes a PaddleOCR text
detection dataset (`<image path>\t<JSON list of {"transcription", "points"}>`, with ignore
boxes as transcription `###`) under `train_data/text_labels/export/<run_name>/`.

For each chart it writes **the views the production pipeline feeds the detector**, with
labels transformed by the same geometry: native; the enlarged image when the pipeline
enlarges (same constants and interpolation as `ocr.py`); the −45° rotated view and, when
the pipeline would run it, the −90° view, produced by **calling or reusing the rotation
code of `_rotated_tokens`**, not a reimplementation. Boxes more than 50 % outside a view are
dropped; partly outside ones are clipped and marked ignore.

Options: `--first N` (first N done charts of the queue order), `--val-share 0.1` (validation
charts chosen per chart, not per view, stratified by source, seed 0), `--extra-auto` (section 5).

Tests: round trip of points through every view and back within 0.5 px; ignore boxes export
as `###`; no chart contributes views to both train and val.

### 4.6 Tool acceptance (with the labeller)

1. The labeller labels the first 20 charts of the queue.
2. Measured median `seconds_spent` must be ≤ 180 s per chart. If it is above 240 s, collect
   the labeller's complaints, fix them, and repeat on the next 20 before labelling continues.
3. The labeller confirms in writing that the tool is acceptable. Then labelling continues
   with the detection eval set (section 6) and the rest of the queue.

## 5. Step 2: training setup and pilot (no hand labels needed)

Runs while the labeller works.

### 5.1 Training environment

- A separate virtual environment outside the project's `uv` environment (for example
  `tools/det_train/.venv`, git-ignored). Never change the project's `paddlepaddle` 3.2.0 (CPU).
- Install a `paddlepaddle-gpu` build that supports the RTX 5080 (Blackwell, needs a CUDA
  12.8+ build). `paddle.utils.run_check()` must report the GPU working. If no working GPU
  build is found within two hours of effort, train on CPU and say so in the report.
- Training toolchain: the PaddleOCR or PaddleX training tools of the version matching
  `paddleocr` 3.7.0. Start from the **training** checkpoint of `PP-OCRv6_medium_det`. If
  none is published, use `PP-OCRv5_server_det`, and record this. The baseline remains the
  production `PP-OCRv6_medium_det` either way.
- Keep the default DB training recipe (augmentations, crop size, losses). Allowed changes:
  epochs, learning rate, batch size, and the post-processing used at evaluation must stay
  equal to production inference settings. Record the full config in the report.
- Export to an inference model under `train_data/models/chart_det_<run_name>/` and load it
  with `Ocr(det_model_dir=...)`.

### 5.2 Auto-labelled pilot data

Benetech **scatter** charts (`source == "extracted"`, 165 charts) are scored by no benchmark,
so they are free training data that contaminates nothing:
- Boxes: annotated polygons and text. Polygons whose text contains a newline, or whose
  short side is over 1.6 × the median tick-label short side in that chart, become ignore.
- Every production OCR token that overlaps no annotated polygon (IoU < 0.3) becomes an
  ignore region. (Benetech leaves legends and other text unlabelled; ignoring stops the model
  from learning to suppress them.)
- `build-det-dataset --extra-auto scatter` adds these to an export.

### 5.3 Pilot run and its criterion

Train `pilot` on the scatter auto labels only. Evaluate on the selection sets (section 6):
S-B, S-F, and E3 once it is labelled.

Pilot passes when the plumbing works end to end: training ran, the export loads in `Ocr`,
both benchmarks ran with `--det-model-dir` and wrote separate caches, and numbers are
reported next to the baseline. Its accuracy is information, not a gate. The pilot model is
never shipped.

## 6. Evaluation sets and metrics

Selection sets (used to choose between models; no test data):
- **S-B**: `bench-axes --split dev` excluding every chart in the Benetech labelling pool.
  Add `--exclude <file>` to bench-axes for this. Report its baseline from the same run style.
  (S-B leans towards easier charts because the labelled failures are removed; gains there
  understate the real gain.)
- **S-F**: `bench-funds --data train_data/mf_filings/dev`.

Detection eval set **E3** (hand-labelled, never trained on; `queue_eval.json`):
- 36 fund charts: a fresh `fetch_mf.py` sample `train_data/mf_filings/det_eval` (new seed,
  filings excluded as in 4.2), random among line/pie/bar charts, no prioritising.
- 24 Benetech **test**-split charts, random with seed 0: 10 vertical_bar, 10 line, 4 horizontal_bar.

E3 metrics, by a new console script `bench-det` (`src/sci_fi_parser/benchmark/det_eval.py`):
- Predictions: the detector alone on the primary view (the enlarged image when the pipeline
  enlarges that chart, else native), polygons mapped back to native pixels.
- Matching: polygon IoU ≥ 0.5, greedy by IoU descending, one-to-one. Predictions matching an
  ignore box are removed from both counts.
- Report per source: precision, recall, H-mean; small-text recall (truth short side ≤ 12 px
  native); merge rate (share of truth boxes left unmatched because a single prediction covers
  ≥ 50 % of their area and also ≥ 50 % of another truth box's area).
- Tests on hand-made polygons for each metric.

Final sets (used once, section 8): `bench-axes --split test`, `bench-funds --data
train_data/mf_filings/test`, and E3.

## 7. Step 3: training on hand labels, learning curve

Milestones: N = 75, 150, 300 done training charts (first N in queue order). At each one:

1. `build-det-dataset --first N` and train `nNNN` (hand labels only).
2. At N = 300 also train `n300auto` (hand labels + scatter auto labels).
3. Evaluate every model on S-B, S-F and E3 (E3 needs the eval set labelled).
4. Write `reports/detector/nNNN/summary.md`: same tables as Step 0 plus E3, each with
   difference to baseline in points and in charts.

Rules:
- After N = 75: if S-B `both_clean` and E3 recall are both no better than baseline, STOP
  and report. Something is wrong with the data, labels or training; diagnose before more
  labelling.
- Model selection uses S-B and S-F only. Pick the model with the highest S-B `both_clean`
  among those that do not lose more than one chart on any of S-F lines `count_ok`,
  `full_ok`, pies `verified`, bars `verified`, and that keep `verified_full_ok` at 1.0.
- After N = 300: report the gain from N = 150 to N = 300 on S-B `both_clean` and E3 recall.
  If either gained ≥ 2 points, recommend more labelling in the report and let the labeller
  decide. Never request labels on your own beyond the 300 + 60 planned.

## 8. Step 4: final gate (test sets, run once)

Run the selected model once on the final sets. A second run is allowed only if the first was
broken by a bug, documented in the report with both results.

The model ships only if **all** hold (baseline = Step 0 numbers):

| # | Criterion |
|---|---|
| G1 | bench-axes test `both_clean` ≥ baseline + 3.0 points |
| G2 | no chart type (horizontal_bar, line, vertical_bar) loses more than 2 charts net in `both_clean` |
| G3 | bench-axes test `calibration_ok` ≥ baseline − 0.5 points; `plot_ok` ≥ baseline − 1.0; series chart-level metrics (exact x set, within 5 %) ≥ baseline − 1.0 |
| G4 | bench-funds test: lines `count_ok`, `full_ok`, `end_agreement`, pies `verified`, bars `verified` each lose at most one chart (or series, for `end_agreement`) against baseline; `verified_full_ok` stays 1.0 |
| G5 | E3 H-mean ≥ baseline + 5.0 points on each source; E3 precision ≥ baseline − 2.0 points |
| G6 | median OCR time per chart on bench-axes test ≤ 1.25 × baseline, same `--jobs`/`--threads` |
| G7 | `uv run pytest -q` passes |

Target, not a gate: bench-axes test `both_clean` ≥ 85 %.

If a gate fails: do not ship, do not tune on test. Report which gates failed and by how much.

If all pass:
- Make the model selectable from configuration (default stays the stock detector until the
  owner switches it). Do not commit the weights; state in the report where they are and ask
  the owner how to distribute them.
- Refit `axis_risk_model.json` and `series_risk_model.json` on dev as their training scripts
  do, report the new AUCs next to the old (0.775 axis, 0.756 series on test), and commit the
  refitted weights only if the owner switches the default.

## 9. Reports

Every step writes `reports/detector/<step>/summary.md` and the raw benchmark JSONs next to
it, and appends a dated entry to `research_notes/text_detector_log.md`: what was run (exact
commands, commit hash), the numbers against baseline, decisions taken under this spec, and
anything tried and dropped with its measured effect. State clearly when something was not
measured.

## 10. Labeller time budget

360 charts in total (300 training, of which the first 20 are the tool trial; 60 eval), at a
target of 2–3 minutes each: roughly 12–18 hours. Suggested order: 20 trial charts → 60 eval
charts → training queue to N = 75 (first training milestone) → 150 → 300.
