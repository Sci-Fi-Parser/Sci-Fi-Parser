# Spec: round 3 — make the recogniser fit the fine-tuned detector's boxes

Handoff notes for the agent that runs these experiments. Written 2026-11-29. Read this first,
then `research_notes/text_detector_spec.md` (sections 2, 6, 8) and the last entry of
`research_notes/text_detector_log.md`.

## 1. Where things stand (measured facts, do not re-derive)

- Fine-tuned PP-OCRv6_medium_det models trained on 300 hand-labelled charts beat stock on
  the labels themselves. bench-det on the training queue: n300 hmean 0.961 (Benetech) and
  0.953 (funds), stock 0.769 and 0.928. Benetech merge rate is 1.2 % for n300 vs 11.5 % for stock.
- They still lose in the pipeline. S-B both_clean (tolerant, 371 charts): stock 100.0 %,
  n300auto 87.3 %, n300 86.3 %, n300pad 82.5 %. S-F lines full_ok: stock 71.4 %,
  n300auto 61.9 %.
- Cause: on n75's 37 regressed charts, 33 fail on `wrong_labels`, i.e. the tick text is
  misread ("1993"→"21993", "Less than 2years"→"Lessthan"). The hand labels are tight to the
  ink, so the fine-tune emits tight boxes, and the recogniser's crops lose edge characters.
- A uniform pad on the training labels (`--pad-native 4`) helps where labels are far apart
  but merges close neighbours (S-B lines 94.6 → 85.6). Do not repeat pad sweeps.
- Both stock and fine-tuned models use the same DB post-processing: `thresh 0.3`,
  `box_thresh 0.6`, `unclip_ratio 2.0`, `limit_side_len 960` (see
  `train_data/models/chart_det_n300auto/inference.yml`). The geometry difference is learned.

Models on disk: `train_data/models/chart_det_{n75,n150,n300,n300auto,n300pad}`.
Hand labels: `train_data/text_labels/charts/{benetech,funds}/*.json`, each box with
`points`, `text`, `ignore`, `origin`. Training queue: `train_data/text_labels/queue_train.json`.

Two experiments follow. Run A first, because it is cheap and its result decides B's input geometry.

## 2. Ground rules

Section 2 of `text_detector_spec.md` applies unchanged (split hygiene, no commits under
`train_data/` or `reports/`, memory/GPU checks before every run, tests for new code, numbers
only from committed code). Work on a new branch `text-recogniser` from `text-detector`.

One production change is allowed, in the same spirit as spec 4.1. `Ocr.__init__` in
`src/sci_fi_parser/object_detection/ocr.py` gets two optional keyword arguments:

- `det_unclip_ratio: float | None = None`, passed to PaddleOCR as `text_det_unclip_ratio`
- `rec_model_dir: str | Path | None = None`, passed as `text_recognition_model_name`
  (read from the export's config with `_exported_model_name`) and `text_recognition_model_dir`

With both set to None the engine must be built exactly as before. Add the matching CLI flags
`--det-unclip-ratio` and `--rec-model-dir` to `bench-axes`, `bench-funds` and `bench-det`.

**Cache pitfall:** `benchmark/funds.py::_ocr_cache_dir` keys the OCR cache only on the
detector directory name (`ocr_<det dir name>`). Include the unclip ratio and the rec model
in the key, or different configurations will silently reuse each other's OCR. bench-axes
caches under its `-o` directory, so give each configuration its own output directory.
Add a test that two configurations get different cache dirs.

Change nothing else in `ocr.py`. Any other change: stop and ask the owner.

## 3. Experiment A: proportional dilation at inference (no training)

Hypothesis: raising `unclip_ratio` for the fine-tuned model dilates each box in
proportion to its size (DB unclip offset = area × ratio / perimeter). That gives the
recogniser margin without the constant-pad merges seen in n300pad.

Runs, all on `chart_det_n300auto` (best S-B fine-tune):

| run | unclip_ratio | purpose |
|---|---|---|
| A0 | 2.0 | control; must reproduce `reports/detector/n300auto` record for record, or stop and find out why |
| A1 | 2.4 | |
| A2 | 2.8 | |
| A3 | 3.2 | |

For each run: S-B (`bench-axes --split dev --exclude train_data/text_labels/pool_benetech_stems.json`),
then S-F (`bench-funds --data train_data/mf_filings/dev`), with `--jobs 6 --threads 4` as in the
earlier runs. Also run bench-det on the training queue to see how far detection IoU against the
labels drops as the ratio rises. This is informative only, since the labels are tight by design.

Report per run: the S-B by-type table, the S-F table (count_ok, full_ok, end_agreement,
verified, verified_full_ok, pies verified, bars rows_read/verified), and charts recovered and
regressed vs stock and vs A0. Classify the S-B failures (`wrong_labels` / `extra_labels` /
`missing` / merged) for the best ratio, as the n75 summary did.

Optional control, only if a ratio comes within 3 points of stock on S-B: run the **stock**
detector at that ratio. That shows whether the gain is specific to the fine-tune.

Decision:
- If a ratio reaches S-B both_clean ≥ stock − 1.0 point **and** passes the section-7
  selection rule (≤ 1 chart lost on each S-F metric, verified_full_ok 1.0), it becomes a
  candidate for the final gate (section 5). Experiment B is then optional.
- Otherwise, carry the ratio with the best S-B into B as its crop geometry, or 2.0 if none
  is better than A0.

If the S-B curve still rises at 3.2, add one point at 3.6 and stop there.

## 4. Experiment B: fine-tune the recogniser on the fine-tuned detector's crops

Hypothesis: `PP-OCRv6_medium_rec` was tuned on stock-geometry crops. If it is trained on
crops of the geometry the fine-tuned detector actually emits, the misread edge characters
should go away.

### 4.1 Crop dataset (`build-rec-dataset`, new console script, with tests)

- Charts: the `done` charts of `queue_train.json` (the hand-labelled 319). No other source.
  Never use Benetech test, `mf_filings/dev`, `mf_filings/test` or `mf_filings/tagged`.
- For each chart and each view the pipeline reads (native, plus the enlarged view where the
  pipeline enlarges), run the chosen fine-tuned detector configuration (n300auto plus the
  ratio from A).
- Match predicted polygons to non-ignore truth boxes, one-to-one at IoU ≥ 0.5, greedy as
  in bench-det. Each matched prediction gives a crop of the **predicted** polygon,
  cut with `axes.pipeline_cropper()` (the routine the pipeline itself uses; do not
  reimplement it), labelled with the truth box's `text`.
- Drop truth texts that contain a newline or are empty, and drop crops whose text holds a
  character outside the recogniser's dictionary. Report how many crops each rule drops.
- Add the same number of stock-geometry crops (stock detector, same matching) from the same
  charts. This mix guards against forgetting how to read the geometry the rest of the
  pipeline still produces.
- Split train/val **by chart** (90/10, seed 0). Write the PaddleOCR rec format
  (`<crop path>\t<text>`) to `train_data/text_labels/rec_export/<name>/`.

### 4.2 Training

- Config: `tools/det_train/PaddleOCR/configs/rec/PP-OCRv6/PP-OCRv6_medium_rec.yml`, copied to
  `tools/det_train/configs/PP-OCRv6_medium_rec_chart.yml`. Keep the production character
  dictionary and input shape. Lower the learning rate (start at 1/10 of the recipe's) and use
  20–50 epochs. Starting from the official pretrained rec checkpoint is mandatory.
- The pretrained checkpoint must be fetched the way the det one was. Baidu hosts are blocked
  by the VPN resolver; see `reports/detector/step2/env.md`. If it cannot be fetched, stop and ask.
- Write `tools/det_train/train_rec.sh`, mirroring `train_det.sh` (same memory/GPU checks,
  same venv, export to `train_data/models/chart_rec_<name>`).

### 4.3 Checks before any pipeline run

On the val crops of both geometries, report exact and tolerant match (`label_matches`) for
stock rec vs tuned rec. Also rerun the Step-0 sanity check: dev `tick_label` crops from the
annotated polygons with `--ocr-mode oracle-det` (stock reached 93.83 %). The tuned rec must
not lose more than 1 point there. If it does, it has forgotten stock geometry, so reduce the
lr or epochs or raise the stock-crop share, and retrain once.

### 4.4 Pipeline runs

| run | detector | rec |
|---|---|---|
| B1 | n300auto at the ratio from A | tuned |
| B2 | stock | tuned |

B2 tells whether the tuned recogniser also helps or hurts the stock detector. If B2 beats
stock on S-B and S-F, it is a candidate too. Evaluate both on S-B and S-F, with the same
tables as A. Apply the section-7 selection rule across A and B candidates together.

## 5. Final gate

Exactly as section 8 of `text_detector_spec.md`: one run of the single selected
configuration on the test sets, gates G1–G7, no tuning on test.

**E3 is still unlabelled** (59 of 60 eval charts), so G5 cannot be measured. Before Step 4,
ask the owner either to label the eval queue or to waive G5 in writing. Do not label it
yourself. Also note that `funds/0001193125-21-186773_3.jpg` is in both the train and eval
queues. It must be excluded from E3 or removed from training.

If nothing qualifies after A and B, stop and write the report. Do not start a round 4 on
your own.

## 6. Reports

Each experiment writes `reports/detector/round3/<run>/summary.md` with exact commands,
commit hashes and raw JSONs, and appends a dated entry to
`research_notes/text_detector_log.md`. State clearly what was not measured.
