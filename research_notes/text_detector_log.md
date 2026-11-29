
## 2026-11-19 — Step 0: baseline and detector ceiling (spec section 3)

Branch `text-detector` (from `axis-fixes`). Commits during the step: `d797c50`
(oracle-det mode + OCR timing), `718ac86` (rotated-crop sampling fix + render script),
`25cbd98` (4.1 plumbing), `a355439`/`9225383` (OcrToken.polygon, owner-approved ground-rule-2
exception), `7925119` (labelling package skeleton), `2e5581b` (Step 1/6 code: labelling
tool, pools/queues, exporter, bench-det — built on the owner's instruction to
parallelize sections 4–6 while Step 0 ran).

**Commands** (all `uv run` from repo root; raw JSONs under `reports/detector/step0/`):

- `bench-axes --split dev --ocr-mode detected -o reports/detector/step0/baseline` (d797c50) — both_clean 83.0 % (483)
- `bench-axes --split test --ocr-mode detected -o reports/detector/step0/baseline` (25cbd98) — both_clean 76.8 % (470)
- `bench-funds --data train_data/mf_filings/dev --out reports/detector/step0/baseline/funds_dev` (7925119)
- `bench-funds --data train_data/mf_filings/test --out reports/detector/step0/baseline/funds_test` (7925119)
- `python scripts/check_oracle_det_crops.py -o reports/detector/step0/crops`
- `bench-axes --split dev --ocr-mode oracle-det -o reports/detector/step0/oracle_det` (7925119)

Numbers vs baseline, decisions, and the STOP are all in
`reports/detector/step0/summary.md`. Short version:

- Baselines reproduce the spec's numbers exactly (dev 83.0 %, test 76.8 % both_clean);
  median OCR time test split 39 977 ms/chart at `--jobs 6 --threads 4` (host load ~100,
  inflated absolute).
- Crop-routine check: 20 rotated crops read upright (18/20 exact); Benetech point order =
  clockwise from the top-left of the text in its reading direction (verified on all dev).
- Sanity check PASS: 93.83 % exact on 7 898 dev tick_label crops (≥ 0.90).
- **Δ = both_clean(oracle-det, dev) − baseline = 74.7 % − 83.0 % = −8.28 points < 5.0 → STOP.**

Tried and dropped, with measured effect (diagnostics on the GPU venv, 150-chart dev
subset, not gate numbers): cropping polygons from the enlarged "primary view" instead of
native — *worse* (64.7 % vs 68.7 % subset both_clean); forcing oracle-det confidences to
1.0 — *no change* (68.7 %). Root cause of the negative ceiling: single-pass recognition
errors on tick crops (94.5 % tolerant per label, ~16 labels/chart) compound, while the
production pipeline's native+enlarged double read, rotated passes and line splitting
recover more than a perfect detector alone would add. Not measured: oracle vs oracle-det
per type on test (spec forbids oracle-det on test).

Note on provenance: the oracle 95.7 % both_clean figure quoted for context was produced
earlier on `axis-fixes` (`reports/axes/results_dev_oracle.json`); scoring is unchanged on
this branch, but it is not a number from this branch's runs and was not used in the gate.

The 95.7 %-vs-74.7 % spread means the *recoverable* part by perfect detection is bounded
well below the oracle gap; the spec's 5-point PROceed threshold assumed a *positive*
ceiling. Per the gate, the project ends at STOP: no queue building (4.2), no labelling,
no pilot or milestone training. Step 1–6 code and the GPU training environment stand
committed/ready but unused, per the owner's instruction to build them in parallel; the
fund-pool fetch/classify/OCR (label_pool 310, dev2 49, det_eval 90 charts) is staged.

## 2026-11-19 — Step 2 pilot (s-b/s-f) REJECTED

Trained the pilot fine-tune (official PP-OCRv6_medium_det pretrained, GPU, bs=4 at
~10 GB, 100 epochs, best epoch 37, det-val hmean 0.956; trainer host-RAM OOM at the
very end external to training, checkpoints intact) and evaluated it vs stock on the
same GPU, detection mode, identical code (stock GPU run reproduces the CPU baseline
record-for-record):

- S-B (dev, minus the 112 pool stems, 371 charts): pilot both_clean 87.9% vs stock
  100.0% (−12.1 pts); strict 84.4% vs 94.3% (−9.9). Labels fewer and fuzzier tick
  tokens kill the CI tolerance cases; the stock detector is saturated on this set.
- S-F (funds dev): line full_ok 61.9% vs 71.4% (−9.5), line verified 21.8% vs 32.7%
  (−10.9), pies verified 85.3% vs 91.2% (−5.9); bars unchanged (13/22).
- Numbers on the excluded pool set direction: the 112 S-B-excluded stems contain
  nearly all dev tolerance failures.

Verdict per the user's trial criterion: REJECT — worse than stock everywhere with
truth, and the binding constraint is label quality (Step-0's oracle-det ceiling
already showed current labels cannot reach the +5 gate even with oracle detection).
Round 2, if any, starts from E3 hand labels. Production keeps stock
PP-OCRv6_medium_det. Full report: reports/detector/step2/pilot/summary.md.
Env: kickstart worked — user-fixed GPU venv (paddlepaddle-gpu 3.2.0) + official
pretrained checkpoint; two operational notes recorded there (no CUDA context in the
fork parent, OCR workers jobs=1; trainer OOM at high host load).

## 2026-11-28/29 — Step 3: hand-label learning curve, round-2 padding; project closed

Labels: 320 queue charts hand-labelled (`426aaaf`, 319 done / 1 todo). Code: GIF reading
in export/eval (`4aab39e`), real-engine `dt_polys` fix in bench-det and
`build-det-dataset --pad-native` (`0dc8ccd`). Every model was trained with
`tools/det_train/train_det.sh <export> <name> 100 '' 4` (official PP-OCRv6_medium_det
recipe, GPU) and evaluated with the Step-0 S-B/S-F commands plus `--det-model-dir`.
Per-run reports: `reports/detector/{n75,n150,n300,n300auto,n300pad}/summary.md`.

| model | det-val hmean | S-B both_clean tol. | S-F lines full_ok | S-F lines verified | pies verified | bars rows_read |
|---|---|---|---|---|---|---|
| stock | — | 100.0% (371) | 71.4% | 32.7% | 91.2% | 13 |
| n75 | 0.875 | 90.0% (334) | 57.1% | 18.2% | 91.2% | 14 |
| n150 | 0.873 | 88.4% (328) | 59.5% | 23.6% | 91.2% | 13 |
| n300 | 0.897 | 86.3% (320) | 59.5% | 23.6% | 91.2% | 15 |
| n300auto | 0.914 | 87.3% (324) | 61.9% | 23.6% | 91.2% | 14 |
| n300pad (+4 px) | 0.902* | 82.5% (306) | 59.5% | 25.5% | 91.2% | 14 |

\* measured against padded val labels, so not comparable.

Decisions under the spec:
- After N = 75, S-B was 10 points below baseline. E3 could not be measured: the eval
  queue was never labelled (59/60 charts). The section-7 STOP rule fired on its
  measurable half. n150, n300 and n300auto were trained anyway as diagnosis while the GPU was idle.
- Gain from N = 150 to N = 300 on S-B: −2.2 points. No case for more labelling.
- Model selection (section 7): **no candidate qualifies**. Every model loses 5–16 points of S-B
  and 2–8 charts on S-F lines `full_ok`. Step 4 (test-set gate G1–G7) is **not run**:
  the spec runs the test sets only for a selected model. Production keeps stock
  PP-OCRv6_medium_det. G7 holds on this branch (`uv run pytest -q`: 652 passed).

Diagnosis (measured):
- bench-det against the hand labels on the training queue
  (`reports/detector/diag/`): n300 hmean 0.961 on Benetech and 0.953 on funds; stock 0.769 and 0.928.
  Stock's merge rate is 11.5% vs 1.2% for n300 on Benetech. The fine-tune *does* learn the
  guideline geometry: it fixes the merged labels and missed tiny ticks this project
  targeted. The pipeline still loses. On n75's 37 regressed charts, 33 fail on
  wrong_labels: tight boxes starve the recogniser's crops ("1993"→"21993").
- Round 2 (n300pad, 4 native px per side): padding helps on widely spaced ticks
  (vertical bars +1.7, S-F count_ok back to stock). It merges close neighbours (lines
  −9.0, horizontal bars −8.0). Net, n300pad is worse than n300 on S-B.
- Full dev including the 112 pool stems (all of them in the training export, so this is an upper
  bound): stock 83.0%, n300 76.2%, n300pad 73.1% tolerant. On the pool stems alone,
  n300 recovers +21/−3 charts. That gain comes from charts it was trained on, and it
  does not offset −51 held out. (n300pad full dev was rerun on 2026-11-29 after an interrupted run.)

Not measured: E3 (unlabelled), anything on the test sets, and a 2 px pad sweep (skipped:
it interpolates between two negative points).

Conclusion: the detector side is solved on the labels' own terms (hmean 0.77 → 0.96), but
detector and recogniser have to change together. Untried directions that follow from the
diagnosis, none of them requested:
(a) keep the fine-tuned model and raise its DB `unclip_ratio` at inference. Dilation is then
proportional to box size, which is what the n300pad reading says the recogniser wants.
It needs no retraining, but the production Ocr wrapper does not expose the parameter yet.
(b) fine-tune the recogniser on crops of the fine-tuned detector's geometry. Without
one of these, more detector labels will not help.

## 2026-11-29 — Round 3: inference dilation + recogniser fine-tune; no candidate qualifies

Branch `text-recogniser` from `text-detector`. Code commit `4ab00f6` (plumbing, padded
re-read, rec dataset + crop eval); spec `research_notes/text_detector_round3_spec.md`.
Reports: `reports/detector/round3/summary.md` plus `A/`, `B_rec/`, `A_u2.0/`, `B1/`,
`B2/`. Both untried directions from the round-2 log were run: (a) proportional dilation
at inference, (b) recogniser fine-tune on the fine-tuned detector's crops.

Commands (all `uv run`; S-B on the 371-chart dev subset, S-F on `train_data/mf_filings/dev`):

- `bench-axes --split dev --exclude train_data/text_labels/pool_benetech_stems.json
  [--det-model-dir train_data/models/chart_det_n300auto] [--det-unclip-ratio 2.0]
  [--rec-model-dir train_data/models/chart_rec_u2.0] -o reports/detector/round3/<run>/sb --jobs 6 --threads 4`
- `bench-funds --data train_data/mf_filings/dev --out reports/detector/round3/<run>/sf <same flags> --jobs 6`
- `build-rec-dataset round3_u2.0 --det-unclip-ratio 2.0` → 11 068 fine-tuned-geometry +
  8 748 stock-geometry crops from 319 queue charts, 17 864 train / 1 952 val lines.
- `tools/det_train/train_rec.sh train_data/text_labels/rec_export/round3_u2.0 u2.0` —
  PP-OCRv6_medium_rec, 40 epochs, lr 5e-5, best val acc 0.94518 (epoch 24) →
  `train_data/models/chart_rec_u2.0`.

| run | detector | unclip | rec | S-B tol / strict (371) | S-F count_ok | full_ok | pies | bars |
|---|---|---|---|---|---|---|---|---|
| stock | stock | 1.5 | stock | **100.0% / 94.3%** | 43/55 | 30/42 | 31/34 | 13/13 |
| A0 n300auto | n300auto | 1.5 | stock | 87.3% / 83.8% | 42/55 | 26/42 | 30/34 | 14/14 |
| A n300auto | n300auto | 2.0 | stock | 86.3% / 82.7% | 44/55 | 30/42 | 30/34 | 13/13 |
| B1 | n300auto | 2.0 | tuned | 84.6% / 80.3% | 43/55 | 29/42 | 29/34 | 14/14 |
| B2 | stock | 1.5 | tuned | 89.5% / 83.0% | 43/55 | 29/42 | 30/34 | 14/14 |

Decisions under the spec:
- **No candidate qualifies.** Section-7 rule: A and B2 pass the S-F constraints, B1 and
  A0 fail them (pies −2, full_ok −4). B2 is the rule's pick at 89.5% S-B, which is still
  39 charts below stock's 100.0% on this split. Step 4 (test sets, G1–G7) is not run.
  Production keeps stock detection and stock recognition.
- **The spec's A0 control was not a control.** The pipeline runs this model at unclip
  **1.5**, read from `paddlex/configs/pipelines/OCR.yaml`, not the 2.0 in the export's
  `inference.yml`. Verified by reproducing the stored round-2 run record-for-record on
  all 87 shared charts. So the round-2 baseline was already at 1.5 and A's "2.0" was a
  dilation.
- Deviation from spec 4.1: labels longer than the recogniser's `max_text_length: 25` are
  dropped and counted (2 069) rather than silently truncated at encode time. 563 of
  6 826 truth labels (8.2%) exceed it; 388 of those are readable at inference but were
  not trained, and 175 (>40 chars) are unreadable by this recogniser at any fine-tune.

Diagnosis (measured):
- Dilation saturates at 1.8–2.2 and the controls pay from 2.4 (97-chart probe, 47
  regressed + 50 controls). On the full 371 the best ratio is a wash: 2.0 gives −1.0
  point / −4 charts against 1.5. The 39 pure `wrong_labels` charts that cost S-B are not
  a box-margin problem.
- Padded re-read of every token (`benchmark/rec_reread.py`, own idea, off by default) is
  a null result: 4 of 252 tokens change on 12 regressed charts, none alters truth
  matching. The detector splits words (`"Upper Secondary"` → `"Upe"` + `"pry"`), so the
  missing glyphs lie outside any sane pad, and the recogniser is confidently wrong on
  the truncated crop, so confidence-based selection never picks the re-read.
- The recogniser fine-tune is the informative negative. B2 changes only the recogniser
  and stock reads 371/371 of these charts, so the swap costs **10.5 points on its own**.
  Round 2's tight-box diagnosis is a real mechanism but not the whole loss: the tuned
  recogniser is worse than stock even on stock boxes, and worse on the very val crops it
  was trained on (97.13% vs 97.69% exact). Those crops are selected from detections that
  already matched a hand label at IoU ≥ 0.5, i.e. the detections that already worked;
  the S-B failures are unmatched fragments and merges with no truth text to train on.
  The oracle-det tick-label check passed (94.25% vs 93.83%) while chart-level
  oracle-det `both_clean` fell 74.74% → 73.08%, so the loss is in non-tick text.

Not measured: E3 / G5 (eval queue still unlabelled, 59/60; `funds/0001193125-21-186773_3.jpg`
is in both queues and would have to be excluded), the test sets, a recogniser with
`max_text_length: 40`, and an lr/epoch sweep (not required: the 4.3 sanity check gained
0.42 points, and it needed to lose more than one to trigger a retrain).

State: `uv run pytest -q` → 682 passed. `ruff check .` reports 2 `E501` in test
files, both present unchanged at `adf7de1` before this round's commits. Code on `text-recogniser` at
`4ab00f6`; models `chart_det_n300auto` and `chart_rec_u2.0` on disk, untracked, read by
nothing in production. **Round 4 is not started** — spec 5 says stop when nothing
qualifies.
