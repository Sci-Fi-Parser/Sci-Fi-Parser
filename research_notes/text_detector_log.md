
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
