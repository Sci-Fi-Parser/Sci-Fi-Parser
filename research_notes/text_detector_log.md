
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
