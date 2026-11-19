# Detecting Very Small, Sparse and Rotated Text, and Improving Low-Resolution Text, for Chart Tick Labels

Reading method: arXiv and conference papers were read as `pdftotext` output by targeted extraction of methods, tables and limitations, not cover to cover. Paddle behaviour comes from the installed `paddleocr 3.7.0` / `paddlex 3.7.2` source and the PaddleOCR repo. Items marked **[snippet only]** come from search-result text and were not confirmed in the full source. Arithmetic in "Inferences" is mine, and no experiment was run for these notes.

## 1. Which detection approaches best handle small or isolated short text?

### Takeaway
No paper found reports recall at about 9 px text height, so there is no published ranking for this regime. The strongest evidence favours staying on DB-family detection (PP-OCRv6_medium_det is the best-documented option for scale robustness). The installed model's training rules explain single-digit misses directly: polygons under 8 px on their short side are excluded from training.

### Cited Findings
**Direct evidence for digits and short text**
- On documents, fine-tuned scene detectors had three main error sources: incorrect splitting of long text, "merging instances in dense text regions and missing short stand-alone text, such as single-digit numbers". This is the closest published description of our failure — [Olejniczak & Šulc 2022](https://arxiv.org/abs/2210.07903).
- CLEval detection F1 in that study, on FUNSD / CORD / XFUND:
  - DBNet++: 97.42 / 98.58 / 97.90
  - DBNet: 96.07 / 98.55 / 96.30
  - TextBPN++: 96.11 / 99.19 / 96.05
  - CRAFT: 96.77 / 91.26 / 91.36
  - PAN: 81.44 / 98.12 / 86.39
  - Tesseract: 76.83 / 58.51 / 86.65
  - The deep detectors were fine-tuned, though the paper notes CRAFT has no publicly available training scripts — [same source](https://arxiv.org/abs/2210.07903).

**Size-binned recall (closest available)**
- Table VIII of the ATTR paper bins instances by share of image area: Small is under 0.2%, Large over 2%. Recall for Large / Medium / Small:
  - ABCNetV2: 87.6 / 84.6 / 69.8
  - DPText-DETR: 89.4 / 91.5 / 75.8
  - ATTR: 92.4 / 94.6 / 79.9
  - The small bin costs roughly 15 recall points against medium. The dataset was not stated in the passage I read — [ATTR](https://arxiv.org/abs/2211.13984).
- Pixel-Anchor's small-image comparison at 384×384 gives pixel-only R 0.872 / F 0.915, anchor-only R 0.898 / F 0.920, and combined R 0.902 / F 0.931 at equal precision 0.962 with pixel-only. The authors say anchor methods have higher recall on small images, and that the pixel method "tends to recognize two close text lines as one" — [Pixel-Anchor](https://arxiv.org/abs/1811.07432).
- A 2024 detector, TiTDet, targets tiny text and reports 86.0% F1 on ICDAR2015 **[snippet only]**; no per-size figures seen — [IOS Press](https://content.iospress.com/articles/journal-of-intelligent-and-fuzzy-systems/ifs236317).

**PP-OCR specifics (our stack)**
- PP-OCRv6 resolution-robustness Hmean, on 600 validation images resized by a factor, in-house benchmark — [PP-OCRv6 paper, Table 5](https://arxiv.org/abs/2606.13108):

| Model | 0.35× | 0.50× | 0.71× | 1.00× | 1.41× | 2.00× | 2.83× |
|---|---|---|---|---|---|---|---|
| v6_medium | 76.29 | 85.00 | 89.04 | 89.72 | 89.69 | 89.04 | 87.94 |
| v6_small | 71.86 | 81.12 | 86.35 | 88.52 | 88.65 | 87.75 | 86.52 |
| v5_server | 74.70 | 82.37 | 86.30 | 85.88 | 84.17 | 79.13 | 67.28 |

- PP-OCRv6 detection trains at 640×640, aggregates features at 1/4 resolution, and adds auxiliary DB heads. The docs credit a Dice-plus-Focal loss for "small and dense text", with no number attached — [paper](https://arxiv.org/abs/2606.13108); [docs](https://www.paddleocr.ai/latest/en/version3.x/algorithm/PP-OCRv6/PP-OCRv6.html).
- `PP-OCRv6_medium_det.yml` sets `shrink_ratio: 0.4` and `min_text_size: 8`. The config names the neck RepLKPAN, whereas the docs say RepLKFPN — [config](https://github.com/PaddlePaddle/PaddleOCR/blob/main/configs/det/PP-OCRv6/PP-OCRv6_medium_det.yml).
- `MakeShrinkMap` zeroes the training mask and sets the ignore tag when `min(height, width) < min_text_size`, so such polygons are neither positive nor negative examples — [make_shrink_map.py](https://raw.githubusercontent.com/PaddlePaddle/PaddleOCR/main/ppocr/data/imaug/make_shrink_map.py).
- Post-processing drops any box whose unclipped short side is under `min_size + 2`, with `min_size = 3`, so under 5 px. It also skips contours with fewer than 4 polygon points — [local paddlex processors.py](file:///home/alexis/Desktop/work/Sci-Fi-Parser/.venv/lib/python3.13/site-packages/paddlex/inference/models/text_detection/processors.py).
- Pipeline defaults in the installed `OCR.yaml` are `limit_side_len: 64`, `limit_type: min`, `thresh: 0.3`, `box_thresh: 0.6`, `unclip_ratio: 1.5`, `max_side_limit: 4000` — [local OCR.yaml](file:///home/alexis/Desktop/work/Sci-Fi-Parser/.venv/lib/python3.13/site-packages/paddlex/configs/pipelines/OCR.yaml). A 512×326 image therefore stays at native size apart from stride rounding.
- Sources disagree on defaults. The model's own `inference.yml` and training config use `thresh 0.2`, `box_thresh 0.45`, `unclip_ratio 1.4` — [config](https://github.com/PaddlePaddle/PaddleOCR/blob/main/configs/det/PP-OCRv6/PP-OCRv6_medium_det.yml). The docs state `unclip_ratio` 2.0, while their printed sample shows 1.5 — [OCR pipeline docs](https://www.paddleocr.ai/latest/en/version3.x/pipeline_usage/OCR.html).

**Other detectors, as far as their papers go**
- DB / DB++ on a GTX 1080Ti, with post-processing about 30% of inference time. ICDAR2015 at height 1152 (ResNet-50): DBNet F 87.3 at 12 FPS, DBNet++ F 87.3 at 10 FPS, so adaptive scale fusion added nothing on that small-text dataset at that size. Total-Text at height 800 (ResNet-50): DBNet F 84.7 at 32 FPS, DBNet++ F 86.0 at 28 FPS. Adaptive scale fusion does lift ResNet-50 from F 84.9 to 87.2 on MSRA-TD500 and from 83.4 to 85.3 on CTW1500 — [DBNet++](https://arxiv.org/abs/2202.10304).
- CRAFT: H-mean 95.2 on IC13, 86.9 on IC15, 73.9 on IC17, 82.9 on MSRA-TD500, 8.6 FPS on IC13, GPU. Its table warns FPS comes from original papers and is for reference only — [CRAFT](https://arxiv.org/abs/1904.01941).
- EAST: F 80.7 on IC15 with multi-scale tests, 13.2 FPS at 720p on a Titan-X — [EAST](https://arxiv.org/abs/1704.03155); figures also in [CRAFT Table 1](https://arxiv.org/abs/1904.01941).
- PixelLink abandons predicted instances with short side under 10 px or area under 300, and ignores short-side-under-10 ground truth in training. A finer output helps a little: 2s (1/2 resolution) F 83.7 at 3.0 FPS versus 4s (1/4) F 82.3 at 7.3 FPS on IC15 — [PixelLink](https://arxiv.org/abs/1801.01315).
- DPText-DETR uses ResNet-50 and its tables show about 17 to 20 FPS (hardware not read); the repo is PyTorch and Detectron2 based. It targets curved text and label-form robustness — [DPText-DETR](https://arxiv.org/abs/2207.04491).
- FCENet targets highly curved text; a keyword pass over the paper found no size breakdown — [FCENet](https://arxiv.org/abs/2104.10442).
- Chart-specific: Poco & Heer's bottom-up localiser beats Microsoft OCR at F1 88 / 86 / 80 versus 44 / 68 / 61 on Vega / Quartz / academic figures. Academic figures are lowest partly because of "text with very small font sizes" — [Poco & Heer 2017](https://wecount.inclusivedesign.ca/uploads/reverse-engineering-visualizations.pdf).

### Inferences
- A digit 9 px tall and about 5.5 px wide has `min(h, w)` under 8, so at native scale it is smaller than anything the detector was trained to mark as text (assuming training crops keep text near that scale). A two-digit label about 11 px wide is above the limit. This fits "single digits missed, longer labels found", and it predicts recovery at about 1.5× and above, because width is the limiting side.
- By ATTR's definition, a digit in a 512×326 chart covers about 0.03% of the image, well inside "Small" (limit 0.2%, about 334 px²). Expect published "small" recall to be optimistic for us.
- Table 5 supports the 3× pass on v6: it loses only 1.78 Hmean at 2.83×, while v5_server would have lost 18.6. Do not generalise enlargement results from v5 to v6 or the reverse. The paper does not report text heights, so 0.35× is only a loose proxy for tiny text.
- `limit_side_len` has no effect on a 512 px chart unless raised above 326; real resizing is what changes detection, which agrees with the project's earlier probe.
- The swap candidates (CRAFT, DPText-DETR, FCENet, TextFuseNet) need another framework and gain no documented small-text advantage. Priority should go to fine-tuning or to complementary non-deep recall (Question 6).
- Highest-value model change, if training is acceptable: fine-tune PP-OCRv6_medium_det on rendered charts with `min_text_size` lowered to about 3–4. Boxes come exactly from the renderer. Support: fine-tuned DB detectors reach 96–98 F1 on documents, and SAHI's fine-tuning contributes far more than sliced inference alone (Question 3). Paddle here is CPU-only, so training time needs its own check.

### Gaps
- No source gives recall by pixel height near 9 px, for any detector. A height-binned benchmark would have to be measured on Benetech truth boxes.
- TextFuseNet was not read. PSENet, PAN, FCENet and EAST give no tiny-text figures that I found.
- I found no official ICPR/ICDAR CHART Task 2 per-team detection scores; only the competition structure was located — [ICPR 2022 CHART](https://researchconnect.buffalo.edu/en/publications/icpr-2022-challenge-on-harvesting-raw-tables-from-infographics-ch/). Tick-label-only detection scores are unavailable.
- The effective thresholds come from reading config and were not printed at runtime. Print the `text_det_*` attributes on the pipeline object once to confirm them.
- The rule at `min_text_size` applies in training-crop coordinates after augmentation; the effective pixel size depends on scale augmentation that I did not trace fully.

## 2. Why do segmentation detectors merge adjacent text, and what reduces it?

### Takeaway
Merging happens when the thresholded probability map connects two instances, before unclipping. In Paddle, `thresh` and scale therefore control merging, while `unclip_ratio` and `box_thresh` do not. Published fixes (kernels, links, affinity) all separate instances earlier in the pipeline, and they need a model change.

### Cited Findings
- PSENet states the problem: segmentation struggles to separate close instances, so one false detection may cover them all — [PSENet](https://arxiv.org/abs/1903.12473).
- PSENet's remedy is to predict several kernels and expand from the smallest. Without kernels (scale 1) the network "fails to separate the text lying closely". Too large a minimal scale fails to separate; too small splits text lines incorrectly and training may not converge — [PSENet](https://arxiv.org/abs/1903.12473).
- PSENet speed is a real cost: per DB++'s comparison, PSENet-1s runs at 3.9 FPS on CTW1500 and 1.6 FPS on ICDAR2015 — [DBNet++](https://arxiv.org/abs/2202.10304).
- PAN predicts a text region, a kernel (shrink ratio 0.5 on ICDAR 2015), and similarity vectors that assign pixels to kernels. It reports F 79.9 at 84.2 FPS on CTW1500, on a 1080Ti plus one 2.2 GHz CPU thread — [PAN](https://arxiv.org/abs/1908.05900). Despite that, it had the weakest recall in the document study at FUNSD 70.57 and XFUND 77.90 — [Olejniczak & Šulc](https://arxiv.org/abs/2210.07903).
- PixelLink predicts 8-neighbour links per pixel, since close instances are "very difficult to separate via semantic segmentation" — [PixelLink](https://arxiv.org/abs/1801.01315).
- CRAFT predicts a character region score and an affinity score. Its binary map is `Sr > τr` or `Sa > τa`, then connected components and `minAreaRect`, so grouping is a thresholded link between characters — [CRAFT](https://arxiv.org/abs/1904.01941).
- DB training shrinks polygons by `D = A(1 − r²) / L` with `r = 0.4`; inference unclips by `D' = A' r' / L'` with `r' = 1.5` — [DBNet++](https://arxiv.org/abs/2202.10304).
- In the installed code, `segmentation = pred > thresh`, then `cv2.findContours`, then per-contour score and unclip. A multi-part unclip result is discarded (`len(box) > 1`) — [local processors.py](file:///home/alexis/Desktop/work/Sci-Fi-Parser/.venv/lib/python3.13/site-packages/paddlex/inference/models/text_detection/processors.py).
- Paddle's docs define `thresh` as the pixel threshold and `box_thresh` as the mean-score filter — [text detection docs](https://www.paddleocr.ai/latest/en/version3.x/module_usage/text_detection.html).

### Inferences
- Knob effects from the code:
  - `thresh` up splits touching contours, at some cost in recall.
  - `box_thresh` down recovers faint boxes and cannot merge anything.
  - `unclip_ratio` can only overlap boxes or fatten them; it cannot join contours.
- The two detection goals can use independent knobs: try a higher `thresh` with a lower `box_thresh`. Project memory records a probe of lower thresholds, which does not cover this pairing. Candidate grid: `thresh` {0.2, 0.3, 0.4, 0.5} × `box_thresh` {0.3, 0.45, 0.6}, with `unclip_ratio` raised when `thresh` rises, so boxes do not shrink into glyphs.
- Idealised kernel geometry from the DB formula, for ground-truth labels (real predictions are blurrier, so this is an upper bound on severity):

| Text, px (h × w) | D, px | Kernel, px (h × w) | Kernel at 1/4 map, cells |
|---|---|---|---|
| 9 × 5.5 digit, native | 1.43 | 6.1 × 2.6 | 1.5 × 0.66 |
| 9 × 14 label, native | 2.30 | 4.4 × 9.4 | 1.1 × 2.4 |
| 9 × 40 phrase, native | 3.09 | 2.8 × 33.8 | 0.7 × 8.5 |
| 27 × 16.5 digit, 3× | 4.30 | 18.4 × 7.9 | 4.6 × 2.0 |
| 27 × 42 label, 3× | 6.90 | 13.2 × 28.2 | 3.3 × 7.0 |

- At native scale a digit's kernel is under one 1/4-resolution cell wide, and a 4–6 px gap between labels is only 1 to 1.5 cells. Upscaling multiplies both, and this is the structural reason enlargement helps separation. It does not rely on recognition improving.
- With the ideal kernel, a thin "1" (3 × 9 px) unclips to about 2.5 px wide, below the 5 px floor. Native-scale loss of narrow digits may therefore partly be silent post-processing rejection. Check by patching `min_size` in a test harness, without changing production code.
- Fine-tuning with a smaller `shrink_ratio` would widen label gaps in training, by analogy with PSENet's kernels. It risks over-splitting, as PSENet's small-kernel result warns.
- CRAFT's affinity logic maps well to tick rows conceptually, but its weaker document scores and the lack of a CPU figure make it an experiment rather than a recommendation.

### Gaps
- No paper quantifies merge rate against `unclip_ratio`, `shrink_ratio` or inference threshold on tick-like rows.
- I found no merge-specific metric in DB or PP-OCR papers; CLEval split/merge penalties exist, but per-detector merge counts were not extracted.
- The kernel table assumes rectangular labels and exact ground-truth shrink; it was not measured on PP-OCRv6 output.

## 3. Test-time augmentation: multi-scale, tiling and merging

### Takeaway
Multi-scale testing gives about 0.4 to 7 F-points, and the large gains appear on small-text datasets where a second scale enlarges text. Our enlarged pass already captures that effect. Tiling adds nothing unless a tile is magnified beyond the current scale, so the candidate worth testing is zooming into axis bands, not SAHI-style slicing of the full image.

### Cited Findings
**Multi-scale testing**
- R2CNN on ICDAR2015, with inclined NMS: single scale (720) F 75.34 at 0.45 s; two scales (720, 1200) F 82.54 at 2.25 s. That is +7.2 F-points for 5× the time — [R2CNN](https://arxiv.org/abs/1706.09579).
- IncepText on ICDAR2015: 960 gives F 0.853; [960, 1120] gives F 0.868 — [IncepText](https://arxiv.org/abs/1805.01167).
- FOTS on ICDAR 2017 MLT: single scale P 80.95 / R 57.51 / F 67.25; multi-scale P 81.86 / R 62.30 / F 70.75. Most of the gain is recall — [FOTS](https://arxiv.org/abs/1801.01671).
- A survey of arbitrary-shape detection found that multi-scale testing raised CRNet by only 0.4 (84.2 versus 83.8 at its own fixed size) and concluded that pure multi-scale testing brings "minimal improvements" while burdening speed — [Survey](https://arxiv.org/abs/2107.11800).

**Slicing (SAHI, generic object detection, not text)**
- Patches are 640 px on VisDrone and 400 px on xView, resized to width 800–1333, with NMS match threshold 0.5. Small objects there are under 1% of image width — [SAHI](https://arxiv.org/abs/2202.06934).
- Stated gains for inference-only slicing are +6.8, +5.1 and +5.3 AP (FCOS, VFNet, TOOD). Table 1 shows FCOS going from 25.8 to 31.0, which is +5.2, so the 6.8 figure does not match that table row. VFNet and TOOD match — [SAHI](https://arxiv.org/abs/2202.06934).
- Small-object AP50 on VisDrone with TOOD: full image 18.1; SAHI+FI 23.8; with slicing-aided fine-tuning 31.7. FCOS: 14.2; 19.8; 25.9 — [SAHI](https://arxiv.org/abs/2202.06934).
- 25% overlap adds up to 1.7 AP on VisDrone, and full-image inference adds up to 3.3 large-object AP. Objects cut at slice edges degrade detection, so sliced inference lowers large-object scores unless merged with a full-image pass — [SAHI](https://arxiv.org/abs/2202.06934).
- Compute grows linearly while memory stays fixed — [SAHI](https://arxiv.org/abs/2202.06934).

**Merging**
- WBF averages boxes rather than discarding them. Its test-time result (EfficientDetB7 plus mirror on COCO) is single model 0.521, NMS 0.5233, Soft-NMS 0.5210, NMW 0.5250, WBF 0.5262. Two-model ensemble: NMS 0.5269, WBF 0.5344 — [WBF](https://arxiv.org/abs/1910.13302).
- EAST's locality-aware NMS merges geometries row by row, because naive NMS is O(n²) over dense predictions — [EAST](https://arxiv.org/abs/1704.03155).
- R2CNN's inclined NMS adds about 1 F-point at single scale over axis-aligned NMS (74.41 to 75.34) — [R2CNN](https://arxiv.org/abs/1706.09579).

**CPU cost**
- CPU model-inference times (ms, standard / high-performance, Xeon Gold 6271C, 8 threads; pre- and post-processing excluded): PP-OCRv5_server_det 383.15 / 383.15; PP-OCRv5_mobile_det 57.77 / 28.15; PP-OCRv5_server_rec 31.21 / 31.21. PP-OCRv6 cells are blank — [text detection docs](https://www.paddleocr.ai/latest/en/version3.x/module_usage/text_detection.html); [OCR docs](https://www.paddleocr.ai/latest/en/version3.x/pipeline_usage/OCR.html).
- End-to-end seconds per image on Xeon 8350C — [PP-OCRv6 docs](https://www.paddleocr.ai/latest/en/version3.x/algorithm/PP-OCRv6/PP-OCRv6.html):

| Backend | v6_medium | v6_small | v6_tiny | v5_server |
|---|---|---|---|---|
| PaddlePaddle | 2.05 | 0.79 | 0.32 | 2.04 |
| OpenVINO | 1.40 | 0.59 | 0.20 | 7.30 |
| ONNX Runtime | 3.31 | 0.61 | 0.22 | 6.36 |

### Inferences
- Paddle does not cap the 1536 px read: `limit_type: min` never shrinks it, and `max_side_limit` is 4000. Full-image tiling at the same 3× would feed the same pixels at the same scale, add seams, and win nothing.
- SAHI's patches are magnified about 1.25× to 2.1× on VisDrone and 2× to 3.3× on xView, comparable to or below our 3×. Its baseline also resizes large images down to that width range, so part of its gain restores pixels that Paddle never discards here. The enlarged pass likely holds most of the same benefit.
- What could still add recall is band magnification: crop the x-label band and y-label column, and run detection at a higher factor. Bands of 20% of each dimension cover about 36% of the area (1 − 0.8²). At 4.5×, pixels per band pass are (4.5/3)² × 0.36 ≈ 0.81 of a 3× full pass; at 6× they are 1.44 of one. Assumes detection time scales with pixels. PP-OCRv6 evidence stops at 2.83×, so test {2×, 3×, 4.5×, 6×} on missed-tick charts.
- The 2× value may be enough for detection, since it clears `min_text_size` and yields about 18 px digits, while recognition may still want 3×. Separating the two scales could cut 5/9 of the pixels in the enlarged pass, if measured recall holds.
- Keep boxes from one scale per region rather than averaging. WBF's advantage is small on TTA (+0.003 mAP against NMS), and averaging a merged box with two split ones is wrong for our task. The project's rule that all-numeric finer splits win is a text-aware form of NMS and suits tick rows better.
- Use rotated IoU when merging diagonal passes, as with R2CNN's inclined NMS. Axis-aligned boxes of neighbouring 45° labels overlap heavily even when the text does not.
- If the wall-clock budget matters, OpenVINO is the one reported cheap win (2.05 s to 1.40 s for v6_medium). Check that it is available on this CPU, and note that the sample image size for those times is not given.

### Gaps
- I found no text-specific SAHI or slicing study, and no text detection study of WBF.
- No published result isolates horizontal-flip or rotation TTA for text detection.
- PP-OCRv6 detector-only CPU latency is not published. Per-pass timing should be measured here.

## 4. Text and image super-resolution for OCR

### Takeaway
Text SR has large recognition gains over bicubic on hard camera crops, but the evidence is on crops, not whole images, and all timing is on GPU. I found no evidence that SR improves detection, and with recognition already at 94.3% on correct crops the available gain is small. Use bicubic enlargement and skip learned SR unless a crop-level test proves otherwise.

### Cited Findings
**Scene-text SR (crops)**
- TextZoom uses 16×64 LR and 32×128 HR crops. It excludes text under 8 px, whose accuracy is too low to be useful, and finds accuracy does not obviously rise above 32 px height — [TextZoom/TSRN](https://arxiv.org/abs/2005.03341).
- Average recognition accuracy on TextZoom — [TextZoom](https://arxiv.org/abs/2005.03341); [TATT](https://arxiv.org/abs/2203.09388):

| Recogniser | Bicubic | TSRN | TATT | HR |
|---|---|---|---|---|
| ASTER | 47.2 | 58.3 | 63.6 | 86.6 |
| MORAN | 44.1 | 54.8 | 59.5 | 84.1 |
| CRNN | 26.8 | 41.4 | 52.6 | 72.4 |

- TextZoom Table 6 prints ASTER as +10.1%, while 58.3 − 47.2 is 11.1 — [TextZoom](https://arxiv.org/abs/2005.03341).
- Cost: TSRN adds 2.8M parameters and 0.72G FLOPs per 16×64 crop. With CRNN, FPS falls from 514.7 to 340.6 on a GTX 1080Ti at batch 50. TATT has 14.9M parameters and runs at 960 FPS, tested on GPU — [TextZoom](https://arxiv.org/abs/2005.03341); [TATT](https://arxiv.org/abs/2203.09388).
- Real-ESRGAN is a general restoration GAN trained on synthetic degradation. Its stated limitations include twisted lines from aliasing and unpleasant artefacts, and it reports nothing on text accuracy — [Real-ESRGAN](https://arxiv.org/abs/2107.10833).

**Document SR and OCR**
- Super-resolving 75 dpi Tamil documents gives about 4 dB PSNR and about 3% word-level OCR gain — [Language Independent Document SR](https://arxiv.org/abs/1701.08835).
- An ICPR 2018 method works on scans down to 75 dpi and reports improvement as high as 21.19%. One sample goes from 95.5% to 99.5% character accuracy with ABBYY. Its Table I baselines show Tesseract collapsing on low-resolution input — [IIIT 2018](https://cdn.iiit.ac.in/cdn/cvit.iiit.ac.in/images/ConferencePapers/2018/ocr_Ankit_Lat_ICPR_2018.pdf).
- An end-to-end recogniser with no SR step reports 99.7% character and 98.9% word accuracy at 60 dpi, and 99.9% / 99.4% at 75 dpi, across about 1000 pages. It says bicubic enlargement to 300 dpi works well down to about 150 dpi — [Ultra-low-resolution OCR](https://arxiv.org/abs/2105.04515).
- Neighbour-embedding SR cut Tesseract character error more than 6× against bicubic at 75 and 100 dpi, 6–10 pt **[snippet only]** — [SPIE 2012](https://journals.spiedigitallibrary.org/conference-proceedings-of-spie/8499/84991I/OCR-enhancement-through-neighbor-embedding-and-fast-approximate-nearest-neighbors/10.1117/12.928865.full).
- SR preprocessing took Tesseract 4 to 5.42% WER from 8.74% with none on historic Czech scans **[snippet only]** — [Masaryk 2021](https://nlp.fi.muni.cz/raslan/2021/paper4.pdf).

**Classical upscaling in charts**
- Poco & Heer crop word rectangles, scale them by 3, and then run Tesseract — [Poco & Heer](https://wecount.inclusivedesign.ca/uploads/reverse-engineering-visualizations.pdf). This matches our factor, although it is a design choice there and was not compared against alternatives.

### Inferences
- Applied to a whole chart, TSRN would cost about 117G FLOPs (0.72G × (512×326)/(64×16)), about 160× the per-crop cost. On CPU, text SR is only plausible per crop, which means after detection, so it cannot help find missed labels. Whole-image SR such as Real-ESRGAN is a poor fit for a pre-detection step.
- TextZoom's gains come from recovering real camera blur. Rendered chart text is sharp but undersampled, so those gains should not be assumed to transfer. TATT also needs a recogniser prior for each crop, so it doubles recognition work.
- A GAN or text-prior model can invent or swap digits (`3` to `8`). For a numeric axis this is a silent scale error, which the project has already ranked worse than abstaining. Rule out GAN-based SR for values.
- 9 px digits are about 10 pt at 90 dpi by my estimate (digit height about 0.7 em). That sits in the range where end-to-end low-resolution recognition worked best, which suggests fine-tuning a recogniser would beat adding SR, if recognition becomes the limit.
- Given 94.3% on correct crops, and earlier notes that many errors are multi-line crops or truth typos, the SR upside is under 5.7 points of recognition on detected text. It does nothing for labels the detector never finds.
- Cheap classical test: compare `INTER_CUBIC`, Lanczos, and Lanczos plus unsharp mask for enlargement. No source addresses these for detection, so treat this as a 1-hour measurement, not a claim.

### Gaps
- No source measures SR's effect on text detection recall, on any detector.
- No CPU latency was found for TSRN, TATT or Real-ESRGAN.
- No source tests SR on rendered or synthetic chart text, or compares bicubic with Lanczos for OCR on such text.
- Search evidence for PARSeq-era recognisers with SR was not found.

## 5. Text-orientation handling

### Takeaway
The weak point in our stack appears to be crop orientation more than finding rotated text. 45° is the worst case in published rotation curves, and rotation augmentation gives the largest gains. The current passes are the right design; estimating the actual label angle is the most likely refinement.

### Cited Findings
- Paddle's crop rule: when crop `h / w >= 1.5`, it applies `np.rot90` once, which is a single direction — [local crop_image_regions.py](file:///home/alexis/Desktop/work/Sci-Fi-Parser/.venv/lib/python3.13/site-packages/paddlex/inference/pipelines/components/common/crop_image_regions.py).
- `use_doc_orientation_classify` covers 0, 90, 180, 270 degrees for the whole page, and `use_textline_orientation` covers only 0 and 180 degrees per line — [OCR docs](https://www.paddleocr.ai/latest/en/version3.x/pipeline_usage/OCR.html).
- PP-OCRv6 detection scores Rot. Hmean 93.8 against 80.0 for PP-OCRv5_server on an in-house category — [PP-OCRv6 docs](https://www.paddleocr.ai/latest/en/version3.x/algorithm/PP-OCRv6/PP-OCRv6.html).
- Rotated ICDAR 2013 tests 15° to 90°. Mask TextSpotter v2's detection falls sharply at 30°, 45° and 60°, and the largest gap with v3 is at 45°: +26.8 precision, +18.0 recall, +22.0 F. Results at 0° and 90° match, since boxes are axis-aligned there — [Mask TextSpotter v3](https://arxiv.org/abs/2007.09482).
- In the same paper, end-to-end recognition at 45° gains +22.1, +21.0 and +21.9 — [Mask TextSpotter v3](https://arxiv.org/abs/2007.09482).
- Rotation augmentation in DPText-DETR's baseline raises F from 70.02 to 83.99 on Rot.Total-Text and from 77.63 to 84.28 on Inverse-Text, with Total-Text about unchanged, 83.90 to 84.98 — [DPText-DETR](https://arxiv.org/abs/2207.04491).
- Chart precedent: Poco & Heer run Tesseract at 0°, 90° and −90° and keep the string with the highest confidence — [Poco & Heer](https://wecount.inclusivedesign.ca/uploads/reverse-engineering-visualizations.pdf).

### Inferences
- The single-direction `rot90` is the likely code-level cause of the upside-down rising labels noted in project memory, since `np.rot90` turns counter-clockwise and rising text needs the opposite turn. This supports keeping the −90° pass.
- Short 45° labels produce near-square quads, so `minAreaRect` start-point ordering is unstable and the 1.5 rule does not fire. Rotating the whole image avoids this, and the detector's Rot. score alone does not.
- Because all labels on an axis share an angle, a single estimated angle (from long-side angles of band polygons, or a projection profile on the ink) could replace the fixed −45° pass. Fixed −45° leaves up to 15° of residual on 30° or 60° labels, and published curves show loss is not limited to exactly 45°.
- Selecting by recogniser confidence across rotations is reasonable, but confidence-gated picking must be guarded for digits: `6`/`9` and `1`/`l` read plausibly when flipped. Keep the existing tall-box trigger so that short numbers are never rotated. Earlier measurements showed global line orientation flipping them.
- If fine-tuning happens, include rotated charts: DPText-DETR's augmentation result suggests much of the gain needs no special model.

### Gaps
- No source measures recognition accuracy by residual skew for PP-OCR recognisers, so the tolerance of `PP-OCRv6_medium_rec` to 5°–15° error needs measuring.
- No source covers 45° short numeric labels; published rotation tests use natural-scene words.
- The cause of near-square quad instability is my reading of minimum-area rectangles and is untested on real output.

## 6. Classical non-deep detectors for clean rendered text

### Takeaway
On natural scenes MSER and SWT were overtaken long ago, and their figures say little about clean rendered charts. In charts a connected-component pipeline with a text-pixel filter was documented to beat a commercial OCR. For us, components are most useful as a targeted, cheap recall step inside known label bands, feeding crops directly to the recogniser.

### Cited Findings
- SWT measures stroke width per pixel and groups components with similar widths. On ICDAR 2003 it reports precision 0.73, recall 0.60, f 0.66 at 0.94 s; on a second dataset 0.54 / 0.42 / 0.47 — [Epshtein et al. 2010](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/201020CVPR20TextDetection.pdf).
- MSER with pruning reports R 68.26 / P 86.29 / f 76.22 on ICDAR 2011, at about 0.43 s per image, ahead of the listed competitors (next best f 71.8) — [Yin et al.](https://arxiv.org/abs/1301.2628).
- USTB_TexStar is reported as top for ICDAR 2013 born-digital localisation, at R 82.38 / P 93.83 / H 87.74. **Unverified**: this comes from a thesis quoted in search output, and the official report could not be downloaded — [Karatzas et al. report](https://www.m.cs.osakafu-u.ac.jp/publication_data/1352/icdar_competition_report.pdf).
- Poco & Heer's chart pipeline — [Poco & Heer](https://wecount.inclusivedesign.ca/uploads/reverse-engineering-visualizations.pdf):
  - Resize to fit 1200 × 1200, then Otsu binarisation.
  - A CNN text-pixel heatmap (256 × 256 in, 64 × 64 out) with flood fill, recovering pixels lost to the low heatmap resolution.
  - Bottom-up candidate characters filtered by aspect ratio in [1/15, 15] and by area.
  - MST-based grouping into words, using same-colour assumptions.
  - F1 88 / 86 / 80 against Microsoft OCR 44 / 68 / 61, with box padding of 3 px chosen at the F1 peak.
  - Shrinking or growing Quartz truth boxes by 2 px alone gives F1 of 82% and 85%, so the metric is sensitive to tight boxes.
- Prior to that, Microsoft OCR had F1 of 60.3% on academic figures — [Poco & Heer, citing Siegel et al.](https://wecount.inclusivedesign.ca/uploads/reverse-engineering-visualizations.pdf).

### Inferences
- Reasons classical methods should fit charts better than their scene scores suggest: uniform text colour, flat background, high contrast and no perspective. They are not clean wins, though: 9 px text is antialiased with 1–2 px strokes, so SWT's edge-based stroke pairing is likely unreliable at native scale. Connected components or MSER on the grey image should be more robust, and tick marks and gridlines must be removed first, which `ticks.py` already enables.
- Suggested use: for slots predicted from the Y grid or from bar centres, threshold the local crop, take the components, pad by about 3 px, enlarge, and call recognition only. By Paddle's published CPU figures, one recognition is about 31 ms against 383 ms for server-class detection (v5 numbers; v6 unpublished). This is cheap enough to run on every missed slot, and it aims at the remaining "lone missed ticks" bucket (about 20 dev charts). It extends the existing ink-checked tick inference: that step gives position with confidence 0, and this one would add text.
- Components also help separation: vertical ink projection in the band provides gap evidence independent of Paddle's map, complementing the even-pitch rule. This is a measurement task, given earlier results where a gap threshold alone over-split word spaces.
- A digit-only recogniser constraint for these crops would reduce confusions, since the slot's type is known (value axis). No source tests this; it is a suggestion.
- Do not treat full-image classical detection as a replacement for DB. Benetech real charts include legends, markers and JPEG noise, which is why Poco & Heer needed a learned text-pixel filter first.

### Gaps
- I could not access the ICDAR 2013 report to confirm born-digital figures. MSER/SWT tick-label results on charts were not found.
- Poco & Heer's scores are for all chart text, not tick labels, and their corpus resolution differs from Benetech's 512 px width. No paper states digit-level recall.
- CPU runtime of classical methods at chart size was not found in a recent source (the SWT and MSER timings are from older hardware).
