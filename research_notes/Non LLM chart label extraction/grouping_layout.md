# Text grouping and layout analysis for chart labels without an LLM or VLM

Provenance tags. Untagged findings come from the text of the cited paper or page, read directly or via targeted extraction. **[summary only]** means only an abstract or search-engine summary was read, and the original was unreachable. **[local]** means measured on this repository's Benetech annotations on 2026-10-31. Project facts come from the [project notes](/home/alexis/.claude/projects/-home-alexis-Desktop-work-Sci-Fi-Parser/memory/axis-recognition-findings.md).

Could not be read, so no figures from them are claimed: the ICDAR 2019 and ICPR 2020 competition papers and the Davila Chart Mining survey (par.nsf.gov timed out), Shafait et al. 2006 and 2008 (DFKI returned 403), O'Gorman 1993, Kise's Voronoi paper, Wong/Casey/Wahl 1982, and the Kaggle winners' own write-ups.

## Classic layout and reading-order methods: which suit sparse text like chart labels?

### Takeaway
No published evaluation of these methods on chart labels was found, and every benchmark below is on full text pages. X-Y cut run on OCR boxes is the only one that carries over cheaply, and only for zoning. Breuel's "text lines may not cross obstacles" is the most useful idea to borrow. Docstrum, Voronoi and RLSA all rest on page-wide spacing statistics that a chart with about 20 text elements cannot supply.

### Cited Findings
- **Tuned comparison on pages.** On 978 UW-III images with automatic parameter tuning, Voronoi, Docstrum and Caere were not significantly different from each other, were significantly better than ScanSoft, which was significantly better than X-Y cut — [Mao & Kanungo, TPAMI 2001](https://lhncbc.nlm.nih.gov/system/files/pub2001008.pdf).
- **Six-way comparison.** X-Y cut, smearing, whitespace analysis, constrained text-line finding, Docstrum and Voronoi: no single winner, with constrained text-line finding, Docstrum and Voronoi on top — [Shafait, Keysers & Breuel 2006](https://dfki.de/web/forschung/projekte-publikationen/publikation/2013) **[summary only]**.
- **X-Y cut trade-offs.** Cutting thresholds set too high under-segment and too low over-segment, and they "need to be tuned for the target dataset". It runs in under 200 ms per page. The authors argue its poor ranking is partly due to border noise. Its advantage is that non-experts can understand and tune it — [Shafait & Breuel, border-noise paper](https://www-live.dfki.de/fileadmin/user_upload/import/5012_Shafait-xycut-PAMI.pdf).
- **X-Y cut on boxes.** Recursive X-Y cut can project connected-component bounding boxes instead of pixels, on the order of a second per 300 dpi letter page on a 1995 Sparc-10 workstation — [Ha, Haralick & Phillips, ICDAR 1995](https://www.haralick.org/conferences/71280952.pdf). OCR word boxes could be used in the same way (inference).
- **Docstrum mechanics.** Takes k nearest neighbours of connected components (k=5 suggested) and reads between-character, between-word and between-line spacing from peaks in a distance histogram. Lines are then linked within tolerances of those peaks, and blocks are merged within a tolerance of line spacing — [Wikipedia summary of O'Gorman 1993](https://en.wikipedia.org/wiki/Document_layout_analysis). The original paper was not read.
- **Breuel's constrained line finding.** Takes character boxes plus regions known to be free of text lines, and finds globally optimal maximum-likelihood text lines under a Gaussian error model, subject to no line crossing an obstacle. This avoids the circular dependency of needing lines to find column separators — [Breuel, Two Geometric Algorithms](https://static.aminer.org/pdf/PDF/000/140/219/two_geometric_algorithms_for_layout_analysis.pdf).
- **RLSA.** Thresholds follow inter-line and inter-character spacing — [USPTO 5848184](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/5848184) **[summary only]**. No single threshold fits all documents — [Ferilli et al.](https://www.slideshare.net/slideshow/a-run-length-smoothingbased-algorithm-for-nonmanhattan-document-segmentation/13012308) **[summary only]**.
- **Chart text density.** Real chart sets average 13.8 to 25.3 text elements per chart — [Kim et al. 2024, Table 1](https://arxiv.org/pdf/2402.14579). Benetech averages 17.6 on real charts and 22.5 on synthetic **[local]**.
- **Out-of-the-box OCR layout fails on charts.** Text-block detection IoU was 0.3035 for Tesseract and 0.6022 for PaddleOCR v3, because the target is coherent text blocks and these engines do not produce them. Retraining reached 0.8890 (RoI Transformer, Swin-Tiny) — [CHART-Info 2024](https://cdn.iiit.ac.in/cdn/cvit.iiit.ac.in/images/ConferencePapers/2024/chart_info.pdf).
- **Connected components alone.** Poco & Heer found the assumption that geometric relations among connected components are enough to suppress false positives "to be faulty" on multi-source charts, and they used a CNN to remove non-text pixels first — [Poco & Heer 2017](https://idl.uw.edu/papers/reverse-engineering-vis).
- **Reading order on pages.** XY-Cut++ reports 98.8 BLEU on its own DocBench-100 set and up to 24% over baselines — [Liu et al. 2025](https://arxiv.org/pdf/2504.10258). This is block ordering on document pages, not grouping of sparse labels.

### Inferences
- Page rankings should not be read across to charts. Docstrum and Voronoi win where histograms are full of repeated character gaps. A chart's roughly 20 elements give a thin distance histogram with competing modes, such as label pitch, wrap gap and title gap.
- X-Y cut on word boxes is reasonable for coarse zones (title band, value column, label band) but not for splitting a row, because evenly spaced labels often have word-sized gaps. Project data agrees: gaps of 0.35 to 0.59 heights in tight rows defeated fixed thresholds.
- Breuel's obstacle constraint maps directly onto merged labels. Use slot boundaries between bars, ticks or gridlines as obstacles a label may not cross.
- A per-chart spacing estimate is only stable if drawn from multiple cues. The project's pitch rule, which needs at least 6 pieces, already shows this limit.

### Gaps
- No study of Docstrum, Voronoi, RLSA or X-Y cut on chart images was found.
- Kise's Voronoi assumptions could not be checked at source.
- No source gives word-versus-label gap distributions on charts. This can be measured locally from the per-label polygons.

## Learned grouping: GNNs, affinity models, layout detectors. Are any light enough for CPU?

### Takeaway
Yes. Google's box-only GCNs are about 100 to 200 KB, take only box geometry, and include a line-splitting step that matches the merged-label problem. Unified Detector and PP-DocLayout solve different problems. None of these papers reports CPU latency for the GCNs, and none tests chart labels.

### Cited Findings
- **Post-OCR 2-step GCN.** Two models, each about 100 KB against about 200 MB for a ResNet-101 F-RCNN-Q. Line splitting classifies each word node as "line start" or "line end". Line clustering classifies edges as "should cluster". Input is box coordinates on a β-skeleton graph, with no image or text. Because justified text stretches word gaps, horizontal spacing "is not a reliable signal" for splitting, and alignment signals passed along graph edges did that work — [Wang, Fujii & Popat, WACV 2022](https://arxiv.org/pdf/2101.12741v5).
- **Graph choice.** A β-skeleton with β=1 has O(n) edges and is one connected component. Visibility graphs can reach O(n²) edges, and kNN graphs can form dense isolated components. Liu et al. add 2-hop edges because the plain graph can miss within-line links when word spacing is high and line spacing low — [Wang et al.](https://arxiv.org/pdf/2101.12741v5); [Liu et al.](https://arxiv.org/pdf/2203.09638).
- **Results against rules.** On PubLayNet, F1var was 0.959 for the GCNs, 0.364 for a production heuristic and 0.945 for F-RCNN-Q. On real images, F1@0.5 was 0.671 for GCNs, 0.602 for the heuristic and 0.607 for F-RCNN-Q, against an upper bound of 0.960 — [Wang et al.](https://arxiv.org/pdf/2101.12741v5).
- **Unified GCN.** One model under 200 KB: 5 message-passing steps with (64, 32) layers and three binary heads (`box_left`, `box_above`, `box_below`). F1var 0.912 against 0.959 for 2-step; real-image F1@0.5 0.659 against 0.671. Its known failure is a title block where only font size or style marks the boundary, and the 2-step model did better there because it had inputs like total line length — [Liu et al., DAS 2022](https://arxiv.org/pdf/2203.09638).
- **Bounding-box GCN limits.** Tables are over-clustered ("will need extra handling"), and image-free inputs miss grid lines and checkboxes — [Wang et al.](https://arxiv.org/pdf/2101.12741v5); [Liu et al.](https://arxiv.org/pdf/2203.09638).
- **Does image input help?** A reading-order GCN of 267K parameters (144K of them MobileNetV3-Small) scored paragraph-clustering F1 0.902 with its image signals and 0.891 in the variant without them — [Reading Order by Sparse Graph Segmentation](https://arxiv.org/pdf/2305.02577).
- **Unified Detector.** A MaX-DeepLab model that produces text masks plus an N×N affinity matrix, clustered by union-find at threshold 0.5. Layout PQ on HierText was 53.60, against 52.52 for MaX-DeepLab-Cluster, 51.67 for Mask-RCNN-Cluster and 50.10 for GCN post-processing on the same detections. Input was 1024×1024. A line-based model beat a word-based one, 53.60 to 34.38 — [Long et al., CVPR 2022](https://arxiv.org/pdf/2203.15143). No runtime or parameter count was found in the text.
- **Paragraph2Graph.** 19.95M parameters with a CNN backbone; PubLayNet mAP 0.954 (text) and 0.913 (title) at a 77 MB model size — [Paragraph2Graph](https://arxiv.org/pdf/2304.11810).
- **PP-DocLayout.** S: 70.9% mAP@0.5, 1.21M parameters, 14.49 ms on an 8-thread Xeon. M: 75.2%, 5.65M, 59.82 ms. L: 90.4%, 30.94M, 759.76 ms — [PP-DocLayout paper](https://arxiv.org/pdf/2503.17213). The docs list 18.53 ms for S on CPU in Normal Mode, model inference only — [PaddleOCR docs](https://www.paddleocr.ai/latest/en/version3.x/module_usage/layout_detection.html) **[summary only]**. It detects page-level regions, and its chart class is a single region.
- **Pairwise boosted grouping exists in industry.** Gradient-boosted trees have been used to predict merges of hypothetical lines of digital ink — [USPTO 11631263](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/11631263) **[summary only]**. No peer-reviewed comparison with GCNs was found.

### Inferences
- **Recommended candidate:** a word-pair classifier on a sparse graph over Paddle word boxes, with positives derived by assigning each word to a truth polygon. Start with gradient-boosted trees, because 450 charts is far below Wang's 25K annotated images. Move to a Liu-sized GCN only if pair features cannot carry alignment across a row.
- Suggested edge features: gap and overlap normalised by text height, height ratio, top and centre alignment, orientation, numeric flags, colour difference, row pitch spread, and whether a slot boundary lies between the two boxes.
- Splitting and joining become one task: a merged token is a false positive edge between its word pieces, and a wrap is a missing vertical edge. Merged tokens need a sub-token proposal step first, such as `return_word_box` pieces or pixel gaps.
- Axis title versus last wrapped line is the likely hard case, and it matches the title failure in Liu et al. Expect box-only inputs to be insufficient here, so add height, colour and row-context features.
- Tables are the closest document analogue to label rows, and box-only GCNs fail on them. Do not assume page results transfer.
- Unified Detector, MaX-DeepLab and Paragraph2Graph do not fit: they are heavy, and on HierText a GCN on the same detections was only 3.5 PQ behind. PP-DocLayout does not address this task, because the problem is inside one chart region.
- **Run this first.** Grouping cannot recover words OCR never produced. Assign real Paddle words to truth polygons and score the result ("perfect grouping on real OCR"). The gap between that score and the current one bounds what any grouper can win, and the remainder belongs to detection. Project results give 76.8% held-out against 95.1% with perfect text, but they do not split that gap. The 37 charts with empty labels suggest that detection owns a sizeable part.

### Gaps
- No CPU latency is published for these GCNs. Small size suggests they are cheap on about 20-node graphs, but this is unmeasured.
- No text-line GNN evaluated on chart text was found.
- No published comparison of GBDT edges against small GNNs for text grouping was found.

## Scene structure as anchors: bars, ticks, gridlines, and tick-mark detection

### Takeaway
Tick detection and tick-to-label association are well studied, but using bars or ticks to segment text is not: no paper was found that uses them to split merged labels or reject foreign fragments. The strongest evidence says anchors must be optional, because visible ticks are often absent or misleading.

### Cited Findings
- **Tick marks are unreliable.** "In many cases the tick marks are not visible or do not correspond to positions that should be associated with tick labels." The CHART-Info baselines therefore skip tick detection. They detect a 10×10 axes-corner object, take the shared coordinate from it, and take the other coordinate from the label centre, or the top-most polygon point for rotated labels. Best F1 is 85.31% with detected roles; failures come from a missed corner box, propagated role errors and wrong-axis labels — [CHART-Info 2024](https://cdn.iiit.ac.in/cdn/cvit.iiit.ac.in/images/ConferencePapers/2024/chart_info.pdf).
- **Axis-analysis leaderboards.** ICPR 2020: DeepBlueAI 95.69% on real PMC, 99.90% on synthetic — [2020 leaderboard](https://chartinfo.github.io/leaderboards_2020.html). ICPR 2022: IIIT CVIT 0.910 and UB-ChartAnalysis 0.904 — [2022 leaderboard](https://chartinfo.github.io/leaderboards_2022.html). Methods for these entries were not read.
- **Learned tick matching.** Liu et al. match {y-tick label, y-tick mark} and {legend sample, legend label} with a pair model, and report that using object position "works much better than feature map vectors". Tick-mark AP varied strongly: X-tick line 89.4 on simulated, 0.0 on FigureQA, 58.2 on 10-per-model human-annotated charts — [Single DNN extraction](https://arxiv.org/pdf/1906.11906).
- **Robust geometry.** Scatteract clusters projected tick boxes with 1-D DBSCAN and fits RANSAC. RANSAC gave 89.2% plot success, against 83.8% for Theil-Sen, 82.8% for LAD and 70.7% for a 2-tick fit, at 3.5 s per plot — [Cliche et al. 2017](https://arxiv.org/pdf/1704.06687).
- **Tick marks with fallback.** Kato et al. use detected tick marks when present and fall back to text-box centroids otherwise, with RANSAC for scale — [Kato et al., WACV 2022](https://openaccess.thecvf.com/content/WACV2022/html/Kato_Parsing_Line_Chart_Images_Using_Linear_Programming_WACV_2022_paper.html).
- **Sweep-line assignment.** ChartParser takes the sweep line crossing the most text boxes as the tick row, and the same below it for the axis label. It merges legend boxes under 10 px apart. Reported accuracy was 89% for x ticks, 84% for y ticks and 98% for x-axis label — [ChartParser](https://arxiv.org/pdf/2211.08863).
- **Point-based proposal.** A point-proposal network predicts bar and tick points with an alignment loss. It explicitly does not include text alignment; it proposes aligning those points with detected text afterwards, which it expects to help grouped bars and broken axes. This is a proposal rather than a result — [Point-based chart value detection](https://arxiv.org/pdf/2308.11788).
- **Heavier element detection.** CACHED defines 18 chart element classes including x and y tick marks and notes that x-tick labels are always beside x-tick marks — [Yan et al. 2023](https://arxiv.org/pdf/2305.04151). It uses Cascade R-CNN with Swin, so it is not a light option.
- **Kaggle.** The 8th-place Benetech team detected ticks and points together; no detail is given — [Japanese solution summary](https://zenn.dev/yume_neko/articles/f31c3118e926ce).
- **Project results.** The tick and gridline shift took scale-within-1% to 90.4% held-out, so tick anchors do work here. Bar edge detection found no bars on the failing horizontal bar charts. Grid inference of missed x labels gained 1 dev chart and lost 1 held-out, and was removed.

### Inferences
- The intended use, "bar centres as label slots", has no direct literature support. It is plausible but unproven, so treat it as a hypothesis and test on held-out.
- Feed slots to the classifier as soft features, such as "slot boundary between these words", the distance to the nearest slot centre and a slot-confidence value, not as rules. Hard gating would fail exactly where bar detection fails.
- Use a cascade like Kato's: bars or ticks if confident, then text-derived grid, then neither. A Breuel-style obstacle fits as the strongest level.
- Benetech annotations carry tick points under `axes`, so a tick or slot predictor can be trained and its error measured on real charts.

### Gaps
- No paper was found on assigning or segmenting category labels by bar position.
- CPU-only tick-mark detector accuracy on real charts was not found. CHART-Info 2024 reports no tick-mark detection baseline.
- Competition method descriptions for axis analysis were not reachable.

## Gestalt grouping, periodicity and projection profiles for evenly spaced labels

### Takeaway
Chart text work uses Gestalt cues implicitly through proximity and alignment rules, but no named Gestalt method for chart text was found. The nearest formal work is on GUI grouping. The one direct hint on merged x labels is Poco & Heer's untested suggestion to find repetition in long boxes, which the project's even-spacing rule already implements.

### Cited Findings
- **Merged tick labels are a known failure.** "Incorrectly merged labels due to tight spacing occur in the QTZ and ACA corpora, notably with x-axis labels." The proposed but unimplemented fix is to process unusually long boxes, "detect any repetitive patterns, and separate the labels accordingly" — [Poco & Heer 2017](https://idl.uw.edu/papers/reverse-engineering-vis).
- **Their grouping rules.** Characters: an MST over box centres, dropping edges longer than twice font height, keeping aligned boxes, and checking colour. Words: merge when orientation matches, the gap is below min(wᵢ, wⱼ) and overlap exceeds min(wᵢ, wⱼ)/2. Text F1 on boxes was 80% or better — [Poco & Heer 2017](https://idl.uw.edu/papers/reverse-engineering-vis).
- **Gravity grouping.** Text components group when G = C₁C₂/r² exceeds a threshold, which handles all orientations and combines size and distance — [Huang, Tan & Leow, ICDAR 2005](https://www.comp.nus.edu.sg/~leowwk/papers/icdar2005.pdf).
- **Formal Gestalt pipeline.** Xie et al. apply connectedness, similarity, proximity and continuity in turn, using pixels and no training. F1 was 0.593 on 1,091 app GUIs with detected widgets, 0.672 with perfect widgets and 0.783 on 20 design prototypes. A heuristic baseline scored 0.092 to 0.232 — [Xie et al., FSE 2022](https://arxiv.org/pdf/2206.10352). This shows better grouping still tops out well below perfect, and that thresholds remain empirical even here.
- **Project measurement.** At least 6 pieces with pitch spread ≤0.055 separated every real row from phrases on dev, while 4 pieces and 0.1 split ordinary phrases and cost 11 charts.
- **Projection profiles.** Ha et al. define horizontal and vertical box projection profiles — [Ha et al.](https://www.haralick.org/conferences/71280952.pdf). They can use boxes rather than pixels, which helps here because at 512×326 labels may touch (inference).

### Inferences
- Treat periodicity as a row-level feature (pitch spread, candidate period, residual from best-fit grid), not as a gate. The project's threshold sensitivity (6 pieces against 4) is the usual sign of a rule that should be a learned feature.
- For short rows, borrow period from a stronger source: the ticks, bar pitch or the other axis's grid. Only row-internal evidence fails with fewer than 6 pieces.
- Colour and height similarity are cheap and missing from most box-only models. Poco's LAB check is a simple source of a similarity cue between axis title and label.

### Gaps
- No paper was found using autocorrelation or FFT to separate chart labels.
- No study quantifies Gestalt cue weights for chart text.
- GUI results may not transfer, as they measure widget blocks rather than text fragments.

## Text role classification with small models

### Takeaway
Small geometric models are a strong fit for separating tick labels from axis titles and chart titles. An SVM on 14 box features reached 98% average F1 on a corpus of 332 charts, and the 2019 competition winner was gradient-boosted trees on 20 features. Two limits apply: these scores assume perfect boxes, and accuracy falls sharply across chart populations.

### Cited Findings
- **Geometry-only SVM.** 14-dimensional features: position, aspect ratio, angle and quadrant; position within the global text container; vertical and horizontal alignment scores and spans. RBF SVM with γ=0.1 and C=100, plus alignment-based post-rules. 5-fold CV on **ground-truth boxes** gave average F1 of 100% on 4,318 Vega charts, 100% on 475 Quartz charts and 98% on 332 academic charts — [Poco & Heer 2017](https://idl.uw.edu/papers/reverse-engineering-vis).
- **What small data costs.** On that 6,558-box academic corpus: x and y tick labels 100%, axis titles 97%, legend labels 97%, title 93% (50 boxes), text-label 79% (147 boxes), legend-title 0% (2 boxes) — same source. Scores are within-corpus; no cross-corpus test was reported.
- **GBDT precedent.** The top ICDAR 2019 entry, ABC, used gradient-boosted trees on 20 heuristic features, including aspect ratio, position, count of aligned boxes, numeric text, orientation and position relative to the axis line or legend. ICPR 2020 and 2022 winners were neural — [Kim et al. 2024](https://arxiv.org/pdf/2402.14579). ABC's score could not be verified.
- **LightGBM secondhand figure.** Random forest and LightGBM on positional features reached 77% accuracy, as cited by [ChartEye](https://arxiv.org/pdf/2408.16123). The dataset and setup are unverified, and it uses a broader role set.
- **Leaderboard ceiling.** Task 3 macro F1 was 85.85% on real and 100.00% on synthetic in 2020 — [2020 leaderboard](https://chartinfo.github.io/leaderboards_2020.html) — and 82.1% in 2022 — [2022 leaderboard](https://chartinfo.github.io/leaderboards_2022.html). LayoutLMv3 (133M parameters) reached 82.87 — [Kim et al.](https://arxiv.org/pdf/2402.14579). These assume ground-truth text boxes.
- **Common classes are easy; rare classes set the macro.** With 8,343 training charts, tick label F1 was 98.5 to 99.4 and axis title 96.7 to 98.7 across detector baselines, against mark label 51.9 to 69.4 and tick grouping 54.4 to 74.9 — [CHART-Info 2024](https://cdn.iiit.ac.in/cdn/cvit.iiit.ac.in/images/ConferencePapers/2024/chart_info.pdf). Tick labels make up about 70% of text regions — same source.
- **Domain shift.** LayoutLMv3 trained on ICPR22 alone scored macro/micro F1 of 66.61/79.67 on CHIME-R, 17.19/38.27 on DeGruyter and 51.91/63.20 on EconBiz. Adding about 80 charts per target domain plus augmentation gave 95.60/97.62, 44.44/58.37 and 66.40/78.60. The second set uses a 30% test split rather than the full set, so the pairs are not strictly comparable — [Kim et al.](https://arxiv.org/pdf/2402.14579).
- **Heuristics.** Kim et al. describe heuristic approaches as not robust across chart types and hard to maintain — same source.
- **Task scope here.** Benetech role labels are tick_label, axis_title, chart_title, other and very rare tick_grouping; legend_label appears once in 60,578 charts **[local]**. Legends cannot be trained from this data.

### Inferences
- About 450 real charts looks sufficient for tick label against axis title or title, given Poco's 332-chart result. It does not look sufficient for rare roles, or for a reliable measure of `other`.
- Run role scoring on real OCR output, not truth boxes. Literature numbers are upper bounds, so per-class F1 on predicted tokens is the fair comparison.
- Order matters. Roles need coherent text blocks, and grouping needs roles. Consider a two-pass cascade: rough roles on raw tokens, group, then refine roles using grouped-block features. Task 3's dependency on Tasks 1 and 2 in CHART-Info reflects the same ordering.
- A held-out gap can come from population rather than model size. Validate with group k-fold by chart, and report by chart type, because over-fitting and shift look alike in a single split.

### Gaps
- ICDAR 2019 per-team scores could not be retrieved. The 2019 leaderboard URL returned 404.
- No GBDT or small-GNN role classifier was found evaluated on real OCR output rather than truth boxes.
- No learning curve (accuracy against number of real charts) was found for role classification.

## Synthetic chart training data: reported sim-to-real transfer

### Takeaway
Image-based models transfer badly from synthetic to real charts, while geometry-only models transfer far better on documents. No chart-specific result for geometry-only models was found. Benetech's synthetic set under-represents the exact failure of interest, so use it for pre-training at most, fine-tune on real data, and validate only on real charts.

### Cited Findings
- **Charts, general.** "Systems trained only on synthetic charts performed very poorly on real charts," which is why later competitions moved to real data — [CHART-Info 2024](https://cdn.iiit.ac.in/cdn/cvit.iiit.ac.in/images/ConferencePapers/2024/chart_info.pdf). Using a single tool to make a large synthetic set "does little to capture the diversity of charts in the wild" — same source.
- **Near-perfect synthetic scores signal low variance.** ICPR 2020 synthetic results near 100% indicate "the limited variance of the data" — [CACHED](https://arxiv.org/pdf/2305.04151).
- **Quantified drop, image model.** Bar object detection trained on simulated charts: mAP 92.6% simulated, 84.5% FigureQA, 59.7% on human-annotated charts. X-tick label AP 91.0 to 48.1, title 100.0 to 47.5. The annotated set has only 10 charts per model — [Liu et al. 2019](https://arxiv.org/pdf/1906.11906).
- **Moderate drop.** Scatteract, trained on 25,000 procedural plots: 89% success on 600 synthetic test plots, 78% (39/50, visual inspection) on web plots — [Cliche et al. 2017](https://arxiv.org/pdf/1704.06687).
- **Competition gap is not pure transfer.** 2020 role scores of 100.00% against 85.85% compare separately trained tracks on different data — [2020 leaderboard](https://chartinfo.github.io/leaderboards_2020.html). Treat that as a difficulty gap.
- **Geometry transfers, pixels do not (documents).** Trained only on augmented web synthetic data, the box-only GCNs scored F1 0.614 on real images, against 0.671 when trained on real annotations. The same synthetic training gave F-RCNN-Q 0.030, "does not work at all". Combining synthetic with annotated data gave 0.671, so synthetic data added nothing once 25K real images were present — [Wang et al.](https://arxiv.org/pdf/2101.12741v5). Pure-box input "makes the model generalize better across domains" — [Liu et al.](https://arxiv.org/pdf/2203.09638).
- **Style variety was the key.** Wang et al. randomised page styles and rotations, and the GCN score barely moved under augmentation (0.830 to 0.827) while F-RCNN-Q fell from 0.722 to 0.547 — [Wang et al.](https://arxiv.org/pdf/2101.12741v5).
- **Benetech competition practice.** About 60,000 images, about 1,000 real. First place trained on all data, then 1 to 2 more rounds mainly on extracted vertical bar and line charts; second upsampled extracted data; fourth drew fixed-ratio subsets each epoch. Top teams added synthetic features missing from the provided set, such as legends inside the plot — [Japanese solution summary](https://zenn.dev/yume_neko/articles/f31c3118e926ce) (secondary source, end-to-end models). Top scores were 0.88 public and 0.72 private — [Benetech](https://benetech.org/unlocking-stem-learning-using-ai-to-make-graphs-more-accessible/).
- **Benetech mismatch [local].** 59,460 generated and 1,118 extracted charts.
  - Wrapped-label proxy: an upright, axis-aligned tick label at least 1.6× the chart's median upright tick height, in charts with 3 or more such labels. Charts with at least one: 465 generated (0.78%) against 74 extracted (6.6%), about 8.5× rarer. Labels: 0.075% against 0.96%, about 13× rarer. Charts with at least two: 0.36% against 4.3%.
  - Chart-title elements per chart: 0.999 generated, 0.421 extracted. Axis-title elements per chart: 2.00 against 1.13.
  - Horizontal bars: 0 generated, 73 extracted. Types otherwise differ too, including 5,131 generated dot charts and no real ones.
  - The proxy misses rotated wraps and depends on chart median, so it is only a rate estimate.

### Inferences
- Synthetic data should help most for a box-geometry grouper, and little for image models. Its value comes from volume of box configurations, not realism.
- Do not rely on natural synthetic examples for wraps. At 0.075% of labels, the positives are too few and possibly a different kind. Generate them instead, by box-level augmentation: merge neighbouring words into one token, split lines, jitter boxes, drop words, and scale to Paddle's error patterns. It needs no rendering, and real OCR error patterns can be sampled from the dev set.
- Drop or down-weight features that encode synthetic priors, such as a count of titles. A role model will learn "there is always one title and two axis titles", which fits generated charts but not real ones (0.42 title elements per chart).
- Horizontal bars need real data or rotation augmentation of vertical bars, since none are synthetic.
- Suggested protocol: pre-train on synthetic, then fine-tune or up-weight real dev charts, with learning curves. Add synthetic data only if it moves real validation. Keep all model selection on dev group folds, and use held-out exactly once per candidate. Keep the known truth-typo charts and tolerant scoring so that learned models are not penalised for them.
- Success criterion suited to the concern: **a change counts only if its held-out gain is at least about 80% of its dev gain.** The recent 6 versus 2.5 result was about 40%. This threshold is a suggested house rule rather than a sourced figure, and ratios on small gains are noisy, so pair it with a per-chart paired comparison on held-out.

### Gaps
- No published sim-to-real measurement for chart text grouping or for geometry-only role models was found. Comparing synthetic-trained against real-trained edge classifiers on this repository's held-out set would be a new result.
- Winners' Kaggle write-ups were not read, so the data recipes above rest on a secondary summary.
- Whether synthetic charts' tall tick labels are true wraps was not inspected, and neither was how well Paddle's errors on synthetic images match those on real ones.
