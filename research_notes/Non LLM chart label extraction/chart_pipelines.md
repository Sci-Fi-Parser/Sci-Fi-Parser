# Non-LLM end-to-end chart extraction: what published systems do for axis text

Scope: detection, recognition, rules and geometry only. LLM and VLM methods (MatCha, DePlot, GPT-4o, Gemini and similar) are out of scope and appear only where stated as such. Terms: "real" means charts from papers or the web, "synthetic" means generated charts. "Oracle" means ground-truth (GT) input was given to that stage.

## How do these systems detect axis text, group it, and map it to axes or ticks?

### Takeaway
There are two families. OCR-first systems run a generic text engine, then apply geometry (alignment, sweep lines, nearest plot-area side). Detector-first systems train an object detector whose classes are the text roles, then OCR the crops. The best-documented real-chart results for text finding and tick association (CHART-Info 2024 baselines, CACHED) come from detector-first models retrained on real data. The Task 4 winners' methods are undocumented on the leaderboards. Most end-to-end papers either take text as given or barely evaluate this stage.

### Cited Findings

**System-by-system mechanics**

| System | Finds text with | Role / axis assignment | Tick or value mapping |
|---|---|---|---|
| ReVision (2011) | Text regions treated as given; [ChartSense says ReVision asks people to specify them manually](https://www.microsoft.com/en-us/research/wp-content/uploads/2017/02/ChartSense-CHI2017.pdf) | [y labels are text regions equidistant from the leftmost bar and vertically aligned](https://homes.cs.washington.edu/~jheer/files/revision.pdf) | [Scale is the median over all label pairs; each bar takes the nearest label below the x-axis](https://homes.cs.washington.edu/~jheer/files/revision.pdf) |
| FigureSeer (2016) | [Commercial OCR (Microsoft), or GT boxes in most evaluations](https://ai2-website.s3.amazonaws.com/publications/Siegel16eccv.pdf) | [Axis is the largest set of numeric boxes aligned in a straight line; y title is the rightmost box left of the y ticks; x title is the highest box below the x ticks](https://ai2-website.s3.amazonaws.com/publications/Siegel16eccv.pdf) | [Linear and exponential regressors map tick values to pixels; the lowest deviance under a threshold wins](https://ai2-website.s3.amazonaws.com/publications/Siegel16eccv.pdf) |
| Poco & Heer (2017) | [Darknet text-pixel classifier removes non-text, then connected components, then an MST forms words, then Tesseract](https://wecount.inclusivedesign.ca/uploads/reverse-engineering-visualizations.pdf) | [SVM on box geometry and alignment; text content deliberately excluded to avoid propagating OCR errors](https://wecount.inclusivedesign.ca/uploads/reverse-engineering-visualizations.pdf) | Not a data extractor; recovers the encoding spec |
| Scatteract (2017) | [Three TensorBox detectors: tick marks, tick values, points; images resized to 800x800 for ticks](https://arxiv.org/pdf/1704.06687) | [Clustering of tick-mark projections splits x from y](https://arxiv.org/pdf/1704.06687) | [Each value goes to its closest tick mark; RANSAC fits the pixel-to-chart line](https://arxiv.org/pdf/1704.06687) |
| Chart-Text (2018) | [Faster R-CNN with x-value, y-value, x-label, y-label, legend classes; Tesseract on crops](https://arxiv.org/pdf/1812.10636) | Detector class is the role | Chart-specific image processing |
| Liu et al. (2019), not DeepRule | [Faster R-CNN plus an orientation branch and CRNN in one network](https://arxiv.org/pdf/1906.11906) | Detector class | [Relation-network branch pairs bars with tick labels and values](https://arxiv.org/pdf/1906.11906) |
| ChartOCR / DeepRule (2021) | [Microsoft OCR API over the whole image](https://openaccess.thecvf.com/content/WACV2021/papers/Luo_ChartOCR_Data_Extraction_From_Charts_Images_via_a_Deep_Hybrid_WACV_2021_paper.pdf) | [Numbers left of the plot area are assumed to be y labels (`r.r < Left - 4`)](https://openaccess.thecvf.com/content/WACV2021/papers/Luo_ChartOCR_Data_Extraction_From_Charts_Images_via_a_Deep_Hybrid_WACV_2021_paper.pdf) | [Only the top and bottom numbers set the scale](https://openaccess.thecvf.com/content/WACV2021/papers/Luo_ChartOCR_Data_Extraction_From_Charts_Images_via_a_Deep_Hybrid_WACV_2021_paper.pdf) |
| CHARTER (2021) | [CRAFT detection plus Clova AI recogniser](https://arxiv.org/pdf/2111.14103) | [Numeric OCR outputs aligned on a vertical line by Hough transform; bar labels read below bars](https://arxiv.org/pdf/2111.14103) | [Bar heights interpolated from the recovered y-axis, or value text in or above bars](https://arxiv.org/pdf/2111.14103) |
| Kato et al. (2022) | [CRAFT plus STAR-Net](https://openaccess.thecvf.com:443/content/WACV2022/papers/Kato_Parsing_Line_Chart_Images_Using_Linear_Programming_WACV_2022_paper.pdf) | [Numeric boxes grouped vertically and horizontally by centroid](https://openaccess.thecvf.com:443/content/WACV2022/papers/Kato_Parsing_Line_Chart_Images_Using_Linear_Programming_WACV_2022_paper.pdf) | [Segmented tick marks, falling back to box centroids; RANSAC per axis](https://openaccess.thecvf.com:443/content/WACV2022/papers/Kato_Parsing_Line_Chart_Images_Using_Linear_Programming_WACV_2022_paper.pdf) |
| ChartParser (2022) | [Azure OCR](https://ar5iv.labs.arxiv.org/html/2211.08863) | [Sweep line from the x-axis downward; the position crossing the most boxes defines the x ticks; same vertically for y](https://ar5iv.labs.arxiv.org/html/2211.08863) | Data association step, details not read |
| Chart-RCNN (2022) | [Faster R-CNN detects tick labels and marks; a CRNN sharing RoIAlign features reads them, trained jointly](https://ar5iv.labs.arxiv.org/html/2211.14362) | [Labels near top or bottom border are x, near left or right border are y](https://ar5iv.labs.arxiv.org/html/2211.14362) | [Two RANSAC linear models](https://ar5iv.labs.arxiv.org/html/2211.14362) |
| LineEX (2023) | [Fine-tuned DETR for elements including ticks, plus EasyOCR over the whole image](https://openaccess.thecvf.com/content/WACV2023/papers/P._LineEX_Data_Extraction_From_Scientific_Line_Charts_WACV_2023_paper.pdf) | [Box intersection between DETR classes and EasyOCR boxes; a DETR box with no OCR match is reported empty](https://openaccess.thecvf.com/content/WACV2023/papers/P._LineEX_Data_Extraction_From_Scientific_Line_Charts_WACV_2023_paper.pdf) | [Median of pairwise value/pixel ratios, per axis](https://openaccess.thecvf.com/content/WACV2023/papers/P._LineEX_Data_Extraction_From_Scientific_Line_Charts_WACV_2023_paper.pdf) |
| CACHED / ChartDete (2023) | [Context-augmented Cascade R-CNN with 18 element classes, including tick labels and marks](https://github.com/pengyu965/ChartDete) | Detector class | Not part of the paper; [no recognition is described](https://github.com/pengyu965/ChartDete) |
| ChartEye (2024) | [YOLOv7 text detection, ESRGAN upscaling, then a TPS plus BiLSTM recogniser](https://arxiv.org/pdf/2408.16123) | [Swin classifier on detected text; authors state it is not an end-to-end system](https://arxiv.org/pdf/2408.16123) | None |
| CHART-Info 2024 baseline | [Rotated detectors, and PP-framework recognisers, retrained on real charts](https://cdn.iiit.ac.in/cdn/cvit.iiit.ac.in/images/ConferencePapers/2024/chart_info.pdf) | [Per-axis tick-label classes: x, y, x2, y2](https://cdn.iiit.ac.in/cdn/cvit.iiit.ac.in/images/ConferencePapers/2024/chart_info.pdf) | [A 10x10 px "axes corner" object plus rules, with no tick-mark detection](https://cdn.iiit.ac.in/cdn/cvit.iiit.ac.in/images/ConferencePapers/2024/chart_info.pdf) |

**Systems that do not address axis text at all**
- LineFormer outputs image coordinates only; its repo says [full data values require axis information obtained elsewhere](https://github.com/TheJaeLal/LineFormer) and the paper scales points [when the ground-truth axis is available](https://arxiv.org/pdf/2305.01837).
- ChartDETR detects data elements only; the paper [treats common elements such as title, axes and legend as a separate detection step](https://arxiv.org/pdf/2308.07743) and I found no OCR method in it.
- SpaDen [uses task-6 inputs of text box, axis tick and text role](https://arxiv.org/pdf/2308.01971) to recover values, meaning those are oracle inputs.
- Ma et al. (the Lenovo-SCUT entry) [sets aside text and tick analysis as prior pipeline stages and notes value calculation depends on OCR reading tick values correctly](https://ar5iv.labs.arxiv.org/html/2105.02039). Values use a rule that [checks adjacent ticks for linear vs exponential spacing, then interpolates](https://ar5iv.labs.arxiv.org/html/2105.02039).
- ChartSense is interactive: [users specify two y-positions and type their values, because no practical chart text-region finder existed](https://www.microsoft.com/en-us/research/wp-content/uploads/2017/02/ChartSense-CHI2017.pdf).
- The published pipeline joining these pieces is community code: [tdsone/extract-line-chart-data combines ChartDete, per-label crops, OCR and LineFormer](https://github.com/tdsone/extract-line-chart-data). Its README does not say how labels are paired with ticks.

**Why tick association is framed the way it is**
- CHART-Info defines ticks as positions that [should be independent of the existence of visual tick marks](https://cdn.iiit.ac.in/cdn/cvit.iiit.ac.in/images/ConferencePapers/2024/chart_info.pdf). The authors reject the common detect-marks-then-match idea because [marks are often invisible or do not correspond to label positions](https://cdn.iiit.ac.in/cdn/cvit.iiit.ac.in/images/ConferencePapers/2024/chart_info.pdf).
- Their baseline rule: [the corner gives the shared coordinate; the other coordinate is the label box centre, horizontal centre for x and vertical centre for y](https://cdn.iiit.ac.in/cdn/cvit.iiit.ac.in/images/ConferencePapers/2024/chart_info.pdf). Failure modes they name: [corner missed or wrongly detected, role errors, and labels assigned to the wrong axis](https://cdn.iiit.ac.in/cdn/cvit.iiit.ac.in/images/ConferencePapers/2024/chart_info.pdf).
- Tick labels are [70.11% of all text regions in CHART-Info training data](https://cdn.iiit.ac.in/cdn/cvit.iiit.ac.in/images/ConferencePapers/2024/chart_info.pdf).
- CHART-Info text targets are [blocks meant as a single unit, not isolated words](https://cdn.iiit.ac.in/cdn/cvit.iiit.ac.in/images/ConferencePapers/2024/chart_info.pdf). The authors attribute poor out-of-box OCR scores partly to this mismatch.

### Inferences
- Most systems with a real-chart evaluation of end-to-end values rely on two ideas: find labels by collinearity or plot-side position, then fit robustly over all labels. The two-point scale in ChartOCR is the weakest variant.
- The OCR-first rules assume clean word boxes. That assumption is exactly where the user's gap sits, so porting more geometry after a generic detector is likely to hit diminishing returns unless box quality improves.
- The name "DeepRule" refers to the repository of ChartOCR, not a separate paper. [ChartOCR points to soap117/DeepRule](https://openaccess.thecvf.com/content/WACV2021/papers/Luo_ChartOCR_Data_Extraction_From_Charts_Images_via_a_Deep_Hybrid_WACV_2021_paper.pdf). arXiv 1906.11906 is an unrelated paper and should not be cited as DeepRule.

### Gaps
- Reading status. CHART-Info 2024 was read directly through its task sections. Read directly but only in targeted sections of the extracted full text: ChartOCR, Scatteract, FigureSeer, Chart-Text, Poco & Heer, ReVision, ChartSense, LineEX, LineFormer, SpaDen, CHARTER, Kato, ChartEye, Liu et al., CACHED, Kim et al., the bar-raster paper. Read only through a summarising fetch: Ma et al., ChartParser, Chart-RCNN, and repository READMEs.
- Not read, so nothing is claimed from them: the Davila et al. Chart Mining survey ([par.nsf.gov refused connections](https://par.nsf.gov/biblio/10292305-chart-mining-survey-methods-automated-chart-analysis)), the ICDAR 2019 and ICPR 2020/2022 competition papers (leaderboards used instead), and LYLAA ([ACM returned 403](https://dl.acm.org/doi/10.1145/3573128.3609355)). A search snippet describes LYLAA as a lightweight YOLO legend and axis method on ICPR 2022 UB PMC, but I could not verify any number.
- The methods of the 2020 and 2022 Task 4 winners (DeepBlueAI, IIIT CVIT) are not described on the leaderboards, and I did not obtain them.

## What do they do about rotated labels, wrapped labels, merged neighbours, and missing tick labels?

### Takeaway
Rotation has several published working recipes, and try-several-orientations-and-keep-the-most-confident is the most repeated. Wrapped labels and merged neighbours are almost unaddressed in the literature: I found one explicit report of merged x-labels, with an untested idea for fixing it. Missing marks are handled by label-position fallbacks and robust fitting. No paper I read reconstructs a missing tick label.

### Cited Findings

**Rotated labels**
- Multi-orientation OCR with confidence selection:
  - Poco & Heer [run Tesseract at 0, 90 and -90 degrees, keep the highest confidence, and break ties by connected-component count against string length](https://wecount.inclusivedesign.ca/uploads/reverse-engineering-visualizations.pdf).
  - Kato et al. [run STAR-Net on the CRAFT region and its 90-degree rotation and keep the higher confidence](https://openaccess.thecvf.com:443/content/WACV2022/papers/Kato_Parsing_Line_Chart_Images_Using_Linear_Programming_WACV_2022_paper.pdf).
  - CHART-Info 2024 [tests combinations of rotation and splitting and keeps the most confident transcription, because the PP angle classifier did not perform well on chart text](https://cdn.iiit.ac.in/cdn/cvit.iiit.ac.in/images/ConferencePapers/2024/chart_info.pdf). Its regions are [projected to axis-aligned rectangles with only 0, +90, +180 or -90 rotations](https://cdn.iiit.ac.in/cdn/cvit.iiit.ac.in/images/ConferencePapers/2024/chart_info.pdf).
- Deskew before OCR: Scatteract uses [the minimum-area rectangle of the thresholded crop, which works except at exactly +/-90 degrees or upside-down](https://arxiv.org/pdf/1704.06687); one of its two shown web failures is [90-degree rotated y ticks](https://arxiv.org/pdf/1704.06687). Chart-Text [follows the same method](https://arxiv.org/pdf/1812.10636).
- Oriented detection: [RoI Transformer with Swin-Tiny was the best CHART-Info detector, at IoU 0.889, and the authors suggest it may handle rotated text best](https://cdn.iiit.ac.in/cdn/cvit.iiit.ac.in/images/ConferencePapers/2024/chart_info.pdf). [CRAFT produces regions and angles in CHARTER](https://arxiv.org/pdf/2111.14103). Liu et al. [add an orientation branch that rotates the feature map before CRNN](https://arxiv.org/pdf/1906.11906).
- Anchor point: rotated x tick labels are the one exception to centre-anchoring. CHART-Info [uses the x coordinate of the top-most point of the rotated box](https://cdn.iiit.ac.in/cdn/cvit.iiit.ac.in/images/ConferencePapers/2024/chart_info.pdf). ReVision's closest-label rule [may fail when labels are rotated](https://homes.cs.washington.edu/~jheer/files/revision.pdf).
- FigureSeer names [rotated text, numerics, sub/superscripts and decimals as the main axis-text OCR failures](https://ai2-website.s3.amazonaws.com/publications/Siegel16eccv.pdf). Poco & Heer report [Microsoft OCR F1 was especially low on one corpus because x labels were often vertical](https://wecount.inclusivedesign.ca/uploads/reverse-engineering-visualizations.pdf).

**Wrapped and multi-line labels**
- CHART-Info 2024 detects blocks, then [uses simple rules to find long or multi-line candidates, cuts them greedily horizontally or vertically, recognises each part, and concatenates](https://cdn.iiit.ac.in/cdn/cvit.iiit.ac.in/images/ConferencePapers/2024/chart_info.pdf). Line splitting lifted recognition scores for every model except CRNN, for example [SVTR 0.9323 to 0.9549](https://cdn.iiit.ac.in/cdn/cvit.iiit.ac.in/images/ConferencePapers/2024/chart_info.pdf). Caveat: [multi-line blocks are rare in their PMC data, while long texts are common](https://cdn.iiit.ac.in/cdn/cvit.iiit.ac.in/images/ConferencePapers/2024/chart_info.pdf).
- Poco & Heer [merge words that are aligned, share an orientation, and sit closer than the smaller box width](https://wecount.inclusivedesign.ca/uploads/reverse-engineering-visualizations.pdf). That merges on a line or along a vertical title; it is not a rule for stacking wrapped lines under one bar.
- Liu et al. state that [better multi-line and multi-word text detection would improve their model](https://arxiv.org/pdf/1906.11906).

**Merged neighbouring labels**
- Poco & Heer: [incorrectly merged labels from tight spacing occur notably with x-axis labels; they suggest processing unusually long boxes, detecting repetitive patterns, and splitting](https://wecount.inclusivedesign.ca/uploads/reverse-engineering-visualizations.pdf). This is proposed, not implemented or measured.

**Missing tick marks and tick labels**
- Missing marks: Kato et al. [fall back to text-box centroids](https://openaccess.thecvf.com:443/content/WACV2022/papers/Kato_Parsing_Line_Chart_Images_Using_Linear_Programming_WACV_2022_paper.pdf); CHART-Info [never uses marks at all](https://cdn.iiit.ac.in/cdn/cvit.iiit.ac.in/images/ConferencePapers/2024/chart_info.pdf).
- Wrong or unread numeric labels: RANSAC tolerates them. Scatteract's success falls from [89.2% to 70.7% when using two tick values with linear regression instead of RANSAC, and is 83.8% with Theil-Sen and 82.8% with LAD](https://arxiv.org/pdf/1704.06687) (synthetic test). LineEX and ReVision use [median of pairwise ratios](https://openaccess.thecvf.com/content/WACV2023/papers/P._LineEX_Data_Extraction_From_Scientific_Line_Charts_WACV_2023_paper.pdf).
- No y-axis labels at all: CHARTER [uses value text written inside or above bars](https://arxiv.org/pdf/2111.14103); the bar-raster pipeline [prefers text above bars when available](https://arxiv.org/pdf/2011.04137).
- Invisible zero-height bars: CHART-Info notes [they may be inferred from chart layout](https://cdn.iiit.ac.in/cdn/cvit.iiit.ac.in/images/ConferencePapers/2024/chart_info.pdf), without giving a method.
- Tick grouping, [text that groups tick labels](https://arxiv.org/pdf/2402.14579), is among the hardest roles: [F1 of 54.4 to 74.9 across baselines, against 98.5 to 99.4 for tick labels](https://cdn.iiit.ac.in/cdn/cvit.iiit.ac.in/images/ConferencePapers/2024/chart_info.pdf).

### Inferences
- For rotated labels, the cheap CPU-friendly option with most precedent is orientation trials on each crop with a confidence vote. It multiplies recognition calls, so limiting it to crops flagged as tall or low-confidence would be sensible. This is my suggestion, not a published result.
- For wrapped and merged category labels, the best-supported idea is to treat them as a detection-target problem: a chart-trained text-block detector outputs the block directly. A cheaper hypothesis, unvalidated in anything I read, is to use detected bar centres or tick spacing as a prior for splitting or grouping OCR boxes.
- PMC-based metrics may underweight the user's failure mode, since wrapped labels are rare there. Published scores will not say how well a method handles wrapped category labels on bar charts.

### Gaps
- I found no published algorithm or measured result specifically for grouping wrapped x-axis category labels or splitting merged neighbours. Targeted searches found only commercial docs and generic pipelines.
- I found no paper that imputes a missing numeric tick label from an arithmetic or geometric sequence, as distinct from regressing over the labels that were read. No paper reports recovering a missing categorical tick label.
- Handling of 30 to 60 degree labels is not separately measured anywhere I read.

## Which detectors and recognisers are used, and what accuracy is reported? Real vs synthetic.

### Takeaway
Synthetic scores are near perfect and uninformative. On real charts, end-to-end value extraction sits around 70%, and the headline axis scores of 85 to 96% all assume ground-truth text boxes. Out-of-box OCR detection on charts is poor (IoU 0.60), and retraining a detector on real charts is the largest single published gain (to about 0.84 to 0.89). FigureSeer shows the same gap the user sees: axis scale 91.6% with perfect text boxes against 60.5% with OCR.

### Cited Findings

**CHART-Infographics benchmark, real (UB PMC) vs synthetic (Adobe), ICPR 2020**

| Task | Best on real | Best on synthetic | Oracle input |
|---|---|---|---|
| Task 2 text detection IoU / recognition / F | [92.07 / 94.85 / 93.44](https://chartinfo.github.io/leaderboards_2020.html) | [94.29 / 97.34 / 95.80](https://chartinfo.github.io/leaderboards_2020.html) | Chart type |
| Task 3 text role, per-class F | [85.85](https://chartinfo.github.io/leaderboards_2020.html) | [100.00](https://chartinfo.github.io/leaderboards_2020.html) | GT text |
| Task 4 axis analysis, F | [95.69](https://chartinfo.github.io/leaderboards_2020.html) | [99.90](https://chartinfo.github.io/leaderboards_2020.html) | GT text |
| Task 7 end-to-end, metric score | [72.32 (data 69.06, name 82.08)](https://chartinfo.github.io/leaderboards_2020.html) | [94.14 (data 93.19, name 97.00)](https://chartinfo.github.io/leaderboards_2020.html) | None, image only |

- Task inputs: CHART-Info tasks [receive the ideal outputs of some earlier tasks; only Task 7 receives just the image](https://cdn.iiit.ac.in/cdn/cvit.iiit.ac.in/images/ConferencePapers/2024/chart_info.pdf). Tasks 3, 4 and 5 [take the image plus GT from Tasks 1 and 2](https://cdn.iiit.ac.in/cdn/cvit.iiit.ac.in/images/ConferencePapers/2024/chart_info.pdf).
- ICPR 2022 (real only): [Task 2 best F 0.871, detection 0.810 and recognition 0.942 (Ystar); best detection 0.820 (UB-ChartAnalysis); Task 3 best 0.821; Task 4 best F 0.910 (IIIT CVIT)](https://chartinfo.github.io/leaderboards_2022.html). The page [lists no Task 7](https://chartinfo.github.io/leaderboards_2022.html). The two editions use different test sets, so direct comparison with 2020 is unsafe.

**CHART-Info 2024 baselines, real PMC charts, 3,280 test charts for text**
- Detection IoU out of the box, [Tesseract 0.3035, PaddleOCR v2 0.5688, PaddleOCR v3 0.6022, even after some post-processing rules](https://cdn.iiit.ac.in/cdn/cvit.iiit.ac.in/images/ConferencePapers/2024/chart_info.pdf).
- Detection IoU after retraining on chart data: [DB MobileNetV3 0.7809, DB ResNet50 0.7866, PSENet MobileNetV3 0.8242, PSENet ResNet50 0.8263, EAST MobileNetV3 0.8036, EAST ResNet50 0.8396, ReDet 0.8875, RoI Transformer Swin-Tiny 0.8890](https://cdn.iiit.ac.in/cdn/cvit.iiit.ac.in/images/ConferencePapers/2024/chart_info.pdf). The authors note [EAST beating DB++ here was surprising](https://cdn.iiit.ac.in/cdn/cvit.iiit.ac.in/images/ConferencePapers/2024/chart_info.pdf).
- Recognition on GT boxes, out of box: [Tesseract 0.8483, PPv2 CRNN 0.8226, PPv3 SVTR 0.8921; retrained with rules, SVTR 0.9549](https://cdn.iiit.ac.in/cdn/cvit.iiit.ac.in/images/ConferencePapers/2024/chart_info.pdf). Note the "NCER" in this paper is higher-is-better.
- Full detection plus recognition: [PPv3 out of box 0.6821 harmonic mean; RoI Trans plus SVTR 0.9073](https://cdn.iiit.ac.in/cdn/cvit.iiit.ac.in/images/ConferencePapers/2024/chart_info.pdf).
- Task 4 axis analysis, GT text: [RoI Trans Swin-Tiny F 85.31, Deformable DETR 85.28, ReDet 84.79, Cascade Mask R-CNN Swin-Base 81.63, YOLOv8x 55.47](https://cdn.iiit.ac.in/cdn/cvit.iiit.ac.in/images/ConferencePapers/2024/chart_info.pdf). Metric: [distance is normalised by image diagonal, full credit up to 0.01, zero from 0.02](https://cdn.iiit.ac.in/cdn/cvit.iiit.ac.in/images/ConferencePapers/2024/chart_info.pdf).
- No end-to-end baseline: [Tasks 6 and 7 have no baselines in this paper](https://cdn.iiit.ac.in/cdn/cvit.iiit.ac.in/images/ConferencePapers/2024/chart_info.pdf).

**Effect of real OCR vs perfect text, the closest published analogue to the user's gap**
- FigureSeer on real research figures, [OCR text vs GT text boxes: axes position 79.4 vs 99.2, axes label 42.5 vs 95.9, axes scale 60.5 vs 91.6, overall 7.2 vs 17.3](https://ai2-website.s3.amazonaws.com/publications/Siegel16eccv.pdf). Its OCR had [75.6% recognition accuracy and 60.3% localization F1](https://ai2-website.s3.amazonaws.com/publications/Siegel16eccv.pdf).
- Poco & Heer, [exact-match OCR F1 with GT boxes vs estimated boxes: Vega 95 vs 87, Quartz 99 vs 92, academic 93 vs 82](https://wecount.inclusivedesign.ca/uploads/reverse-engineering-visualizations.pdf). Text localization [lowest corpus F1 is 80%; Microsoft OCR reaches only 44 to 61%](https://wecount.inclusivedesign.ca/uploads/reverse-engineering-visualizations.pdf). Role classification with GT boxes [averages 98 to 100%](https://wecount.inclusivedesign.ca/uploads/reverse-engineering-visualizations.pdf).
- ChartOCR on FQA bars (synthetic), [mean error 0.185, or 0.093 with GT OCR; the paper attributes major bar error to poor OCR](https://openaccess.thecvf.com/content/WACV2021/papers/Luo_ChartOCR_Data_Extraction_From_Charts_Images_via_a_Deep_Hybrid_WACV_2021_paper.pdf).
- Scatteract OCR on true crops, synthetic: [91.2% with preprocessing, 63.8% without; system success 89.2% vs 43.3%](https://arxiv.org/pdf/1704.06687).

**End-to-end results by system**

| System | Synthetic | Real | Notes |
|---|---|---|---|
| Scatteract | [89.2% of plots](https://arxiv.org/pdf/1704.06687) | [39/50 web plots, 78%](https://arxiv.org/pdf/1704.06687) | Real result is visual inspection, not GT |
| ReVision | n/a | [Marks 35/52 bars; data tuples for 24 of those 35](https://homes.cs.washington.edu/~jheer/files/revision.pdf) | [Mean chart dimension 411 px](https://homes.cs.washington.edu/~jheer/files/revision.pdf); hence 24/52 fully extracted |
| ChartOCR | [Bar 0.919, line 0.962 on ExcelChart400K](https://openaccess.thecvf.com/content/WACV2021/papers/Luo_ChartOCR_Data_Extraction_From_Charts_Images_via_a_Deep_Hybrid_WACV_2021_paper.pdf) | [WebData error: bar 0.285, line 0.740](https://openaccess.thecvf.com/content/WACV2021/papers/Luo_ChartOCR_Data_Extraction_From_Charts_Images_via_a_Deep_Hybrid_WACV_2021_paper.pdf); on PMC see below | ExcelChart400K is real spreadsheets but [one tool and randomised text](https://cdn.iiit.ac.in/cdn/cvit.iiit.ac.in/images/ConferencePapers/2024/chart_info.pdf) |
| Liu et al. | [Bars 79.4%; x-tick labels 87.3%](https://arxiv.org/pdf/1906.11906) | [Annotated Google set 30.0%; x-tick labels 43.3%](https://arxiv.org/pdf/1906.11906) | [Annotated set is only 10 bar charts](https://arxiv.org/pdf/1906.11906) |
| Chart-Text | [Bar text 82.3 to 83.5%, value 76.4 to 76.5%; x and y value mAP 0.94, 0.93](https://arxiv.org/pdf/1812.10636) | [States that web performance "plummets"; no figure given](https://arxiv.org/pdf/1812.10636) | Paper says 2% tolerance but its formula prints 0.2 |
| CHARTER | n/a for tables | [ICPR 2020 subset, 70 bars: 60.0% within 2%, 74.2% within 5% with any label; 55.8% within 5% with exact labels](https://arxiv.org/pdf/2111.14103) | Exact-label column headers look misprinted, so I quote only the 0.05 column |
| Kato | [F1 at 2% tolerance: 67.8, 76.2, 72.2](https://openaccess.thecvf.com:443/content/WACV2022/papers/Kato_Parsing_Line_Chart_Images_Using_Linear_Programming_WACV_2022_paper.pdf) | [FigureSeer 65.8, PMC 68.0, GOV 53.5; ChartOCR on same: 25.1, 27.6, 48.0](https://openaccess.thecvf.com:443/content/WACV2022/papers/Kato_Parsing_Line_Chart_Images_Using_Linear_Programming_WACV_2022_paper.pdf) | Line tracing score; I did not confirm whether axis text affects it |
| ChartParser | n/a | [100 real bars: x ticks 89%, y ticks 84%, data association 76%; text F1 0.935 at IoU 0.5](https://ar5iv.labs.arxiv.org/html/2211.08863) | Read through a summary |
| Bar raster (2020) | n/a | [X labels 79.5%, bar value within 5% 88.0%](https://arxiv.org/pdf/2011.04137) | Y-tick is 88.6 in abstract but [81.4 in its table](https://arxiv.org/pdf/2011.04137); single clinical domain |
| Chart-RCNN | [SYN-Test F1 90.2](https://ar5iv.labs.arxiv.org/html/2211.14362) | [Real audiogram photos 87.3; 71.6 without prior style knowledge](https://ar5iv.labs.arxiv.org/html/2211.14362) | Narrow chart domain |
| Ma et al. | Not end-to-end | [Task 6 average 80.22 on UB PMC 2020: bar 94.89, line 71.06](https://ar5iv.labs.arxiv.org/html/2105.02039) | Tick inputs from earlier stages |

**Line-only and element-only results**
- LineFormer: [UB-PMC22 data extraction 88.25; ChartOCR 72.9, Lenovo 67.01, LineEX 47.03](https://github.com/TheJaeLal/LineFormer). Synthetic LineEX set: [97.57 vs 78.25 for ChartOCR](https://github.com/TheJaeLal/LineFormer). The paper says points are scaled [when ground-truth axis information is available](https://arxiv.org/pdf/2305.01837), so these are not image-only scores.
- SpaDen, with oracle text: [best bar 6a 0.912 and 6b data 0.81; best line 0.83 and 0.69](https://arxiv.org/pdf/2308.01971). ChartOCR re-run by SpaDen with [Tesseract replacing the proprietary OCR scored 6b 0.28 on bars and 0.25 on lines](https://arxiv.org/pdf/2308.01971), attributed to [assuming axis position and using the maximum difference of OCR outputs](https://arxiv.org/pdf/2308.01971).
- Conflict: ChartOCR's line data score on PMC is [72.9 in LineFormer](https://github.com/TheJaeLal/LineFormer) but [0.25 in SpaDen](https://arxiv.org/pdf/2308.01971). The configurations differ.
- ChartDETR: [F1 0.98 on Adobe Synthetic, against 0.71 for the prior best, and 0.97 on ExcelChart400k](https://arxiv.org/pdf/2308.07743). No text.
- CACHED: [18-class AP 0.729; Task 2 detection 0.869; Task 3 F 0.787](https://github.com/pengyu965/ChartDete) on PMC.
- ChartEye on UB PMC 2022, role classification [F1 0.84 horizontal bar, 0.86 vertical bar, 0.91 line, 0.90 scatter](https://arxiv.org/pdf/2408.16123). It reports [0.95 text detection mAP](https://arxiv.org/pdf/2408.16123).
- Kim et al., LayoutLMv3 on text role with GT text: [F1-macro 82.87 on ICPR22, beating the challenge's best](https://arxiv.org/pdf/2402.14579). It is a document-layout transformer, so it sits at the edge of scope.

**Synthetic-to-real**
- CHART-Info organisers: [systems trained only on synthetic charts performed very poorly on real charts](https://cdn.iiit.ac.in/cdn/cvit.iiit.ac.in/images/ConferencePapers/2024/chart_info.pdf).
- Kim et al.: [near perfect on synthetic, drastic drop on real](https://arxiv.org/pdf/2402.14579).

### Inferences
- The user's 95.1% with perfect text is the figure comparable to published Task 4 numbers (85 to 96%), although the metrics differ. It is not behind the field. The user's 76.8% with real text is comparable in kind to the only image-only published figure, 72.32 (Task 7), although that metric includes data marks. I found no published image-only, axis-only figure on real charts to compare with directly.
- The drop from ChartOCR 72.9 to 0.25 on PMC lines is consistent with naive axis reading destroying otherwise good marks, but it is an inference across different setups. Treat it as a direction, not a measurement.
- The largest published lever is detection quality, not recognition: moving from out-of-box to chart-trained detection raises IoU by 0.18 to 0.29, whereas the recogniser moves by about 0.06.
- FigureSeer's axes-label drop (95.9 to 42.5) mirrors the user's diagnosis: titles and labels fail on box finding before they fail on reading.

### Gaps
- Nobody I read publishes axis-only image-to-ticks accuracy on real charts without oracle text. Task 7 mixes in plot elements, and FigureSeer's OCR is from 2016.
- No results stratified by image width near 512 px. CHART-Info [median width is about 710 px](https://cdn.iiit.ac.in/cdn/cvit.iiit.ac.in/images/ConferencePapers/2024/chart_info.pdf). ReVision's 411 px mean is the only small-chart figure.
- PP-OCRv6 does not appear in any paper I read. All Paddle figures here are older engine versions, and "PPv3" there refers to [the PaddleOCR v3 engine](https://cdn.iiit.ac.in/cdn/cvit.iiit.ac.in/images/ConferencePapers/2024/chart_info.pdf). They should not be read as a statement about v6.
- Benetech Kaggle: Benetech reports [top scores of 0.88 public and 0.72 private](https://benetech.org/unlocking-stem-learning-using-ai-to-make-graphs-more-accessible/) per a search snippet. I did not verify that page or any winning solution's OCR or tick method, so I make no claim.

## Which approaches run on CPU at reasonable speed, and which need a GPU?

### Takeaway
Almost nobody reports CPU inference time. The rule stages (alignment, sweeps, RANSAC, median scaling) are trivially CPU-suitable. Learned chart detectors need a GPU to train, with CPU inference unreported. Published evidence points to lightweight backbones being close in accuracy to heavy ones for chart text, except that the top rotated detectors are heavier.

### Cited Findings
- FigureSeer: [8 seconds per figure on a Xeon E5-1630 CPU, plus 40 seconds for CNN features on GPU](https://ai2-website.s3.amazonaws.com/publications/Siegel16eccv.pdf).
- Scatteract: [3.5 seconds per plot](https://arxiv.org/pdf/1704.06687), hardware not stated; [training on a GTX Titan X](https://arxiv.org/pdf/1704.06687); text preprocessing rescales crops to [130 px height](https://arxiv.org/pdf/1704.06687).
- ChartOCR: [0.206 s bar, 0.507 s line](https://openaccess.thecvf.com/content/WACV2021/papers/Luo_ChartOCR_Data_Extraction_From_Charts_Images_via_a_Deep_Hybrid_WACV_2021_paper.pdf), with [experiments on 4 Tesla P100 GPUs](https://openaccess.thecvf.com/content/WACV2021/papers/Luo_ChartOCR_Data_Extraction_From_Charts_Images_via_a_Deep_Hybrid_WACV_2021_paper.pdf). The same table reports [ReVision at 20.03 s bar and 5.42 s pie](https://openaccess.thecvf.com/content/WACV2021/papers/Luo_ChartOCR_Data_Extraction_From_Charts_Images_via_a_Deep_Hybrid_WACV_2021_paper.pdf). The DeepRule repo [supports GPU only and calls Azure for OCR](https://github.com/soap117/DeepRule).
- Kato et al.: [an RTX 2080 Ti for segmentation; the LP step is single CPU thread with 0.2, 0.9, 9.6 and 285.3 s for 1, 2, 4 and 8 lines](https://openaccess.thecvf.com:443/content/WACV2022/papers/Kato_Parsing_Line_Chart_Images_Using_Linear_Programming_WACV_2022_paper.pdf).
- LineFormer: [the README demo sets `DEVICE = "cpu"`](https://github.com/TheJaeLal/LineFormer), so CPU runs are possible; no timing is given.
- Chart-RCNN: [no inference speed reported; trained on 4 GPUs](https://ar5iv.labs.arxiv.org/html/2211.14362). Ma et al.: [no speed or hardware](https://ar5iv.labs.arxiv.org/html/2105.02039).
- CHART-Info 2024: [MobileNetV3 configurations trail ResNet-50 by a small margin in many cases](https://cdn.iiit.ac.in/cdn/cvit.iiit.ac.in/images/ConferencePapers/2024/chart_info.pdf) (for example PSENet 0.8242 vs 0.8263). No timings are given. YOLOv8x [scores 55.47 on Task 4 against about 85 for the leaders](https://cdn.iiit.ac.in/cdn/cvit.iiit.ac.in/images/ConferencePapers/2024/chart_info.pdf).
- Small-text enlargement is widely used and CPU-feasible unless a GAN is used: Poco & Heer [scale word crops by 3](https://wecount.inclusivedesign.ca/uploads/reverse-engineering-visualizations.pdf); ChartEye [uses ESRGAN](https://arxiv.org/pdf/2408.16123) with only qualitative evidence shown; CHARTER [suspects its 512x512 input limits 2% accuracy](https://arxiv.org/pdf/2111.14103).

### Inferences
- A retrained MobileNet-backbone text-block detector is the most plausible CPU-compatible step up: published IoU 0.78 to 0.82, against 0.60 out of box, and training can happen off-device. This is a hypothesis, since the numbers come from older Paddle engines and PMC images.
- Rule-only stages are cheap enough that their CPU cost can be ignored next to OCR. The cost concern is repeated recognition from orientation trials.
- YOLOv8x's weak Task 4 score may reflect the small corner object, which would count against a light one-stage detector for that specific design. The paper does not state the cause.
- Transformer and Swin detectors topping the tables are unlikely to be reasonable per-chart on CPU, but no paper I read measured this.

### Gaps
- No CPU timing for any chart-trained text detector, including PSENet, EAST, RoI Transformer, ReDet, CACHED or LineEX.
- No published comparison of per-crop vs whole-image OCR cost on charts.

## What code, weights, and datasets are public, and under what licence?

### Takeaway
Usable permissive code exists for ChartOCR, CACHED and LineEX. The key real dataset is PMC-based and the refined version is non-commercial. Several popular repos declare no licence. The ExcelChart400K text is scrambled, which limits its value for text work.

### Cited Findings

Licence fields come from the GitHub API on 2026-10-31 unless noted.

| Project | Code licence | Weights | Data |
|---|---|---|---|
| ChartOCR, [soap117/DeepRule](https://github.com/soap117/DeepRule) | BSD-3-Clause | [On Hugging Face, asbljy/DeepRuleDataset](https://github.com/soap117/DeepRule) | ExcelChart400K, same repository; [386,966 charts with text overwritten by random characters](https://openaccess.thecvf.com/content/WACV2021/papers/Luo_ChartOCR_Data_Extraction_From_Charts_Images_via_a_Deep_Hybrid_WACV_2021_paper.pdf); data licence not checked |
| [CACHED, pengyu965/ChartDete](https://github.com/pengyu965/ChartDete) | MIT | [Hugging Face and Google Drive; no separate weights licence stated](https://github.com/pengyu965/ChartDete) | [Refined PMC, 5,052/560/381 images, 18 classes, CC BY-NC-SA 4.0](https://github.com/pengyu965/ChartDete) |
| [LineEX](https://github.com/Shiva-sankaran/LineEX) | Apache-2.0 | [Google Drive](https://github.com/Shiva-sankaran/LineEX) | [430K synthetic line charts](https://openaccess.thecvf.com/content/WACV2023/papers/P._LineEX_Data_Extraction_From_Scientific_Line_Charts_WACV_2023_paper.pdf) via Drive |
| [LineFormer](https://github.com/TheJaeLal/LineFormer) | None declared | [Google Drive](https://github.com/TheJaeLal/LineFormer) | Uses public sets |
| [Scatteract](https://github.com/bloomberg/scatteract) | None detected by GitHub; has a `license` folder I did not read | [No pretrained weights linked](https://github.com/bloomberg/scatteract) | [Generator scripts; `plot_real` referenced](https://github.com/bloomberg/scatteract); repo is archived and old (TensorFlow 0.10) |
| [tdsone/extract-line-chart-data](https://github.com/tdsone/extract-line-chart-data) | [MIT](https://github.com/tdsone/extract-line-chart-data) | Via ChartDete and LineFormer | None |
| [Kim et al. text roles](https://github.com/hjkimk/text-role-classification) | None declared | Not checked | [Re-labelled CHIME-R, DeGruyter, EconBiz](https://arxiv.org/pdf/2402.14579) |
| [ChartInfo annotation tools](https://github.com/kdavila/ChartInfo_annotation_tools) | GPL-3.0 | n/a | Tool only |
| ChartDETR | [Paper says code "will be made publicly available"](https://arxiv.org/pdf/2308.07743); no repo found | n/a | n/a |
| Ma et al. | [Promised; no repository link in the text](https://ar5iv.labs.arxiv.org/html/2105.02039) | n/a | n/a |

**Datasets for this problem**
- CHART-Info 2024: [36,182 training and 15,093 test charts; text GT for 8,343 and 3,280; axis GT for 6,965 and 3,128; JPEG only; source papers under CC BY or CC-0](https://cdn.iiit.ac.in/cdn/cvit.iiit.ac.in/images/ConferencePapers/2024/chart_info.pdf). Authors [plan to release images, annotations, tools and baseline code](https://cdn.iiit.ac.in/cdn/cvit.iiit.ac.in/images/ConferencePapers/2024/chart_info.pdf). Vertical bars are [3,692 of the test set and lines 5,142](https://cdn.iiit.ac.in/cdn/cvit.iiit.ac.in/images/ConferencePapers/2024/chart_info.pdf).
- FigureSeer: [60K figures from 20K papers, mostly for type classification](https://cdn.iiit.ac.in/cdn/cvit.iiit.ac.in/images/ConferencePapers/2024/chart_info.pdf), with [only about 1k annotated in detail](https://openaccess.thecvf.com/content/WACV2023/papers/P._LineEX_Data_Extraction_From_Scientific_Line_Charts_WACV_2023_paper.pdf).
- Plotly: [Bajic and Job built a 120K+ image, 20-class set with Plotly](https://cdn.iiit.ac.in/cdn/cvit.iiit.ac.in/images/ConferencePapers/2024/chart_info.pdf). I found no end-to-end extractor trained on Plotly. [Chart-Text](https://arxiv.org/pdf/1812.10636) and [Scatteract](https://arxiv.org/pdf/1704.06687) use Matplotlib. AdobeSynth is [also Matplotlib](https://cdn.iiit.ac.in/cdn/cvit.iiit.ac.in/images/ConferencePapers/2024/chart_info.pdf).

### Inferences
- If the user trains a chart text detector, the CC BY-NC-SA data terms decide whether the resulting weights are safe for the project. That should be checked before relying on it, and is a legal question, not a technical one.
- With no licence declared, LineFormer code should be treated as all rights reserved. The ChartOCR, CACHED and LineEX code are the safest to adapt.
- For a rule-based pipeline, the most reusable published artifacts are the algorithms, not the code: median or RANSAC scaling, collinear numeric grouping, block-level line splitting and orientation voting are short and easy to reimplement.

### Gaps
- I could not confirm the final release location or licence of CHART-Info 2024; the paper links only [a preliminary Dropbox copy](https://cdn.iiit.ac.in/cdn/cvit.iiit.ac.in/images/ConferencePapers/2024/chart_info.pdf).
- Licences of the DeepRule dataset, of LineFormer and LineEX weights, and of Scatteract's `license` folder were not verified.
- The "Plotly-trained extractors" category in the brief could not be matched to any published end-to-end system.
- SpaDen: no code repository was found, and the paper's footnote looks like an unfilled placeholder.
