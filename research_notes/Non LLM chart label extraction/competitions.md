# Chart-mining competitions and their winning non-LLM systems (text roles, axis analysis)

Evidence tiers used below, because several primary papers were unreachable:
- **[R]** read directly: arXiv PDFs converted to text by me (Kim, CACHED, ChartEye).
- **[F]** page fetched, but read through a summarising fetch tool (chartinfo.github.io pages, GitHub READMEs, Speaker Deck, Zenn, clist). Numbers are as the tool returned them. The 2022 leaderboard was cross-checked against two papers; the 2020 and 2023 leaderboards were not.
- **[E]** search-engine excerpt only; the underlying page could not be opened. Treat as weaker.

Not opened at all: the Davila overview papers for ICDAR 2019, ICPR 2020 and ICPR 2022 (par.nsf.gov refused connections, ResearchGate returned 403, Springer redirected to login, Semantic Scholar lists all three as closed access), and the bodies of all Kaggle write-ups (pages render only a title to the fetcher).

## CHART-Infographics: best methods and scores for Tasks 2, 3 and 4, PMC real vs Adobe synthetic

### Takeaway
On real PMC charts the best official scores were about 0.87-0.93 for text detection plus recognition, 0.82-0.86 for roles (9 classes, ground-truth text given) and 0.91-0.96 for axis analysis (ground-truth text given). Synthetic scores were near perfect, so the organisers dropped synthetic data from the 2022 test. There was no ICDAR 2021 edition.

### Cited Findings

**Edition history**
- The official site lists ICDAR 2019, ICPR 2020 and ICPR 2022 as previous editions, and no ICDAR 2021 — [chartinfo home](https://chartinfo.github.io/) [F]. ICPR 2020 was held virtually on 10-15 January 2021, which is a likely source of "2021" references — [Springer proceedings listing](https://www.springer.com/gp/book/9783030687922) [E].
- ICDAR 2023 was marked "Competition is cancelled" on 13 April 2023, yet leaderboards were posted on 15 April — [chartinfo home](https://chartinfo.github.io/) [F].
- Participation: 2019 had 8 groups registered, 5 submitted for Tasks 1-5 — [Adobe abstract page](https://research.adobe.com/publication/icdar-2019-competition-on-harvesting-raw-tables-from-infographics-chart-infographics) [F]. 2020 had more than 25 registered, 7 submitted — [ICPR 2020 abstract](https://research.adobe.com/publication/icpr-2020-competition-on-harvesting-raw-tables-from-infographics) [E].
- ICDAR 2019 used 4 role classes (chart title, axis title, tick label, legend label). ICPR 2020 and 2022 used 9. ICPR 2022 contains only real charts, to push work on real data — [Kim et al. 2024](https://arxiv.org/pdf/2402.14579) [R].

**Official scores** (2020 from [leaderboards_2020](https://chartinfo.github.io/leaderboards_2020.html) [F]; 2022 from [leaderboards_2022](https://chartinfo.github.io/leaderboards_2022.html) [F]; 2023 from [leaderboards_2023](https://chartinfo.github.io/leaderboards_2023.html) [F])

| Edition, data | Task 2 best (Det IoU / Rec / F) | Task 3 best (macro F) | Task 4 best (R / P / F) |
|---|---|---|---|
| ICDAR 2019 | not verified | ABC won; score not verified | not verified |
| ICPR 2020, UB PMC | Lenovo-SCUT-Intsig 92.07 / 94.85 / 93.44 | Lenovo-SCUT-Intsig 85.85 | DeepBlueAI 96.04 / 95.35 / 95.69 |
| ICPR 2020, Adobe Synth | Lenovo-SCUT-Intsig 94.29 / 97.34 / 95.80 | Lenovo-SCUT-Intsig 100.00 | DeepBlueAI 99.90 (avg F) |
| ICPR 2022, UB PMC | Ystar 0.810 / 0.942 / 0.871 | IIIT CVIT 0.821 | IIIT CVIT 0.908 / 0.911 / 0.910 |
| ICDAR 2023 (cancelled; dataset not named on page) | IPSA LAB 0.8518 / 0.7562 / 0.8012 | IPSA LAB 0.8249 (only entrant) | IPSA LAB 0.8764 / 0.9409 / 0.9075 (only entrant) |

**Runners-up**
- ICPR 2020 UB PMC: Task 2 Magic 90.20, DeepBlueAI 80.56, PY 79.10, IPSA 36.00. Task 3 Magic 81.71, DeepBlueAI 77.19, PY 65.38. Task 4 SCUT-IntSig-Lenovo 93.85, PY 69.97 — [leaderboards_2020](https://chartinfo.github.io/leaderboards_2020.html) [F].
- ICPR 2022: Task 2 UB-ChartAnalysis 0.778, IIIT CVIT 0.722, six_seven_four 0.438. Task 3 UB-ChartAnalysis 0.736. Task 4 UB-ChartAnalysis 0.915 / 0.893 / 0.904 — [leaderboards_2022](https://chartinfo.github.io/leaderboards_2022.html) [F]. The Task 2 detection figures and Task 3 figures match [CACHED Table 2](https://arxiv.org/pdf/2305.04151) [R], and Task 3 matches [Kim Table 4](https://arxiv.org/pdf/2402.14579) [R].
- On 2022 Task 2, UB-ChartAnalysis had the best detection (0.820) but lost on recognition (0.739 vs Ystar's 0.942) — [leaderboards_2022](https://chartinfo.github.io/leaderboards_2022.html) [F].
- Overall points: 2020 DeepBlueAI 35, Magic 26, Lenovo-SCUT-Intsig 24 — [leaderboards_2020](https://chartinfo.github.io/leaderboards_2020.html) [F]. 2022 IIIT CVIT 28, UB-ChartAnalysis 21, Ystar 5 — [leaderboards_2022](https://chartinfo.github.io/leaderboards_2022.html) [F]. The SCUT team claims 11 of 14 sub-task championships in 2020, a university claim — [SCUT news](https://www2.scut.edu.cn/ee_en/2021/0922/c6700a444581/page.htm) [E].

**Methods (all non-LLM)**
- ICDAR 2019 Task 3: ABC, a gradient boosting decision tree on 20 heuristic features — [Kim et al.](https://arxiv.org/pdf/2402.14579) [R, secondary citation].
- ICPR 2020 Task 3: Lenovo-SCUT-Intsig, a weighted ensemble of three models using text, image and position features plus text semantics and chart type — [Kim et al.](https://arxiv.org/pdf/2402.14579) [R, secondary].
- ICPR 2022 Task 3: IIIT CVIT, Cascade Mask R-CNN with Swin backbone. UB-ChartAnalysis, a Cascade R-CNN modified for context plus local and global information — [Kim et al.](https://arxiv.org/pdf/2402.14579) [R, secondary].
- Kim et al. state there are "no publications of the best-performing methods used in the competition" — [Kim et al.](https://arxiv.org/pdf/2402.14579) [R].

**What the tasks score**
- Task 2 takes only the image and chart class. Boxes match at IoU ≥ 0.5, detection sums per-block IoU over max(#predicted, #GT), recognition is per-block normalised CER with false positives and negatives at CER 1, and the ranking is the harmonic mean — [tasks_2022](https://chartinfo.github.io/tasks_2022.html) [F].
- Tasks 3 and 4 receive ground-truth text boxes and transcripts as input — [tasks_2022](https://chartinfo.github.io/tasks_2022.html) [F].
- Task 4 outputs (tick x, tick y, text block ID) per axis. Scores are soft, 1 near the truth and falling linearly to 0, with thresholds based on tick spacing. Precision and recall are summed scores over predictions and over GT ticks. X means the independent variable, not necessarily horizontal — [tasks_2022](https://chartinfo.github.io/tasks_2022.html) [F].

**Post-competition work**
- LayoutLMv3 fine-tuned on ICPR22 reached macro 82.87 and micro 93.99, beating IIIT CVIT's 82.1 — [Kim et al. Tables 3-4](https://arxiv.org/pdf/2402.14579) [R]. It is out of competition and 133M parameters.
- CACHED (Cascade R-CNN, Swin, visual and positional context) reached Task 2 average IoU 0.869, and Task 3 recall 0.735, precision 0.846, F 0.787 — [CACHED Table 2](https://arxiv.org/pdf/2305.04151) [R]. It did this without ground-truth element locations as input, so it is harder than the official Task 3 — [CACHED §4.2](https://arxiv.org/pdf/2305.04151) [R]. Kim's table lists this as 78.7 next to models that received ground truth — [Kim Table 4](https://arxiv.org/pdf/2402.14579) [R].
- ChartEye (Swin) reports role F1 of 0.909 line, 0.902 scatter, 0.866 vertical bar and 0.842 horizontal bar on UB PMC data — [ChartEye Table V](https://arxiv.org/pdf/2408.16123) [R]. Its evaluation split is not an official leaderboard result.

### Inferences
- 94.3% recognition on correct crops is not comparable to the Task 2 "Rec" column, because Task 2 charges missed and spurious blocks at CER 1. Our end-to-end text score would need the Task 2 formula to compare.
- Task 3 and 4 scores are analogues of our perfect-text 95.1%, not of our 76.8%. They are also per-element or per-tick, while ours is all-or-nothing per chart, so the numbers are not directly comparable in either direction.
- CACHED's 0.787 is the closest published analogue to our condition of no ground-truth text, though it covers detection and role but not recognition.
- Text detection and recognition is where the published field also loses most: 2022 F 0.871 against Task 4 at 0.910 with text given.

### Gaps
- ICDAR 2019 per-task scores could not be verified. No leaderboard page exists (`leaderboards_2019.html` returns 404) and the paper was unreachable. I did not fill these in from memory.
- Per-class Task 3 F1 (including tick label alone) was not found for any edition.
- Task 2 methods of Ystar and Lenovo-SCUT-Intsig, and Task 4 methods of DeepBlueAI, could not be read.
- ICPR 2020 methods are known only through Kim's short summary.

## Which features drive text role classification, and are lightweight models competitive?

### Takeaway
A gradient-boosted tree on 20 geometry and text features won the only edition where such a model appears in the sources I could reach, but that edition had 4 classes. Every later winner fused vision, position and text in large neural models. No head-to-head of a small model on real 9-class data was found, so competitiveness on current benchmarks is unproven rather than disproven.

### Cited Findings
- ABC's features: aspect ratio, position, number of horizontally and vertically aligned boxes, whether text is numeric, text orientation, and position relative to the axis line or legend — [Kim et al.](https://arxiv.org/pdf/2402.14579) [R, secondary].
- Earlier heuristic work combined SVM, random forest, decision tree, naive Bayes and object detection with geometric, layout and text features. Kim et al. judge heuristics not robust across chart types and hard to maintain, an opinion rather than a measurement — [Kim et al.](https://arxiv.org/pdf/2402.14579) [R].
- Heuristic approaches topped ICDAR 2019, neural approaches topped ICPR 2020 and ICPR 2022 — [Kim et al.](https://arxiv.org/pdf/2402.14579) [R].
- Position as context in a vision detector adds little by itself: Cascade R-CNN Swin AP 0.699, with positional context 0.708, with visual plus positional context 0.713 — [CACHED Table 3](https://arxiv.org/pdf/2305.04151) [R]. This is COCO AP over all chart elements on refined PMC labels, not role F1.
- CACHED's premise is that chart layout is regular: x-tick labels sit below or beside x-tick marks, and titles sit in typical positions — [CACHED](https://arxiv.org/pdf/2305.04151) [R].
- YOLOv7 did well at text detection but poorly at role classification except legend label, axis title, tick label and value label; Swin improved role accuracy significantly — [ChartEye](https://arxiv.org/pdf/2408.16123) [R].
- Class imbalance: in the ICPR22 test set, tick labels are 5,605 of 8,159 elements while legend titles are 31 — [Kim Table 1](https://arxiv.org/pdf/2402.14579) [R]. That is 68.7%, and averages are about 21 text elements per chart.
- Macro and micro diverge: LayoutLMv3 scored macro 82.87 and micro 93.99 on the same test — [Kim Table 3](https://arxiv.org/pdf/2402.14579) [R].
- Text noise costs little: on the noisy ICPR22-N set LayoutLMv3 fell to macro 77.23, micro 90.75 — [Kim Table 3](https://arxiv.org/pdf/2402.14579) [R]. The noise mixes image and text augmentation, one type per image.
- Domain shift costs a lot: LayoutLMv3 trained on ICPR22 only scored macro 66.61 on CHIME-R, 17.19 on DeGruyter and 51.91 on EconBiz. Adding about 80-84 training images per set, plus augmentation and balancing, raised these to 95.60, 44.44 and 66.40 — [Kim Tables 2-3](https://arxiv.org/pdf/2402.14579) [R]. CHIME-R is the simple-chart set (bar, pie, line).

### Inferences
- The tick-versus-title split that we need is the easiest and best-populated part of the problem. Macro F around 0.82 is dragged down by rare roles we do not score. The micro score of about 0.94 is closer to our concern, though it is not a tick-label score.
- A pretrained PMC role model would likely transfer poorly to Benetech charts without fine-tuning, given the CHIME-R and EconBiz results. Small real-domain fine-tuning sets help a great deal.
- A GBDT on token features is cheap on CPU and fits the about 1.1k real charts we have, since 20 or so tokens per chart gives thousands of examples. It is a plausible replacement for hand tolerances, but our perfect-text role logic already reaches 95.1%, so it would address a smaller gap than text finding.

### Gaps
- No source compares a GBDT or similar small model against neural models on ICPR22 with the same input. No feature-importance or ablation by modality on real charts was found.
- ABC's scores and exact feature list were not verified from the 2019 paper.

## How do winning axis-analysis systems associate tick labels with tick marks?

### Takeaway
Association appears to be the easy part: the only documented method from the top two in 2022 is rule-based nearest matching, and it finished in a technical tie. The systems differ in how they localise ticks, as objects or as key-points.

### Cited Findings
- Task 4 requires localising tick marks on both axes and linking them to labels, called critical for mapping pixel space to chart space — [ICPR 2022 paper excerpt](https://www.researchgate.net/publication/365869788_ICPR_2022_Challenge_on_Harvesting_Raw_Tables_from_Infographics_CHART-Infographics) [E].
- UB-ChartAnalysis used "a rule based method (nearest matching)" for tick mark and tick label association in Task 4 — [ICPR 2022 paper excerpt](https://www.researchgate.net/publication/365869788_ICPR_2022_Challenge_on_Harvesting_Raw_Tables_from_Infographics_CHART-Infographics) [E].
- The two 2022 submissions differed by 0.6%: "the method that treats tick marks as objects has higher recall, and the one that treats them as key-points has higher precision. We consider this a technical tie." — [ICPR 2022 paper excerpt](https://www.researchgate.net/publication/365869788_ICPR_2022_Challenge_on_Harvesting_Raw_Tables_from_Infographics_CHART-Infographics) [E].
- Kaggle 20th place took tick coordinates from the nearest chart-box point to each label centre — [20th place write-up](https://www.kaggle.com/competitions/benetech-making-graphs-accessible/writeups/want-to-be-competition-expert-20th-place-solution-) [E].
- Kaggle 8th place detected tick marks and points at the same time to raise accuracy — [YumeNeko summary](https://zenn.dev/yume_neko/articles/f31c3118e926ce) [F].
- Kaggle 3rd place used CACHED for ticks and labels, read axis labels, and interpolated, with linear regression for scatter values. For dot plots it clustered points and mapped them to detected x-labels — [TheoViel/kaggle_benetech](https://github.com/TheoViel/kaggle_benetech) [F].
- CACHED found joint x/y categories easier and separated axes later by post-processing, because x and y are defined semantically rather than by position — [CACHED](https://arxiv.org/pdf/2305.04151) [R].

### Inferences
- Comparing the excerpt with the leaderboard, UB-ChartAnalysis (higher recall, 0.915 vs 0.908) is probably the object-based system and IIIT CVIT (higher precision, 0.911 vs 0.893) the key-point one. The excerpt does not name them, so this is inferred.
- I found no evidence of Hungarian or learned assignment in any winning system. A simple nearest rule with validity gating looks sufficient, and effort is better spent on tick and label localisation. This fits our own result that shifting the fit onto tick marks fixed most scale misses.
- Because Task 4 is given text and x means the independent variable, the 0.91-0.96 results include axis assignment but not the OCR failures that dominate our held-out gap.

### Gaps
- IIIT CVIT's and DeepBlueAI's actual association method was not found, nor any Task 4 method from ICDAR 2019 or ICPR 2020. The system-description sections of the overview papers could not be opened.
- The tick mark and label logic in the 3rd place code was not read: `gh` is not installed here and the raw README path returned 404.

## Kaggle Benetech (2023): top solutions, non-VLM results, handling of extracted charts

### Takeaway
All of the top 6 used a Pix2Struct-family VLM for at least bar and line charts. The best solutions classified as detection plus OCR were 7th and 8th at about 0.67 private, 0.05 behind the winner's 0.72. Those are series-extraction scores on a scatter-heavy private set, not axis scores.

### Cited Findings

**Competition and data**
- 608 teams over three months, top score 0.88 public and 0.72 private. Most leading entries used DePlot or MatCha, many adding object detection for scatter — [Benetech](https://benetech.org/unlocking-stem-learning-using-ai-to-make-graphs-more-accessible/) [F].
- About 60,000 training images: about 1,000 extracted, about 59,000 synthetic. The test set is entirely extracted. Public shares a source with the extracted training images, private comes from a different source — [YumeNeko deck](https://speakerdeck.com/yumeneko/benetechkonpecan-zhan-ji) [F].
- Private had a very different chart-type distribution, with scatter around 50%, estimated by LB probing rather than officially stated — [YumeNeko summary](https://zenn.dev/yume_neko/articles/f31c3118e926ce) [F].
- A wrong number of series items scores 0 for that series — [YumeNeko summary](https://zenn.dev/yume_neko/articles/f31c3118e926ce) [F].

**Final standings and method class**

Scores from [clist.by standings](https://clist.by/standings/benetech-making-graphs-accessible-computer-vision-education-image-primary-and-secondary-schools-41885329/) [F], rounded to 2 decimals; rank 1's 0.72 matches Benetech's private figure. Classes from the [YumeNeko summary](https://zenn.dev/yume_neko/articles/f31c3118e926ce) [F].

| Rank | Team | Private | Class | Scope for us |
|---|---|---|---|---|
| 1 | YumeNeko | 0.72 | Hybrid | VLM, out of scope except scatter detection |
| 2 | Hallstatt | 0.71 | E2E | VLM, out of scope |
| 3 | CamemBert | 0.71 | Hybrid | VLM for bar and line; scatter and dot in scope |
| 4 | monnu & someya | 0.69 | Hybrid | VLM, partly in scope |
| 5 | QALN | 0.68 | Hybrid | VLM, partly in scope |
| 6 | DD | 0.68 | E2E | VLM, out of scope |
| 7 | Thanh Hau Nguyen | 0.67 | Detection+OCR | In scope |
| 8 | YujiAriyasu | 0.67 | Detection+OCR | In scope |
| 13 | The Nam | 0.60 | Detection+OCR | In scope, uses PaddleOCR |
| 14 | penguin46 | 0.60 | Hybrid | Partly in scope |
| 20 | want to be competition expert | 0.53 | YOLOv7 + EasyOCR | In scope |

**OUT OF SCOPE (VLM), for comparison**
- 1st: type classifier, then a Pix2Struct model per type for bar, line and dot, and detection plus OCR for scatter — [YumeNeko deck](https://speakerdeck.com/yumeneko/benetechkonpecan-zhan-ji) [F]. Its scatter "OCR" was a fine-tuned DePlot with a changed prompt, reported as nearly 100% accurate and better than EasyOCR and a rule-based approach — [YumeNeko deck](https://speakerdeck.com/yumeneko/benetechkonpecan-zhan-ji) [F].
- 2nd: `google/matcha-base`, trained first on a large synthetic set, then with over-sampled extracted plots, as separate scatter and non-scatter models. Extra data included `mga_icdar` — [rbiswasfc/benetech-mga](https://github.com/rbiswasfc/benetech-mga) [F]. Benetech integrated this into PageAI — [Benetech](https://benetech.org/unlocking-stem-learning-using-ai-to-make-graphs-more-accessible/) [F].
- 3rd: MatCha for line and bar charts — [TheoViel/kaggle_benetech](https://github.com/TheoViel/kaggle_benetech) [F].
- 4th: DePlot for bar, line and dot. For scatter, YOLOX plot area at 640×640, YOLOX points at 960×960, and MatCha for axis min/max — [4th place deck](https://speakerdeck.com/k951286/kaggle-benetechkonpezhen-rifan-ri) [F].
- 6th: E2E model, with a U-Net counting points and adjusting E2E output when counts disagree — [YumeNeko summary](https://zenn.dev/yume_neko/articles/f31c3118e926ce) [F].

**IN SCOPE (no VLM in the stated stack)**
- 3rd place scatter and dot: YOLOX markers, CACHED for ticks and labels, TrOCR for OCR, GeM pooling, linear regression, and visual-similarity retrieval of missed detections — [TheoViel/kaggle_benetech](https://github.com/TheoViel/kaggle_benetech) [F].
- 7th: labels detected as polygons because they can be diagonal, semantic segmentation for lines, and segmentation to decide whether a vertical bar chart is a histogram — [YumeNeko summary](https://zenn.dev/yume_neko/articles/f31c3118e926ce) [F]. The thread title says "no external data" — [Kaggle discussion list](https://www.kaggle.com/competitions/benetech-making-graphs-accessible/discussion) [E].
- 8th: detected tick marks and points together — [YumeNeko summary](https://zenn.dev/yume_neko/articles/f31c3118e926ce) [F].
- 13th: PaddleOCR PP-OCRv3. A MobileNetV3-DBNet text detector was fine-tuned on competition data with word-group-level targets from the JSON ground truth, the pretrained recogniser was kept, and the default mask-to-quad post-processing was changed because it could output triangles — [13th place write-up](https://kaggle.com/competitions/benetech-making-graphs-accessible/discussion/418321) [E].
- 20th: YOLOv7-X for x labels, y labels, chart box and data points, with the detector also classifying chart type. EasyOCR was trained as ResNet plus BiLSTM with CTC. Adding the ICPR 2022 CHART data raised OCR accuracy from about 84% to 89%. A segmentation model for labels gave many false negatives, so boxes were used instead — [20th place write-up](https://www.kaggle.com/competitions/benetech-making-graphs-accessible/writeups/want-to-be-competition-expert-20th-place-solution-) [E].

**Handling extracted charts**
- Aspect-preserving resize instead of square, public LB 0.51 to 0.53. Adding annotated ICDAR data, 0.53 to 0.58. Making synthetic charts look extracted plus unannotated ICDAR data, 0.73 to 0.78. Per-type fine-tuning, 0.78 to 0.81 — [YumeNeko deck](https://speakerdeck.com/yumeneko/benetechkonpecan-zhan-ji) [F].
- Generated images are simpler than extracted ones, per error analysis — [YumeNeko deck](https://speakerdeck.com/yumeneko/benetechkonpecan-zhan-ji) [F].
- ICDAR was the most used external source, with Wikipedia Commons and PubMed also used. Unlabelled data was pseudo-labelled then hand-corrected — [YumeNeko summary](https://zenn.dev/yume_neko/articles/f31c3118e926ce) [F].
- For scatter, about 500 images were hand-labelled and about 10,000 generated images were semi-automatically labelled and checked by eye — [YumeNeko deck](https://speakerdeck.com/yumeneko/benetechkonpecan-zhan-ji) [F].
- Adding Adobe synthetic training data lowered CACHED's detection on real charts, attributed to uniform rendering, in a PMC setting rather than Benetech — [CACHED](https://arxiv.org/pdf/2305.04151) [R].

**Source conflicts**
- 2nd place is described as DePlot in the [4th place deck](https://speakerdeck.com/k951286/kaggle-benetechkonpezhen-rifan-ri) [F] but as `google/matcha-base` in its own [repository](https://github.com/rbiswasfc/benetech-mga) [F]. The repository is the primary source.
- YumeNeko's deck says the rank fell to 8th on the last day without saying which leaderboard, while the deck summary reads as not having won — [YumeNeko deck](https://speakerdeck.com/yumeneko/benetechkonpecan-zhan-ji) [F]. [Benetech](https://benetech.org/unlocking-stem-learning-using-ai-to-make-graphs-more-accessible/) [F] and [clist](https://clist.by/standings/benetech-making-graphs-accessible-computer-vision-education-image-primary-and-secondary-schools-41885329/) [F] both list YumeNeko 1st. Most likely 8th was public LB before the private shake-up, but that is my reading.

### Inferences
- The drop from 0.88 to 0.72 shows same-source validation can flatter badly, though the scatter share also shifted, so it is not a pure text-domain effect. Our held-out split resembles Kaggle "public" (same source as training). Our 76.8% may not hold on charts from another publisher.
- Detection plus OCR was competitive with far less machinery: 0.67 against 0.72, on a set where E2E models were weak on scatter. It cannot be read as a bar and line result, and our task is axes only.
- Top Kaggle teams spent effort on domain-matching data rather than exotic heads. For us this argues for training any text detector on extracted-like charts.
- TrOCR and DePlot-as-OCR both suggest chart text benefits from context-aware recognisers, but TrOCR is heavier on CPU and our recogniser is already measured as adequate.

### Gaps
- The bodies of the 1st, 3rd, 7th and 8th place write-ups were not readable, so 7th and 8th being VLM-free rests on the winner's classification and was not confirmed independently. 13th and 20th rest on search excerpts.
- The exact Benetech metric formula was not verified. The Kaggle Evaluation page rendered empty.
- Per-chart-type private scores for bar and line were not found, so no bar and line non-VLM score can be given.
- No top solution was found reporting axis-only accuracy, so no direct comparison to both-axes-clean exists.

## What ground-truth quality issues have been reported?

### Takeaway
I found no formal annotation-error rate for UB PMC or Benetech. Reported problems are structural: semantic axis definitions, joint labels, box quirks, low synthetic variance. Our own measured Benetech issues are more specific than anything public I could reach.

### Cited Findings

**UB PMC**
- Annotation is semi-automatic with human input, and limited to CC-BY images — [ICPR 2020 site](https://chartinfo.github.io/index_2020.html) [F]; [ICPR 2022 site](https://chartinfo.github.io/index_2022.html) [F].
- Axis objects are labelled jointly with no x/y separation, and x and y are defined by semantics (independent versus dependent) rather than position, so CACHED refined categories for its experiments — [CACHED](https://arxiv.org/pdf/2305.04151) [R]. The task definition confirms x is not necessarily horizontal — [tasks_2022](https://chartinfo.github.io/tasks_2022.html) [F].
- Some text boxes have negative coordinates at the image edge, clamped to zero by Kim et al. Only some samples have all fields, which limits role experiments to line, scatter, box and bar charts — [Kim et al.](https://arxiv.org/pdf/2402.14579) [R].
- Text elements can span more than one line, which caused character-deletion augmentation to damage neighbouring lines — [Kim et al.](https://arxiv.org/pdf/2402.14579) [R].
- Annotation effort limits sample count: 5,614 images for element detection and 22,924 for classification per CACHED — [CACHED](https://arxiv.org/pdf/2305.04151) [R]. Kim reports 5,823 train, 647 validation and 381 test images for role work — [Kim Table 2](https://arxiv.org/pdf/2402.14579) [R]. The counts differ and I could not reconcile them.
- Another paper reports 22,923 train and 13,260 test images across 15 types, and that labels had to be supplemented manually by two annotators where unavailable — [Evaluating Compliance...](https://arxiv.org/pdf/2506.19825) [E].

**Adobe Synth**
- Near-100% competition results indicate limited data variance — [CACHED](https://arxiv.org/pdf/2305.04151) [R].

**Benetech**
- Usable high-quality real-world data was scarce — [Benetech](https://benetech.org/unlocking-stem-learning-using-ai-to-make-graphs-more-accessible/) [F].
- Internal, not published: `values-type` is unreliable on horizontal bars, where `axes.x-axis.ticks` holds categories while it says numerical — [project memory](/home/alexis/.claude/projects/-home-alexis-Desktop-work-Sci-Fi-Parser/memory/benetech-annotation-quirks.md).
- Internal, not published: truth text has typos and format changes ("Gutemala", "recelve", "Idelogy", "Verus", 4K as 4000, dropped parentheses and minus), about 12 of 85 dev failures — [project memory](/home/alexis/.claude/projects/-home-alexis-Desktop-work-Sci-Fi-Parser/memory/axis-recognition-findings.md).

### Inferences
- Both benchmarks need tolerant scoring to reflect real capability. Our strict and tolerant scores differ enough that any quoted number should state which is used.
- Benetech's tick and text polygons are usable as detection targets, as 13th place did, but typo noise affects recognition training more than detection training.

### Gaps
- I found no public Benetech annotation-error report. Searches returned nothing relevant, and Kaggle threads could not be opened, so this is an access limit and not evidence of absence.
- The CHART-Info 2024 dataset paper could not be opened ([Springer](https://link.springer.com/chapter/10.1007/978-3-031-78495-8_19), login redirect; ResearchGate, 403). It may describe corrections.
- The ICPR overview papers may report annotation issues that I could not read.

## Which ideas carry over to our pipeline?

### Takeaway
Our gap (76.8% against 95.1% with perfect text) sits in text finding and grouping, which competition Tasks 3 and 4 skip by supplying ground-truth text. The most transferable idea is therefore from Kaggle: fine-tune a light text detector at label-block level on real charts. Role and association ideas are lower priority.

### Cited Findings
- Context from the brief: Benetech extracted bar and line charts about 512 px wide, CPU-only PP-OCRv6, recognition 94.3% on correct crops, held-out both-axes-clean 76.8%, 95.1% with perfect text.
- Project measurements: PP-OCRv6_medium_rec is already the best recogniser tested, the largest held-out bucket is label misread or partial, and one-off wrap rules transfer poorly from dev to held-out — [project memory](/home/alexis/.claude/projects/-home-alexis-Desktop-work-Sci-Fi-Parser/memory/axis-recognition-findings.md).
- Fine-tuned detector with pretrained recogniser and fixed quad post-processing, at 13th place — [13th place write-up](https://kaggle.com/competitions/benetech-making-graphs-accessible/discussion/418321) [E].
- 20 token features with GBDT — [Kim et al.](https://arxiv.org/pdf/2402.14579) [R].

### Inferences
All of these are proposals, none measured on our data. Ordered by likely value:
1. **Fine-tune Paddle's text detector on extracted charts.** Target Benetech text polygons at label-block level, keep the recogniser. This directly attacks merged and partial labels instead of adding more split rules. It uses the same recipe as 13th place and keeps CPU inference. Training may need a GPU elsewhere, since Paddle is CPU-only here. Split strictly by the existing hash split.
2. **Polygon or rotated-box detection for diagonal labels,** as 7th place did, which could replace part of the separate −45° and −90° passes and reduce OCR time.
3. **GBDT on token features as a role or band-membership scorer,** using ABC's feature families plus Paddle confidence. Target the remaining role errors: axis titles in the band and corner `0` assignment. A learned model may generalise better than wrap rules, which is testable on held-out. Value is capped by the 95.1% oracle.
4. **Keep association simple.** Nearest matching tied for first in 2022. Do not build assignment solvers. Keep investing in tick localisation, consistent with the `ticks.py` result.
5. **Add a Task-4-style soft per-tick F** alongside both-clean, and a Task-2-style text score, to allow comparison with literature.
6. **Test generalisation by source.** If real charts from another source can be labelled, even about 80 charts gives a private-style check. Kaggle's public-to-private drop is the warning.
7. **Do not swap recognisers.** EasyOCR's 89% and DePlot's "nearly 100%" are different metrics, and project measurements have already ruled out a Paddle swap. DePlot-as-OCR is out of scope, but it is the comparison point if a VLM is ever used for label text.

### Gaps
- No competition system is reported on images as small as ours, so the benefit of a fine-tuned detector at about 512 px width is unknown until tested. PMC image size statistics were not checked.
- No source quantifies how much detector fine-tuning changed the 13th place result.
