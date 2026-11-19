# Object detection

The OCR/CV stage adds structured evidence to bar, line and pie chart images before they are sent to the VLM. `start_ocr` in `detection_pipeline.py` is the entry point. PaddleOCR output is normalized into typed tokens, bar charts receive initial rectangle candidates, and `axis_analysis.py` infers axis-label roles and the value-axis calibration. The raw result is stored for debugging, while a compact JSON representation is appended to the VLM prompt. For line and pie charts the stage also produces its own answer (`cv_result`), which the VLM is asked to repair rather than to redo, or which is stored as is when `skip_confident` is on and the answer checks itself.

## Weaknesses and future work

- A numeric token at the bottom-left can initially belong to both X- and Y-axis candidates. The current resolver assigns a shared endpoint to the Y-axis and removes it from the X-axis evidence. This is usually suitable for bar charts, but can be wrong for line charts when the first X value or point is close to the Y-axis. Line-point geometry should eventually participate in this decision.
- Bar detection selects either a saturation mask or a grayscale mask for the whole image. It cannot combine candidates from both, so low-saturation, light, or low-contrast bars can be treated as background, especially when a chart mixes chromatic and achromatic bars.
- Initial bar candidates are not yet plot-filtered or interpreted as grouped, stacked, or touching bars. The detected bar count and confidence-gated calibrated values could later be compared with the VLM result to flag likely extraction errors. Currently OCR/CV is only provided before VLM inference; there is no post-extraction consistency check.
- The content and representation of OCR/CV evidence in the VLM context need further A/B benchmarking. Comparisons should include no context, selected evidence, and the full structured JSON, and should measure both improvements and cases where incorrect OCR/CV evidence harms the result.
- Calibration currently assumes an ordinary linear Y-axis. Logarithmic and reversed axes are unsupported.

Changes to object detection should be made carefully. The masks, rejected candidates, role assignments, calibration, and combined debug overlays should be reviewed visually, and OCR/CV component benchmarks plus the end-to-end VLM benchmark should be compared before accepting a change.

## Line charts

After the axes, `computer_vision/plot_region.py` finds the plot box, and the drawn lines are traced inside it.

- One series: `line_series.py` chains ink components into a trace and `series_points.py` reads a point at each x label (`stage.line_series`). Measured on the real Benetech line charts, which all have one series.
- Several series: `multi_series.py` clusters the ink by colour and finds each series as the best path through the ink of its colour, one at a time; black-and-white charts, whose lines differ by dash pattern, are peeled the same way from one grey class. Two lines peeled from one class can each be continued as the other where they meet, so afterwards each pair is untangled: where two paths meet, their tails are exchanged if that lets both keep the shade of grey they had before. `chart_series.py` then reads each line's points, pairs the end values printed beside the lines (or inside legend entries) with the lines by height, shifts the value scale by what those pairs say, and names each series from the legend (`stage.series`). A chart with two or more traced lines uses this path; otherwise `stage.series` is empty.

A multi-series chart counts as verified, and can skip the VLM, when every line has a legend name and its measured end agrees with the printed end value (`series_verified`).

## Pie charts

`computer_vision/pie.py` reads every label with its printed share from the OCR text and measures the slices on the drawing (colour runs around rings inside the pie). The printed shares are the data; the drawing is the check: shares must add up to 100, or match the slices in proportion, and each needs a drawn slice of its size (`stage.pie.verified`). When the shares are printed on the slices and the labels stand in a legend of colour swatches, each share goes to the slice it is printed on and each label to the slice of its swatch's colour; this is only done when the key is complete and unambiguous. A pie with no text in the image has only its measured shares (`stage.pie.drawn_shares`); its labels are in the document around it, and are taken from there when the caller passes that text as hints (below). A pie chart has no axes, so role inference abstains.

## Bar charts that print their values

`computer_vision/labelled_bars.py` reads horizontal bar charts made of rows of a label, a bar and the bar's percentage (sector and state allocations), which have no value axis. Each row's label and printed value are paired from the text, and the inked length between them is the bar. The chart is verified when the bars are as long as their values say at one pixels-per-point factor (`stage.labelled_bars`). The upright form of the same chart (value above each bar, label under it) is read by columns, and only reported when the bar heights confirm it, because an axis's tick labels can otherwise pass for values. Bar charts with a value axis keep the axis evidence and are left to the VLM for their values.

## Hints

`start_ocr`, `extract_ocr_data` and `analyze_ocr_cv` take optional `hints`: any text found around a chart in its document, such as a caption, the lines before and after the image, or a table beside it (for the first two, by image ID). Nothing depends on them and no source is assumed; the caller passes what it has.

- A pie without labels of its own takes label and share pairs stated in the hints (lines or table rows with one percentage each), but only when those shares are the ones drawn: as many as the slices, each with a slice of its size. Hints about something else do not fit and are ignored.
- For every chart type the hints go to the model with the rest of the evidence (`text_around_chart`, cut to 1,500 characters), for names the chart does not print.

Line and bar reading do not use hints themselves. Using the initial investment that the text states ("growth of $10,000") to anchor the value scale at the lines' start was measured and made end values worse, because the start of the lines is where they are hardest to read.

## Not covered

- Lines of the same colour and style that coincide over most of their length are found as one series.
- A series drawn as a filled area is not traced as a line.
- Black-and-white series are named by matching dash pattern and stroke to the legend samples, which is the weakest of the naming rules; letter codes and printed end values are preferred when the chart has them.
- Pies that print no shares, and bars read off a value axis, are still left to the VLM.
