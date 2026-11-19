"""Labelling guidelines shown in the labelling tool (spec section 4.4).

``GUIDELINE_VERSION`` is stamped into every per-chart label file so labels made
under different guideline versions can be told apart later.
"""

GUIDELINE_VERSION = 1

GUIDELINES_TEXT = """\
1. One box per text line. A label wrapped over two lines gets two boxes.
2. Box every legible text: tick labels, axis titles, chart titles, legend entries, data \
labels, notes, footnotes, source lines. Not legend swatches, not markers.
3. Separate labels get separate boxes, even when they touch: "Jan Feb Mar" as three ticks \
is three boxes. One phrase on one line is one box ("Wave 1", "S&P 500 Index", "$10,000", \
"-2.5%").
4. The box follows the text baseline angle and is tight (use F).
5. Transcribe exactly as printed: keep typos, case, signs, currency and percent symbols. \
Superscripts are written inline with ^ ("10^3").
6. Illegible text, logos and decorative text: one box, marked ignore (I).
7. When unsure whether two pieces are one label or two: separate if they are different \
ticks or legend entries, otherwise one."""


def guidelines_payload() -> dict:
    """The JSON body served to the UI for the guidelines overlay."""

    return {"version": GUIDELINE_VERSION, "text": GUIDELINES_TEXT}
