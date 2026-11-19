"""Render rotated annotated polygons through the pipeline's crop routine and recognise them.

Spec step 0.2: before relying on the crop routine of the installed paddleocr/paddlex
pipeline for oracle-det, render 20 crops of rotated polygons (45° and 90° labels) and
check that they read upright, and confirm Benetech's polygon point order on the samples.

Writes one PNG per crop and a ``report.json`` under the output directory::

    uv run python scripts/check_oracle_det_crops.py \
        --data train_data/benetech_raw/train -o reports/detector/step0/crops
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sci_fi_parser.benchmark import axes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=Path("train_data/benetech_raw/train"))
    parser.add_argument("-o", "--out", type=Path, default=Path("reports/detector/step0/crops"))
    parser.add_argument("--split", choices=("dev", "test", "all"), default="dev")
    parser.add_argument("--per-angle", type=int, default=10, help="crops per angle class (45° and 90°)")
    args = parser.parse_args()
    report = axes.render_rotated_crops(args.data, args.out, split=args.split, per_angle=args.per_angle)
    summary = {key: value for key, value in report.items() if key != "entries"}
    print(json.dumps(summary, indent=2))
    for entry in report["entries"]:
        print(
            f"{entry['file']}: annotated={entry['annotated']!r} recognised={entry['recognised']!r} "
            f"exact={entry['exact']} tolerant={entry['tolerant']} score={entry['score']:.3f}"
        )


if __name__ == "__main__":
    main()
