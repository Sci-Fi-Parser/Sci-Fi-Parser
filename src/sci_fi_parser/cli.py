import argparse
from pathlib import Path

from sci_fi_parser.api import parse_folder


def cli_parse_folder():
    parser = argparse.ArgumentParser(
        prog="scifi-parser",
        description="Extract chart data from PDFs.",
    )

    parser.add_argument(
        "input",
        help="PDF file or directory of PDFs",
    )

    parser.add_argument(
        "-o",
        "--output",
        default="output",
        help="Output directory",
    )

    parser.add_argument(
        "--no-classify",
        action="store_true",
    )

    parser.add_argument(
        "--no-ocr",
        action="store_true",
    )

    parser.add_argument(
        "--no-vlm",
        action="store_true",
    )

    parser.add_argument(
        "--skip-confident",
        action="store_true",
        help="Skip the VLM for charts the CV stage is confident about",
    )

    parser.add_argument(
        "--vlm-fallback-only",
        action="store_true",
        help="Call the VLM only for charts CV failed to read; keep CV results otherwise",
    )

    args = parser.parse_args()

    input_path = Path(args.input)

    kwargs = {
        "output_dir": args.output,
        "classify": not args.no_classify,
        "ocr": not args.no_ocr,
        "vlm": not args.no_vlm,
        "skip_confident_charts": args.skip_confident,
        "vlm_fallback_only": args.vlm_fallback_only,
    }

    result = parse_folder(
        input_path,
        **kwargs,
    )

    print("\nFinished.")
    print(result.summary())
