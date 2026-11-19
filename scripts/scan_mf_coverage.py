"""Run the mutual-funds chart coverage scan from the repo root.

Usage: scan_mf_coverage.py SAMPLE_DIR [SAMPLE_DIR ...] [--out DIR] [--jobs N]
"""

from sci_fi_parser.benchmark.coverage import main

if __name__ == "__main__":
    main()
