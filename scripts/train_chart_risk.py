"""Train the chart risk model (see ``sci_fi_parser.benchmark.train_chart_risk``).

Usage:
    uv run python scripts/train_chart_risk.py [--jobs 8] [--refresh]
"""

from __future__ import annotations

from sci_fi_parser.benchmark.train_chart_risk import main

if __name__ == "__main__":
    main()
