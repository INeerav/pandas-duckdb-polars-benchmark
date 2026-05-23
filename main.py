"""
Benchmark runner — Pandas vs DuckDB vs Polars

Usage:
    python main.py                  # run NYC Taxi benchmark (default)
    python main.py --dataset nyc    # NYC Yellow Taxi 2024 H1 (~20M rows)
    python main.py --dataset synthetic  # 10M synthetic rows

Data setup:
    python src/download_nyc_taxi.py   # downloads ~500MB of parquet files
    python src/generate_data.py       # generates 10M synthetic rows
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))


def run_nyc():
    import benchmark_nyc_all
    benchmark_nyc_all.run()


def run_synthetic():
    import benchmark_all
    benchmark_all.run()


def main():
    parser = argparse.ArgumentParser(description="Pandas vs DuckDB vs Polars benchmark")
    parser.add_argument(
        "--dataset",
        choices=["nyc", "synthetic"],
        default="nyc",
        help="Dataset to benchmark (default: nyc)",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download NYC Taxi data before running",
    )
    args = parser.parse_args()

    if args.download:
        import download_nyc_taxi
        download_nyc_taxi.download()

    if args.dataset == "nyc":
        run_nyc()
    else:
        run_synthetic()


if __name__ == "__main__":
    main()
