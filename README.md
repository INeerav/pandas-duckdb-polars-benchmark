# Pandas vs DuckDB vs Polars — Benchmark

10 complex aggregations on real-world NYC Yellow Taxi data (~20M rows).
Measures wall time and memory (RSS delta) per operation.

## Aggregations tested

| # | Type | Operation |
|---|---|---|
| 1 | Simple | Revenue by payment type |
| 2 | Simple | Hourly trip volume + avg fare |
| 3 | Filter | Long trips (>10 miles) by rate code |
| 4 | Simple | Top 20 pickup locations by revenue |
| 5 | Multi | Monthly revenue by vendor |
| 6 | Filter | Peak vs off-peak comparison |
| 7 | Multi | Top 50 corridors multi-metric |
| 8 | Join | Above/below zone average fare |
| 9 | Window | Top 5 zones per hour (DENSE_RANK) |
| 10 | Rolling | 7-day rolling trips + revenue |

## Results (NYC Taxi 2024 H1, ~20M rows)

| Engine | Total Time | Memory Pattern |
|---|---|---|
| Pandas | 9.2s | Peaks at 7.6GB on joins |
| Polars | 3.8s | Spikes on filter intermediates |
| DuckDB | **1.7s** | Flat — queries run outside Python heap |

## Setup

```bash
pip install -r requirements.txt
python src/download_nyc_taxi.py   # ~500MB download
python main.py
```

## Structure

```
benchmark-data-tools/
  src/
    benchmark_nyc_pandas.py   # Pandas engine
    benchmark_nyc_duckdb.py   # DuckDB engine
    benchmark_nyc_polars.py   # Polars engine
    benchmark_nyc_all.py      # Orchestrator — runs all 3, prints table
    download_nyc_taxi.py      # Data downloader
    generate_data.py          # 10M synthetic data generator
  data/                       # gitignored — run download script
  output/                     # gitignored — parquet results land here
  main.py
  requirements.txt
```

## Key findings

- **DuckDB** wins on joins, windows, top-N — SQL planner avoids materialising intermediates
- **Polars** wins on simple groupbys and rolling — Rust vectorisation is fast but holds filter buffers
- **Pandas** loses on complex ops; join peaked at 7.6GB Python heap
- NumPy is not needed — Polars and DuckDB cover all conditional and math operations natively
