"""Run all 3 engines on NYC Taxi data, print combined results table."""
import sys, time
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import benchmark_nyc_pandas as bpd
import benchmark_nyc_duckdb as bdb
import benchmark_nyc_polars as bpl

AGGS = [f"agg{i:02d}" for i in range(1, 11)]
AGG_LABELS = {
    "agg01": "Revenue by payment type",
    "agg02": "Hourly trip volume + fare",
    "agg03": "Filter: long trips by rate code",
    "agg04": "Top 20 pickup locations",
    "agg05": "Monthly revenue by vendor",
    "agg06": "Peak vs off-peak comparison",
    "agg07": "Top 50 corridors multi-metric",
    "agg08": "Join: above/below zone avg fare",
    "agg09": "Window: top 5 zones per hour",
    "agg10": "Rolling 7-day trips + revenue",
}
COMPLEXITY = {
    "agg01":"Simple", "agg02":"Simple", "agg03":"Filter",
    "agg04":"Simple", "agg05":"Multi",  "agg06":"Filter",
    "agg07":"Multi",  "agg08":"Join",   "agg09":"Window",
    "agg10":"Rolling",
}
OUT = Path(__file__).parent.parent / "output"

def winner(vals, engines):
    return engines[[*vals].index(min(vals))]

def run():
    print("\n" + "="*70)
    print("  NYC TAXI BENCHMARK — Pandas vs DuckDB vs Polars  [~18M rows]")
    print("="*70 + "\n")

    t0 = time.perf_counter()
    pd_r  = bpd.main()
    ddb_r = bdb.main()
    pl_r  = bpl.main()
    wall  = time.perf_counter() - t0

    engines = ["Pandas","DuckDB","Polars"]

    print("\n" + "="*70)
    print("  COMBINED RESULTS — TIME (s) + MEMORY RSS Δ (MB)")
    print("="*70)

    hdr = (f"\n{'#':<4} {'Aggregation':<34} {'Type':<8}"
           f" {'Pd(s)':>7} {'Pd(MB)':>8}"
           f" {'Db(s)':>7} {'Db(MB)':>8}"
           f" {'Pl(s)':>7} {'Pl(MB)':>8}"
           f"  {'Fastest':<8} LowMem")
    print(hdr)
    print("-" * len(hdr))

    rows = []
    for i, agg in enumerate(AGGS, 1):
        pd_t, pd_m  = pd_r[agg][0],  pd_r[agg][1]
        db_t, db_m  = ddb_r[agg][0], ddb_r[agg][1]
        pl_t, pl_m  = pl_r[agg][0],  pl_r[agg][1]
        fastest = winner([pd_t,db_t,pl_t], engines)
        lowmem  = winner([abs(pd_m),abs(db_m),abs(pl_m)], engines)
        print(f"{i:<4} {AGG_LABELS[agg]:<34} {COMPLEXITY[agg]:<8}"
              f" {pd_t:>7.3f} {pd_m:>8.1f}"
              f" {db_t:>7.3f} {db_m:>8.1f}"
              f" {pl_t:>7.3f} {pl_m:>8.1f}"
              f"  {fastest:<8} {lowmem}")
        rows.append({
            "agg":agg, "label":AGG_LABELS[agg], "type":COMPLEXITY[agg],
            "pandas_time_s":pd_t,  "pandas_mem_mb":pd_m,
            "duckdb_time_s":db_t,  "duckdb_mem_mb":db_m,
            "polars_time_s":pl_t,  "polars_mem_mb":pl_m,
            "fastest":fastest, "lowest_mem":lowmem,
        })

    pd_tt  = sum(pd_r[a][0]  for a in AGGS)
    db_tt  = sum(ddb_r[a][0] for a in AGGS)
    pl_tt  = sum(pl_r[a][0]  for a in AGGS)
    pd_tm  = sum(pd_r[a][1]  for a in AGGS)
    db_tm  = sum(ddb_r[a][1] for a in AGGS)
    pl_tm  = sum(pl_r[a][1]  for a in AGGS)
    print("-" * len(hdr))
    print(f"{'':4} {'TOTAL':<34} {'':8}"
          f" {pd_tt:>7.3f} {pd_tm:>8.1f}"
          f" {db_tt:>7.3f} {db_tm:>8.1f}"
          f" {pl_tt:>7.3f} {pl_tm:>8.1f}"
          f"  {winner([pd_tt,db_tt,pl_tt],engines):<8} {winner([abs(pd_tm),abs(db_tm),abs(pl_tm)],engines)}")

    print(f"\n  Pd=Pandas  Db=DuckDB  Pl=Polars  |  Total wall time: {wall:.1f}s\n")

    report = pd.DataFrame(rows)
    report.to_csv(OUT/"benchmark_nyc_results.csv", index=False)
    print(f"  Report saved → {OUT/'benchmark_nyc_results.csv'}")

if __name__ == "__main__":
    run()
