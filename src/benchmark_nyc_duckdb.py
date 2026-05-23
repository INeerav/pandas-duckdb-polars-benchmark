"""DuckDB — NYC Taxi benchmark, 10 complex aggregations."""
import duckdb
import tracemalloc, time, psutil, os
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "data" / "nyc_taxi"
OUT      = Path(__file__).parent.parent / "output"
OUT.mkdir(exist_ok=True)

def mem_mb():
    return psutil.Process(os.getpid()).memory_info().rss / 1e6

def run_agg(label, con, sql):
    tracemalloc.start()
    mb0 = mem_mb(); t0 = time.perf_counter()
    result = con.execute(sql).df()
    elapsed = time.perf_counter() - t0
    delta = mem_mb() - mb0
    _, peak = tracemalloc.get_traced_memory(); tracemalloc.stop()
    print(f"  [{label}]  {elapsed:.3f}s  |  RSS Δ {delta:+.1f} MB  |  peak {peak/1e6:.1f} MB")
    return result, elapsed, delta, peak/1e6

def main():
    print("=" * 60)
    print("  DUCKDB — NYC Yellow Taxi 2024 H1")
    print("=" * 60)

    con = duckdb.connect()
    glob = str(DATA_DIR / "*.parquet")
    t_load = time.perf_counter()
    con.execute(f"""
        CREATE VIEW txn AS
        SELECT *,
            CASE payment_type
                WHEN 1 THEN 'Credit card' WHEN 2 THEN 'Cash'
                WHEN 3 THEN 'No charge'   WHEN 4 THEN 'Dispute'
                ELSE 'Other' END AS payment_name,
            HOUR(tpep_pickup_datetime) AS pickup_hour,
            CAST(tpep_pickup_datetime AS DATE) AS pickup_date,
            strftime(tpep_pickup_datetime,'%Y-%m') AS pickup_month,
            (EPOCH(tpep_dropoff_datetime) - EPOCH(tpep_pickup_datetime)) / 60.0 AS trip_mins,
            CASE WHEN fare_amount > 0 THEN tip_amount / fare_amount * 100 ELSE 0 END AS tip_pct,
            HOUR(tpep_pickup_datetime) IN (7,8,9,17,18,19) AS is_peak
        FROM read_parquet('{glob}')
        WHERE fare_amount > 0 AND trip_distance > 0
          AND tpep_pickup_datetime IS NOT NULL
          AND passenger_count IS NOT NULL
          AND RatecodeID IS NOT NULL
    """)
    print(f"  View registered in {time.perf_counter()-t_load:.4f}s (lazy)\n")

    results = {}

    r, t, m, p = run_agg("AGG01 revenue_by_payment_type", con, """
        SELECT payment_name, SUM(total_amount) AS total_revenue,
               COUNT(*) AS trip_count, AVG(fare_amount) AS avg_fare
        FROM txn GROUP BY payment_name ORDER BY total_revenue DESC""")
    r.to_parquet(OUT/"duckdb_nyc_agg01.parquet",index=False); results["agg01"]=(t,m,p)

    r, t, m, p = run_agg("AGG02 hourly_trip_volume_fare", con, """
        SELECT pickup_hour, COUNT(*) AS trip_count,
               AVG(fare_amount) AS avg_fare, AVG(tip_pct) AS avg_tip_pct
        FROM txn GROUP BY pickup_hour ORDER BY pickup_hour""")
    r.to_parquet(OUT/"duckdb_nyc_agg02.parquet",index=False); results["agg02"]=(t,m,p)

    r, t, m, p = run_agg("AGG03 filter_long_trips_by_ratecode", con, """
        SELECT RatecodeID, COUNT(*) AS trip_count,
               AVG(fare_amount) AS avg_fare,
               AVG(trip_distance / NULLIF(trip_mins/60,0)) AS avg_speed,
               AVG(tip_pct) AS avg_tip_pct
        FROM txn WHERE trip_distance > 10 AND trip_mins > 0
        GROUP BY RatecodeID ORDER BY RatecodeID""")
    r.to_parquet(OUT/"duckdb_nyc_agg03.parquet",index=False); results["agg03"]=(t,m,p)

    r, t, m, p = run_agg("AGG04 top20_pickup_locations", con, """
        SELECT PULocationID, SUM(total_amount) AS total_revenue, COUNT(*) AS trip_count
        FROM txn GROUP BY PULocationID ORDER BY total_revenue DESC LIMIT 20""")
    r.to_parquet(OUT/"duckdb_nyc_agg04.parquet",index=False); results["agg04"]=(t,m,p)

    r, t, m, p = run_agg("AGG05 monthly_revenue_by_vendor", con, """
        SELECT pickup_month, VendorID,
               SUM(total_amount) AS total_revenue, COUNT(*) AS trips
        FROM txn GROUP BY pickup_month, VendorID ORDER BY pickup_month, VendorID""")
    r.to_parquet(OUT/"duckdb_nyc_agg05.parquet",index=False); results["agg05"]=(t,m,p)

    r, t, m, p = run_agg("AGG06 peak_vs_offpeak_comparison", con, """
        SELECT is_peak, COUNT(*) AS trips, SUM(total_amount) AS total_revenue,
               AVG(fare_amount) AS avg_fare, AVG(tip_pct) AS avg_tip_pct,
               AVG(trip_distance) AS avg_distance
        FROM txn GROUP BY is_peak""")
    r.to_parquet(OUT/"duckdb_nyc_agg06.parquet",index=False); results["agg06"]=(t,m,p)

    r, t, m, p = run_agg("AGG07 top50_corridors_multimet", con, """
        SELECT PULocationID, DOLocationID, COUNT(*) AS trips,
               AVG(fare_amount) AS avg_fare,
               AVG(trip_distance) AS avg_distance,
               AVG(trip_mins) AS avg_duration
        FROM txn GROUP BY PULocationID, DOLocationID
        ORDER BY trips DESC LIMIT 50""")
    r.to_parquet(OUT/"duckdb_nyc_agg07.parquet",index=False); results["agg07"]=(t,m,p)

    r, t, m, p = run_agg("AGG08 join_above_below_zone_avg", con, """
        WITH zone_avg AS (
            SELECT PULocationID, AVG(fare_amount) AS zone_avg_fare FROM txn GROUP BY PULocationID
        )
        SELECT t.PULocationID, (t.fare_amount > z.zone_avg_fare) AS above_avg,
               COUNT(*) AS trips, SUM(t.total_amount) AS total_revenue
        FROM txn t JOIN zone_avg z ON t.PULocationID = z.PULocationID
        GROUP BY t.PULocationID, above_avg ORDER BY t.PULocationID""")
    r.to_parquet(OUT/"duckdb_nyc_agg08.parquet",index=False); results["agg08"]=(t,m,p)

    r, t, m, p = run_agg("AGG09 window_top5_zones_per_hour", con, """
        SELECT * FROM (
            SELECT pickup_hour, PULocationID,
                   SUM(total_amount) AS hourly_revenue,
                   DENSE_RANK() OVER (PARTITION BY pickup_hour ORDER BY SUM(total_amount) DESC) AS rank_in_hour
            FROM txn GROUP BY pickup_hour, PULocationID
        ) WHERE rank_in_hour <= 5 ORDER BY pickup_hour, rank_in_hour""")
    r.to_parquet(OUT/"duckdb_nyc_agg09.parquet",index=False); results["agg09"]=(t,m,p)

    r, t, m, p = run_agg("AGG10 rolling_7day_trips_revenue", con, """
        SELECT pickup_date, trips, revenue,
               SUM(trips)   OVER (ORDER BY pickup_date ROWS BETWEEN 6 PRECEDING AND CURRENT ROW) AS rolling_7d_trips,
               SUM(revenue) OVER (ORDER BY pickup_date ROWS BETWEEN 6 PRECEDING AND CURRENT ROW) AS rolling_7d_revenue
        FROM (
            SELECT pickup_date, COUNT(*) AS trips, SUM(total_amount) AS revenue
            FROM txn GROUP BY pickup_date
        ) ORDER BY pickup_date""")
    r.to_parquet(OUT/"duckdb_nyc_agg10.parquet",index=False); results["agg10"]=(t,m,p)

    print(f"\n  TOTAL TIME: {sum(v[0] for v in results.values()):.3f}s")
    con.close()
    return results

if __name__ == "__main__":
    main()
