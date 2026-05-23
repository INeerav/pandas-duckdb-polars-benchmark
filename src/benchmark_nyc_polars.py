"""Polars — NYC Taxi benchmark, 10 complex aggregations."""
import polars as pl
import tracemalloc, time, psutil, os
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "data" / "nyc_taxi"
OUT      = Path(__file__).parent.parent / "output"
OUT.mkdir(exist_ok=True)

def mem_mb():
    return psutil.Process(os.getpid()).memory_info().rss / 1e6

def run_agg(label, fn):
    tracemalloc.start()
    mb0 = mem_mb(); t0 = time.perf_counter()
    result = fn()
    elapsed = time.perf_counter() - t0
    delta = mem_mb() - mb0
    _, peak = tracemalloc.get_traced_memory(); tracemalloc.stop()
    print(f"  [{label}]  {elapsed:.3f}s  |  RSS Δ {delta:+.1f} MB  |  peak {peak/1e6:.1f} MB")
    return result, elapsed, delta, peak/1e6

PAYMENT_MAP = {1:"Credit card",2:"Cash",3:"No charge",4:"Dispute",5:"Unknown",6:"Voided"}

def main():
    print("=" * 60)
    print("  POLARS — NYC Yellow Taxi 2024 H1")
    print("=" * 60)

    files = sorted(DATA_DIR.glob("*.parquet"))
    t_load = time.perf_counter()
    df = pl.concat([pl.read_parquet(f) for f in files])
    df = (df.filter((pl.col("fare_amount") > 0) & (pl.col("trip_distance") > 0))
            .drop_nulls(["tpep_pickup_datetime","passenger_count","RatecodeID"])
            .with_columns([
                pl.col("tpep_pickup_datetime").dt.hour().alias("pickup_hour"),
                pl.col("tpep_pickup_datetime").cast(pl.Date).alias("pickup_date"),
                pl.col("tpep_pickup_datetime").dt.strftime("%Y-%m").alias("pickup_month"),
                ((pl.col("tpep_dropoff_datetime") - pl.col("tpep_pickup_datetime"))
                    .dt.total_seconds() / 60).alias("trip_mins"),
                pl.when(pl.col("fare_amount") > 0)
                  .then(pl.col("tip_amount") / pl.col("fare_amount") * 100)
                  .otherwise(0).alias("tip_pct"),
                pl.col("tpep_pickup_datetime").dt.hour().is_in([7,8,9,17,18,19]).alias("is_peak"),
                pl.col("payment_type").replace(PAYMENT_MAP, default="Other").alias("payment_name"),
            ]))
    print(f"  Loaded + cleaned {len(files)} files in {time.perf_counter()-t_load:.3f}s  shape={df.shape}\n")

    results = {}

    r, t, m, p = run_agg("AGG01 revenue_by_payment_type",
        lambda: df.group_by("payment_name").agg([
            pl.sum("total_amount").alias("total_revenue"),
            pl.len().alias("trip_count"),
            pl.mean("fare_amount").alias("avg_fare")]).sort("total_revenue", descending=True))
    r.write_parquet(OUT/"polars_nyc_agg01.parquet"); results["agg01"]=(t,m,p)

    r, t, m, p = run_agg("AGG02 hourly_trip_volume_fare",
        lambda: df.group_by("pickup_hour").agg([
            pl.len().alias("trip_count"),
            pl.mean("fare_amount").alias("avg_fare"),
            pl.mean("tip_pct").alias("avg_tip_pct")]).sort("pickup_hour"))
    r.write_parquet(OUT/"polars_nyc_agg02.parquet"); results["agg02"]=(t,m,p)

    def agg03():
        long = df.filter((pl.col("trip_distance") > 10) & (pl.col("trip_mins") > 0))
        long = long.with_columns(
            (pl.col("trip_distance") / (pl.col("trip_mins") / 60)).alias("speed_mph"))
        return long.group_by("RatecodeID").agg([
            pl.len().alias("trip_count"),
            pl.mean("fare_amount").alias("avg_fare"),
            pl.mean("speed_mph").alias("avg_speed"),
            pl.mean("tip_pct").alias("avg_tip_pct")]).sort("RatecodeID")
    r, t, m, p = run_agg("AGG03 filter_long_trips_by_ratecode", agg03)
    r.write_parquet(OUT/"polars_nyc_agg03.parquet"); results["agg03"]=(t,m,p)

    r, t, m, p = run_agg("AGG04 top20_pickup_locations",
        lambda: df.group_by("PULocationID").agg([
            pl.sum("total_amount").alias("total_revenue"),
            pl.len().alias("trip_count")]).sort("total_revenue", descending=True).head(20))
    r.write_parquet(OUT/"polars_nyc_agg04.parquet"); results["agg04"]=(t,m,p)

    r, t, m, p = run_agg("AGG05 monthly_revenue_by_vendor",
        lambda: df.group_by(["pickup_month","VendorID"]).agg([
            pl.sum("total_amount").alias("total_revenue"),
            pl.len().alias("trips")]).sort(["pickup_month","VendorID"]))
    r.write_parquet(OUT/"polars_nyc_agg05.parquet"); results["agg05"]=(t,m,p)

    r, t, m, p = run_agg("AGG06 peak_vs_offpeak_comparison",
        lambda: df.group_by("is_peak").agg([
            pl.len().alias("trips"),
            pl.sum("total_amount").alias("total_revenue"),
            pl.mean("fare_amount").alias("avg_fare"),
            pl.mean("tip_pct").alias("avg_tip_pct"),
            pl.mean("trip_distance").alias("avg_distance")]))
    r.write_parquet(OUT/"polars_nyc_agg06.parquet"); results["agg06"]=(t,m,p)

    def agg07():
        return (df.group_by(["PULocationID","DOLocationID"]).agg([
            pl.len().alias("trips"),
            pl.mean("fare_amount").alias("avg_fare"),
            pl.mean("trip_distance").alias("avg_distance"),
            pl.mean("trip_mins").alias("avg_duration")])
            .sort("trips", descending=True).head(50))
    r, t, m, p = run_agg("AGG07 top50_corridors_multimet", agg07)
    r.write_parquet(OUT/"polars_nyc_agg07.parquet"); results["agg07"]=(t,m,p)

    def agg08():
        zone_avg = df.group_by("PULocationID").agg(pl.mean("fare_amount").alias("zone_avg_fare"))
        merged = df.join(zone_avg, on="PULocationID", how="left")
        merged = merged.with_columns(
            (pl.col("fare_amount") > pl.col("zone_avg_fare")).alias("above_avg"))
        return merged.group_by(["PULocationID","above_avg"]).agg([
            pl.len().alias("trips"),
            pl.sum("total_amount").alias("total_revenue")]).sort("PULocationID")
    r, t, m, p = run_agg("AGG08 join_above_below_zone_avg", agg08)
    r.write_parquet(OUT/"polars_nyc_agg08.parquet"); results["agg08"]=(t,m,p)

    def agg09():
        g = df.group_by(["pickup_hour","PULocationID"]).agg(
            pl.sum("total_amount").alias("hourly_revenue"))
        g = g.with_columns(
            pl.col("hourly_revenue").rank(method="dense", descending=True)
              .over("pickup_hour").alias("rank_in_hour"))
        return g.filter(pl.col("rank_in_hour") <= 5).sort(["pickup_hour","rank_in_hour"])
    r, t, m, p = run_agg("AGG09 window_top5_zones_per_hour", agg09)
    r.write_parquet(OUT/"polars_nyc_agg09.parquet"); results["agg09"]=(t,m,p)

    def agg10():
        daily = (df.group_by("pickup_date").agg([
            pl.len().alias("trips"),
            pl.sum("total_amount").alias("revenue")]).sort("pickup_date"))
        return daily.with_columns([
            pl.col("trips").rolling_sum(window_size=7, min_periods=1).alias("rolling_7d_trips"),
            pl.col("revenue").rolling_sum(window_size=7, min_periods=1).alias("rolling_7d_revenue")])
    r, t, m, p = run_agg("AGG10 rolling_7day_trips_revenue", agg10)
    r.write_parquet(OUT/"polars_nyc_agg10.parquet"); results["agg10"]=(t,m,p)

    print(f"\n  TOTAL TIME: {sum(v[0] for v in results.values()):.3f}s")
    return results

if __name__ == "__main__":
    main()
