"""Pandas — NYC Taxi benchmark, 10 complex aggregations."""
import pandas as pd
import numpy as np
import tracemalloc, time, psutil, os
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "data" / "nyc_taxi"
OUT      = Path(__file__).parent.parent / "output"
OUT.mkdir(exist_ok=True)

PAYMENT = {1:"Credit card", 2:"Cash", 3:"No charge", 4:"Dispute", 5:"Unknown", 6:"Voided"}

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

def main():
    print("=" * 60)
    print("  PANDAS — NYC Yellow Taxi 2024 H1")
    print("=" * 60)

    t_load = time.perf_counter()
    files = sorted(DATA_DIR.glob("*.parquet"))
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    print(f"  Loaded {len(files)} files in {time.perf_counter()-t_load:.3f}s  shape={df.shape}\n")

    # Clean: drop nulls on key cols, filter valid fares
    df = df[df["fare_amount"] > 0]
    df = df[df["trip_distance"] > 0]
    df = df.dropna(subset=["tpep_pickup_datetime","passenger_count","RatecodeID"])

    df["pickup_hour"]  = df["tpep_pickup_datetime"].dt.hour
    df["pickup_date"]  = df["tpep_pickup_datetime"].dt.date
    df["pickup_month"] = df["tpep_pickup_datetime"].dt.to_period("M").astype(str)
    df["trip_mins"]    = (df["tpep_dropoff_datetime"] - df["tpep_pickup_datetime"]).dt.total_seconds() / 60
    df["tip_pct"]      = np.where(df["fare_amount"] > 0, df["tip_amount"] / df["fare_amount"] * 100, 0)
    df["is_peak"]      = df["pickup_hour"].isin([7,8,9,17,18,19])
    df["payment_name"] = df["payment_type"].map(PAYMENT).fillna("Other")

    results = {}

    # AGG01 — total revenue + trip count by payment type
    r, t, m, p = run_agg("AGG01 revenue_by_payment_type",
        lambda: df.groupby("payment_name").agg(
            total_revenue=("total_amount","sum"),
            trip_count=("total_amount","count"),
            avg_fare=("fare_amount","mean")).reset_index())
    r.to_parquet(OUT / "pandas_nyc_agg01.parquet", index=False); results["agg01"] = (t, m, p)

    # AGG02 — hourly trip volume + avg fare (peak pattern)
    r, t, m, p = run_agg("AGG02 hourly_trip_volume_fare",
        lambda: df.groupby("pickup_hour").agg(
            trip_count=("total_amount","count"),
            avg_fare=("fare_amount","mean"),
            avg_tip_pct=("tip_pct","mean")).reset_index())
    r.to_parquet(OUT / "pandas_nyc_agg02.parquet", index=False); results["agg02"] = (t, m, p)

    # AGG03 — filter long trips (>10 miles) → avg speed, fare, tip by rate code
    def agg03():
        long = df[(df["trip_distance"] > 10) & (df["trip_mins"] > 0)].copy()
        long["speed_mph"] = long["trip_distance"] / (long["trip_mins"] / 60)
        return long.groupby("RatecodeID").agg(
            trip_count=("fare_amount","count"),
            avg_fare=("fare_amount","mean"),
            avg_speed=("speed_mph","mean"),
            avg_tip_pct=("tip_pct","mean")).reset_index()
    r, t, m, p = run_agg("AGG03 filter_long_trips_by_ratecode", agg03)
    r.to_parquet(OUT / "pandas_nyc_agg03.parquet", index=False); results["agg03"] = (t, m, p)

    # AGG04 — top 20 pickup locations by revenue
    r, t, m, p = run_agg("AGG04 top20_pickup_locations",
        lambda: df.groupby("PULocationID").agg(
            total_revenue=("total_amount","sum"),
            trip_count=("total_amount","count")).reset_index()
            .nlargest(20,"total_revenue"))
    r.to_parquet(OUT / "pandas_nyc_agg04.parquet", index=False); results["agg04"] = (t, m, p)

    # AGG05 — monthly revenue trend by vendor
    r, t, m, p = run_agg("AGG05 monthly_revenue_by_vendor",
        lambda: df.groupby(["pickup_month","VendorID"]).agg(
            total_revenue=("total_amount","sum"),
            trips=("total_amount","count")).reset_index().sort_values(["pickup_month","VendorID"]))
    r.to_parquet(OUT / "pandas_nyc_agg05.parquet", index=False); results["agg05"] = (t, m, p)

    # AGG06 — peak vs off-peak: revenue, avg fare, avg tip comparison
    r, t, m, p = run_agg("AGG06 peak_vs_offpeak_comparison",
        lambda: df.groupby("is_peak").agg(
            trips=("total_amount","count"),
            total_revenue=("total_amount","sum"),
            avg_fare=("fare_amount","mean"),
            avg_tip_pct=("tip_pct","mean"),
            avg_distance=("trip_distance","mean")).reset_index())
    r.to_parquet(OUT / "pandas_nyc_agg06.parquet", index=False); results["agg06"] = (t, m, p)

    # AGG07 — multi-metric per PU→DO corridor (top 50 by volume)
    def agg07():
        corridor = df.groupby(["PULocationID","DOLocationID"]).agg(
            trips=("total_amount","count"),
            avg_fare=("fare_amount","mean"),
            avg_distance=("trip_distance","mean"),
            avg_duration=("trip_mins","mean")).reset_index()
        return corridor.nlargest(50,"trips")
    r, t, m, p = run_agg("AGG07 top50_corridors_multimet", agg07)
    r.to_parquet(OUT / "pandas_nyc_agg07.parquet", index=False); results["agg07"] = (t, m, p)

    # AGG08 — join: self-join pickup avg fare to flag above/below average zones
    def agg08():
        zone_avg = df.groupby("PULocationID")["fare_amount"].mean().reset_index(name="zone_avg_fare")
        merged = df.merge(zone_avg, on="PULocationID", how="left")
        merged["above_avg"] = merged["fare_amount"] > merged["zone_avg_fare"]
        return merged.groupby(["PULocationID","above_avg"]).agg(
            trips=("total_amount","count"),
            total_revenue=("total_amount","sum")).reset_index()
    r, t, m, p = run_agg("AGG08 join_above_below_zone_avg", agg08)
    r.to_parquet(OUT / "pandas_nyc_agg08.parquet", index=False); results["agg08"] = (t, m, p)

    # AGG09 — window: rank pickup zones by revenue within each hour bucket
    def agg09():
        g = df.groupby(["pickup_hour","PULocationID"])["total_amount"].sum().reset_index(name="hourly_revenue")
        g["rank_in_hour"] = g.groupby("pickup_hour")["hourly_revenue"].rank(ascending=False, method="dense").astype(int)
        return g[g["rank_in_hour"] <= 5].sort_values(["pickup_hour","rank_in_hour"])
    r, t, m, p = run_agg("AGG09 window_top5_zones_per_hour", agg09)
    r.to_parquet(OUT / "pandas_nyc_agg09.parquet", index=False); results["agg09"] = (t, m, p)

    # AGG10 — rolling 7-day trip count + revenue
    def agg10():
        daily = df.groupby("pickup_date").agg(
            trips=("total_amount","count"),
            revenue=("total_amount","sum")).reset_index().sort_values("pickup_date")
        daily["rolling_7d_trips"]   = daily["trips"].rolling(7, min_periods=1).sum()
        daily["rolling_7d_revenue"] = daily["revenue"].rolling(7, min_periods=1).sum()
        return daily
    r, t, m, p = run_agg("AGG10 rolling_7day_trips_revenue", agg10)
    r.to_parquet(OUT / "pandas_nyc_agg10.parquet", index=False); results["agg10"] = (t, m, p)

    print(f"\n  TOTAL TIME: {sum(v[0] for v in results.values()):.3f}s")
    return results

if __name__ == "__main__":
    main()
