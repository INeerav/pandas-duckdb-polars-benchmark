"""Pandas benchmark — 10 aggregations on 10M rows."""
import pandas as pd
import numpy as np
import tracemalloc, time, psutil, os
from pathlib import Path

DATA     = Path(__file__).parent.parent / "data" / "transactions.parquet"
PRODUCTS = Path(__file__).parent.parent / "data" / "products.parquet"
OUT      = Path(__file__).parent.parent / "output"
OUT.mkdir(exist_ok=True)

def mem_mb():
    return psutil.Process(os.getpid()).memory_info().rss / 1e6

def run_agg(label, fn):
    tracemalloc.start()
    mem_before = mem_mb()
    t0 = time.perf_counter()
    result = fn()
    elapsed = time.perf_counter() - t0
    mem_after = mem_mb()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    delta = mem_after - mem_before
    print(f"  [{label}]  {elapsed:.3f}s  |  RSS Δ {delta:+.1f} MB  |  peak {peak/1e6:.1f} MB")
    return result, elapsed, delta, peak/1e6

def main():
    print("=" * 55)
    print("  PANDAS — 10M rows, 10 aggregations")
    print("=" * 55)

    t_load = time.perf_counter()
    df   = pd.read_parquet(DATA)
    prod = pd.read_parquet(PRODUCTS)
    print(f"  Loaded in {time.perf_counter()-t_load:.3f}s  shape={df.shape}\n")

    df["month"]    = df["date"].dt.to_period("M").astype(str)
    df["week"]     = df["date"].dt.isocalendar().week.astype(int)
    df["year"]     = df["date"].dt.year
    df["margin"]   = df["price"] - df["price"] * df["discount_pct"]

    results = {}

    # AGG1 — total revenue by category
    r, t, m, p = run_agg("AGG01 revenue_by_category",
        lambda: df.groupby("category")["amount"].sum().reset_index(name="total_revenue"))
    r.to_parquet(OUT / "pandas_agg01.parquet", index=False)
    results["agg01"] = (t, m, p)

    # AGG2 — avg price + discount by region
    r, t, m, p = run_agg("AGG02 avg_price_discount_by_region",
        lambda: df.groupby("region").agg(avg_price=("price","mean"), avg_discount=("discount_pct","mean")).reset_index())
    r.to_parquet(OUT / "pandas_agg02.parquet", index=False)
    results["agg02"] = (t, m, p)

    # AGG3 — txn count by category x region
    r, t, m, p = run_agg("AGG03 txn_count_category_region",
        lambda: df.groupby(["category","region"]).size().reset_index(name="txn_count"))
    r.to_parquet(OUT / "pandas_agg03.parquet", index=False)
    results["agg03"] = (t, m, p)

    # AGG4 — top 10 products by revenue
    r, t, m, p = run_agg("AGG04 top10_products_by_revenue",
        lambda: df.groupby("product_id")["amount"].sum().reset_index(name="total_revenue").nlargest(10,"total_revenue"))
    r.to_parquet(OUT / "pandas_agg04.parquet", index=False)
    results["agg04"] = (t, m, p)

    # AGG5 — monthly revenue trend
    r, t, m, p = run_agg("AGG05 monthly_revenue_trend",
        lambda: df.groupby("month")["amount"].sum().reset_index(name="monthly_revenue"))
    r.to_parquet(OUT / "pandas_agg05.parquet", index=False)
    results["agg05"] = (t, m, p)

    # AGG6 — filter: high-value txns (amount > 5000) → revenue by region
    r, t, m, p = run_agg("AGG06 filter_highvalue_by_region",
        lambda: df[df["amount"] > 5000].groupby("region")["amount"].agg(["sum","count"]).reset_index())
    r.to_parquet(OUT / "pandas_agg06.parquet", index=False)
    results["agg06"] = (t, m, p)

    # AGG7 — multi-metric: min/max/std/count per category per year
    r, t, m, p = run_agg("AGG07 multi_metric_category_year",
        lambda: df.groupby(["category","year"])["amount"].agg(["min","max","std","count"]).reset_index())
    r.to_parquet(OUT / "pandas_agg07.parquet", index=False)
    results["agg07"] = (t, m, p)

    # AGG8 — join: txn + product → avg margin by subcategory
    r, t, m, p = run_agg("AGG08 join_avg_margin_by_subcategory",
        lambda: df.merge(prod, on="product_id", how="left")
                  .groupby("subcategory")["margin"].mean().reset_index(name="avg_margin"))
    r.to_parquet(OUT / "pandas_agg08.parquet", index=False)
    results["agg08"] = (t, m, p)

    # AGG9 — window: revenue rank per product within category
    def agg09():
        g = df.groupby("product_id")["amount"].sum().reset_index(name="total_revenue")
        g = g.merge(prod[["product_id","subcategory"]], on="product_id", how="left")
        g["rank_in_sub"] = g.groupby("subcategory")["total_revenue"].rank(ascending=False, method="dense").astype(int)
        return g.sort_values(["subcategory","rank_in_sub"])
    r, t, m, p = run_agg("AGG09 window_rank_product_in_subcategory", agg09)
    r.to_parquet(OUT / "pandas_agg09.parquet", index=False)
    results["agg09"] = (t, m, p)

    # AGG10 — rolling 30-day revenue (resampled daily then rolling)
    def agg10():
        daily = df.set_index("date")["amount"].resample("D").sum().reset_index()
        daily["rolling_30d"] = daily["amount"].rolling(30, min_periods=1).sum()
        return daily
    r, t, m, p = run_agg("AGG10 rolling_30day_revenue", agg10)
    r.to_parquet(OUT / "pandas_agg10.parquet", index=False)
    results["agg10"] = (t, m, p)

    print(f"\n  TOTAL TIME: {sum(v[0] for v in results.values()):.3f}s")
    return results

if __name__ == "__main__":
    main()
