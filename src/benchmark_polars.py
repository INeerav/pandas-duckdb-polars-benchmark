"""Polars benchmark — 10 aggregations on 10M rows."""
import polars as pl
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
    print("  POLARS — 10M rows, 10 aggregations")
    print("=" * 55)

    t_load = time.perf_counter()
    df   = pl.read_parquet(DATA)
    prod = pl.read_parquet(PRODUCTS)
    print(f"  Loaded in {time.perf_counter()-t_load:.3f}s  shape={df.shape}\n")

    results = {}

    r, t, m, p = run_agg("AGG01 revenue_by_category",
        lambda: df.group_by("category").agg(pl.sum("amount").alias("total_revenue")).sort("total_revenue", descending=True))
    r.write_parquet(OUT / "polars_agg01.parquet"); results["agg01"] = (t, m, p)

    r, t, m, p = run_agg("AGG02 avg_price_discount_by_region",
        lambda: df.group_by("region").agg([pl.mean("price").alias("avg_price"), pl.mean("discount_pct").alias("avg_discount")]).sort("region"))
    r.write_parquet(OUT / "polars_agg02.parquet"); results["agg02"] = (t, m, p)

    r, t, m, p = run_agg("AGG03 txn_count_category_region",
        lambda: df.group_by(["category","region"]).agg(pl.len().alias("txn_count")).sort("txn_count", descending=True))
    r.write_parquet(OUT / "polars_agg03.parquet"); results["agg03"] = (t, m, p)

    r, t, m, p = run_agg("AGG04 top10_products_by_revenue",
        lambda: df.group_by("product_id").agg(pl.sum("amount").alias("total_revenue")).sort("total_revenue", descending=True).head(10))
    r.write_parquet(OUT / "polars_agg04.parquet"); results["agg04"] = (t, m, p)

    r, t, m, p = run_agg("AGG05 monthly_revenue_trend",
        lambda: df.with_columns(pl.col("date").dt.strftime("%Y-%m").alias("month"))
                  .group_by("month").agg(pl.sum("amount").alias("monthly_revenue")).sort("month"))
    r.write_parquet(OUT / "polars_agg05.parquet"); results["agg05"] = (t, m, p)

    r, t, m, p = run_agg("AGG06 filter_highvalue_by_region",
        lambda: df.filter(pl.col("amount") > 5000)
                  .group_by("region").agg([pl.sum("amount").alias("total"), pl.len().alias("cnt")]).sort("total", descending=True))
    r.write_parquet(OUT / "polars_agg06.parquet"); results["agg06"] = (t, m, p)

    r, t, m, p = run_agg("AGG07 multi_metric_category_year",
        lambda: df.with_columns(pl.col("date").dt.year().alias("year"))
                  .group_by(["category","year"]).agg([
                      pl.min("amount").alias("min_amt"),
                      pl.max("amount").alias("max_amt"),
                      pl.std("amount").alias("std_amt"),
                      pl.len().alias("cnt")]).sort(["category","year"]))
    r.write_parquet(OUT / "polars_agg07.parquet"); results["agg07"] = (t, m, p)

    r, t, m, p = run_agg("AGG08 join_avg_margin_by_subcategory",
        lambda: df.with_columns((pl.col("price") - pl.col("price") * pl.col("discount_pct")).alias("margin"))
                  .join(prod.select(["product_id","subcategory"]), on="product_id", how="left")
                  .group_by("subcategory").agg(pl.mean("margin").alias("avg_margin")).sort("avg_margin", descending=True))
    r.write_parquet(OUT / "polars_agg08.parquet"); results["agg08"] = (t, m, p)

    def agg09():
        g = df.group_by("product_id").agg(pl.sum("amount").alias("total_revenue"))
        g = g.join(prod.select(["product_id","subcategory"]), on="product_id", how="left")
        g = g.with_columns(
            pl.col("total_revenue").rank(method="dense", descending=True).over("subcategory").alias("rank_in_sub")
        )
        return g.sort(["subcategory","rank_in_sub"])
    r, t, m, p = run_agg("AGG09 window_rank_product_in_subcategory", agg09)
    r.write_parquet(OUT / "polars_agg09.parquet"); results["agg09"] = (t, m, p)

    def agg10():
        daily = (df.with_columns(pl.col("date").cast(pl.Date).alias("day"))
                   .group_by("day").agg(pl.sum("amount").alias("daily_revenue"))
                   .sort("day"))
        daily = daily.with_columns(
            pl.col("daily_revenue").rolling_sum(window_size=30, min_periods=1).alias("rolling_30d")
        )
        return daily
    r, t, m, p = run_agg("AGG10 rolling_30day_revenue", agg10)
    r.write_parquet(OUT / "polars_agg10.parquet"); results["agg10"] = (t, m, p)

    print(f"\n  TOTAL TIME: {sum(v[0] for v in results.values()):.3f}s")
    return results

if __name__ == "__main__":
    main()
