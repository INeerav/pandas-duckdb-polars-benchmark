"""DuckDB benchmark — 10 aggregations on 10M rows."""
import duckdb
import tracemalloc, time, psutil, os
from pathlib import Path

DATA     = Path(__file__).parent.parent / "data" / "transactions.parquet"
PRODUCTS = Path(__file__).parent.parent / "data" / "products.parquet"
OUT      = Path(__file__).parent.parent / "output"
OUT.mkdir(exist_ok=True)

def mem_mb():
    return psutil.Process(os.getpid()).memory_info().rss / 1e6

def run_agg(label, con, sql):
    tracemalloc.start()
    mem_before = mem_mb()
    t0 = time.perf_counter()
    result = con.execute(sql).df()
    elapsed = time.perf_counter() - t0
    mem_after = mem_mb()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    delta = mem_after - mem_before
    print(f"  [{label}]  {elapsed:.3f}s  |  RSS Δ {delta:+.1f} MB  |  peak {peak/1e6:.1f} MB")
    return result, elapsed, delta, peak/1e6

def main():
    print("=" * 55)
    print("  DUCKDB — 10M rows, 10 aggregations")
    print("=" * 55)

    con = duckdb.connect()
    t_load = time.perf_counter()
    con.execute(f"CREATE VIEW txn  AS SELECT * FROM read_parquet('{DATA}')")
    con.execute(f"CREATE VIEW prod AS SELECT * FROM read_parquet('{PRODUCTS}')")
    print(f"  Views registered in {time.perf_counter()-t_load:.4f}s (lazy)\n")

    results = {}

    r, t, m, p = run_agg("AGG01 revenue_by_category", con,
        "SELECT category, SUM(amount) AS total_revenue FROM txn GROUP BY category ORDER BY total_revenue DESC")
    r.to_parquet(OUT / "duckdb_agg01.parquet", index=False); results["agg01"] = (t, m, p)

    r, t, m, p = run_agg("AGG02 avg_price_discount_by_region", con,
        "SELECT region, AVG(price) AS avg_price, AVG(discount_pct) AS avg_discount FROM txn GROUP BY region ORDER BY region")
    r.to_parquet(OUT / "duckdb_agg02.parquet", index=False); results["agg02"] = (t, m, p)

    r, t, m, p = run_agg("AGG03 txn_count_category_region", con,
        "SELECT category, region, COUNT(*) AS txn_count FROM txn GROUP BY category, region ORDER BY txn_count DESC")
    r.to_parquet(OUT / "duckdb_agg03.parquet", index=False); results["agg03"] = (t, m, p)

    r, t, m, p = run_agg("AGG04 top10_products_by_revenue", con,
        "SELECT product_id, SUM(amount) AS total_revenue FROM txn GROUP BY product_id ORDER BY total_revenue DESC LIMIT 10")
    r.to_parquet(OUT / "duckdb_agg04.parquet", index=False); results["agg04"] = (t, m, p)

    r, t, m, p = run_agg("AGG05 monthly_revenue_trend", con,
        "SELECT strftime(date,'%Y-%m') AS month, SUM(amount) AS monthly_revenue FROM txn GROUP BY month ORDER BY month")
    r.to_parquet(OUT / "duckdb_agg05.parquet", index=False); results["agg05"] = (t, m, p)

    r, t, m, p = run_agg("AGG06 filter_highvalue_by_region", con,
        "SELECT region, SUM(amount) AS total, COUNT(*) AS cnt FROM txn WHERE amount > 5000 GROUP BY region ORDER BY total DESC")
    r.to_parquet(OUT / "duckdb_agg06.parquet", index=False); results["agg06"] = (t, m, p)

    r, t, m, p = run_agg("AGG07 multi_metric_category_year", con,
        "SELECT category, YEAR(date) AS year, MIN(amount) AS min_amt, MAX(amount) AS max_amt, STDDEV(amount) AS std_amt, COUNT(*) AS cnt FROM txn GROUP BY category, YEAR(date) ORDER BY category, year")
    r.to_parquet(OUT / "duckdb_agg07.parquet", index=False); results["agg07"] = (t, m, p)

    r, t, m, p = run_agg("AGG08 join_avg_margin_by_subcategory", con,
        "SELECT p.subcategory, AVG(t.price - t.price * t.discount_pct) AS avg_margin FROM txn t JOIN prod p ON t.product_id = p.product_id GROUP BY p.subcategory ORDER BY avg_margin DESC")
    r.to_parquet(OUT / "duckdb_agg08.parquet", index=False); results["agg08"] = (t, m, p)

    r, t, m, p = run_agg("AGG09 window_rank_product_in_subcategory", con,
        """
        SELECT product_id, subcategory, total_revenue,
               DENSE_RANK() OVER (PARTITION BY subcategory ORDER BY total_revenue DESC) AS rank_in_sub
        FROM (
            SELECT t.product_id, p.subcategory, SUM(t.amount) AS total_revenue
            FROM txn t JOIN prod p ON t.product_id = p.product_id
            GROUP BY t.product_id, p.subcategory
        ) s ORDER BY subcategory, rank_in_sub
        """)
    r.to_parquet(OUT / "duckdb_agg09.parquet", index=False); results["agg09"] = (t, m, p)

    r, t, m, p = run_agg("AGG10 rolling_30day_revenue", con,
        """
        SELECT day, daily_revenue,
               SUM(daily_revenue) OVER (ORDER BY day ROWS BETWEEN 29 PRECEDING AND CURRENT ROW) AS rolling_30d
        FROM (
            SELECT CAST(date AS DATE) AS day, SUM(amount) AS daily_revenue
            FROM txn GROUP BY CAST(date AS DATE)
        ) d ORDER BY day
        """)
    r.to_parquet(OUT / "duckdb_agg10.parquet", index=False); results["agg10"] = (t, m, p)

    print(f"\n  TOTAL TIME: {sum(v[0] for v in results.values()):.3f}s")
    con.close()
    return results

if __name__ == "__main__":
    main()
