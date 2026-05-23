"""Generate 10M row dummy transaction dataset + product lookup table."""
import numpy as np
import pandas as pd
from pathlib import Path
import time

ROWS = 10_000_000
DATA_DIR = Path(__file__).parent.parent / "data"
DATA_DIR.mkdir(exist_ok=True)

CATEGORIES   = ["Electronics", "Clothing", "Food", "Books", "Sports",
                "Home", "Beauty", "Toys", "Automotive", "Garden"]
REGIONS      = ["North", "South", "East", "West", "Central"]
SUBCATEGORIES = ["Premium", "Standard", "Budget"]

def generate():
    print(f"Generating {ROWS:,} rows...")
    t0 = time.perf_counter()
    rng = np.random.default_rng(42)

    dates = pd.date_range("2022-01-01", periods=ROWS, freq="1min")

    df = pd.DataFrame({
        "transaction_id": np.arange(1, ROWS + 1),
        "date":           dates,
        "category":       rng.choice(CATEGORIES, ROWS),
        "region":         rng.choice(REGIONS, ROWS),
        "product_id":     rng.integers(1, 1001, ROWS),
        "quantity":       rng.integers(1, 51, ROWS),
        "price":          np.round(rng.uniform(1.0, 500.0, ROWS), 2),
        "discount_pct":   np.round(rng.uniform(0.0, 0.3, ROWS), 3),
    })
    df["amount"] = np.round(df["quantity"] * df["price"] * (1 - df["discount_pct"]), 2)

    # Product lookup table (for join aggregations)
    products = pd.DataFrame({
        "product_id":    np.arange(1, 1001),
        "subcategory":   rng.choice(SUBCATEGORIES, 1000),
        "cost_price":    np.round(rng.uniform(0.5, 300.0, 1000), 2),
        "supplier_id":   rng.integers(1, 51, 1000),
    })

    df.to_csv(DATA_DIR / "transactions.csv", index=False)
    df.to_parquet(DATA_DIR / "transactions.parquet", index=False)
    products.to_csv(DATA_DIR / "products.csv", index=False)
    products.to_parquet(DATA_DIR / "products.parquet", index=False)

    print(f"  transactions.parquet  {(DATA_DIR/'transactions.parquet').stat().st_size/1e6:.1f} MB")
    print(f"  products.parquet      {(DATA_DIR/'products.parquet').stat().st_size/1e6:.1f} MB")
    print(f"Done in {time.perf_counter()-t0:.2f}s")

if __name__ == "__main__":
    generate()
