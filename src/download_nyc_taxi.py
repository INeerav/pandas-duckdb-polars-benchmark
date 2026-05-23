"""Download NYC Yellow Taxi parquet files — 2024 Jan-Jun (~15M rows)."""
import urllib.request
import os
from pathlib import Path
import time

DATA_DIR = Path(__file__).parent.parent / "data" / "nyc_taxi"
DATA_DIR.mkdir(parents=True, exist_ok=True)

BASE = "https://d37ci6vzurychx.cloudfront.net/trip-data"
MONTHS = ["2024-01", "2024-02", "2024-03", "2024-04", "2024-05", "2024-06"]

def download():
    files = []
    for month in MONTHS:
        fname = f"yellow_tripdata_{month}.parquet"
        url   = f"{BASE}/{fname}"
        dest  = DATA_DIR / fname

        if dest.exists():
            print(f"  {fname} already exists ({dest.stat().st_size/1e6:.1f} MB) — skip")
            files.append(dest)
            continue

        print(f"  Downloading {fname}...", end=" ", flush=True)
        t0 = time.perf_counter()
        urllib.request.urlretrieve(url, dest)
        mb = dest.stat().st_size / 1e6
        print(f"{mb:.1f} MB  ({time.perf_counter()-t0:.1f}s)")
        files.append(dest)

    print(f"\nTotal files: {len(files)}")
    total_mb = sum(f.stat().st_size for f in files) / 1e6
    print(f"Total size:  {total_mb:.1f} MB")
    return files

if __name__ == "__main__":
    print("Downloading NYC Yellow Taxi 2024 H1...")
    download()
