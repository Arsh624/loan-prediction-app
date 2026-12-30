import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import requests

sys.path.append(str(Path(__file__).resolve().parent.parent))
from features import STATES

URL = "https://ffiec.cfpb.gov/v2/data-browser-api/view/csv"
DATA_DIR = Path("data")

COLUMNS = [
    "activity_year", "state_code", "action_taken", "loan_purpose",
    "loan_amount", "loan_term", "income", "debt_to_income_ratio",
    "property_value", "interest_rate", "occupancy_type", "total_units",
    "construction_method", "reverse_mortgage", "open-end_line_of_credit",
    "business_or_commercial_purpose", "derived_race", "derived_ethnicity",
    "derived_sex"
]


def download(state, year, fraction):
    path = DATA_DIR / f"{year}_{state}.csv.gz"
    if path.exists():
        return 0

    # 1 is originated, 3 is denied
    params = {"states": state, "years": year, "actions_taken": "1,3"}
    for attempt in range(4):
        try:
            with requests.get(URL, params=params, stream=True, timeout=300) as response:
                response.raise_for_status()
                response.raw.decode_content = True
                chunks = pd.read_csv(response.raw, usecols=COLUMNS, dtype=str, chunksize=100_000)
                sample = pd.concat(c.sample(frac=fraction, random_state=42) for c in chunks)
            break
        except (requests.RequestException, OSError, ValueError):
            if attempt == 3:
                raise
            time.sleep(5 * (attempt + 1))

    partial = path.with_suffix(".part")
    sample.to_csv(partial, index=False, compression="gzip")
    partial.rename(path)
    return len(sample)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--years", nargs="+", type=int, default=[2022, 2023, 2024, 2025])
    parser.add_argument("--fraction", type=float, default=0.15)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    DATA_DIR.mkdir(exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = {
            f"{year} {state}": pool.submit(download, state, year, args.fraction)
            for year in args.years for state in STATES
        }
        for name, job in jobs.items():
            print(name, job.result(), flush=True)


if __name__ == "__main__":
    main()
