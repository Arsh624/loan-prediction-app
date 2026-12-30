import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent))
from features import STATES, add_ratios

DTI_RANGES = {
    "<20%": 10,
    "20%-<30%": 25,
    "30%-<36%": 33,
    "50%-60%": 55,
    ">60%": 65
}

# HMDA purpose codes to ours, both refinance types count as refinancing
PURPOSES = {"1": 1, "31": 2, "32": 2, "2": 3, "4": 4}


def load_year(year, data_dir="data"):
    files = sorted(Path(data_dir).glob(f"{year}_*.csv.gz"))
    if len(files) != len(STATES):
        raise SystemExit(f"Expected {len(STATES)} files for {year}, found {len(files)}")
    return clean(pd.concat(pd.read_csv(f, dtype=str) for f in files))


def clean(raw):
    raw = raw[
        (raw["business_or_commercial_purpose"] == "2")
        & (raw["reverse_mortgage"] == "2")
        & (raw["open-end_line_of_credit"] == "2")
        & (raw["construction_method"] == "1")
        & raw["total_units"].isin(["1", "2", "3", "4"])
        & raw["loan_purpose"].isin(PURPOSES)
    ]

    exact_dti = pd.to_numeric(raw["debt_to_income_ratio"], errors="coerce")
    df = pd.DataFrame({
        "loan_amount": pd.to_numeric(raw["loan_amount"], errors="coerce"),
        "loan_term": pd.to_numeric(raw["loan_term"], errors="coerce"),
        "income": pd.to_numeric(raw["income"], errors="coerce"),
        "dti": raw["debt_to_income_ratio"].map(DTI_RANGES).fillna(exact_dti),
        "property_value": pd.to_numeric(raw["property_value"], errors="coerce"),
        "occupancy": raw["occupancy_type"].astype(int),
        "purpose": raw["loan_purpose"].map(PURPOSES),
        "state": raw["state_code"].map(STATES.index),
        "interest_rate": pd.to_numeric(raw["interest_rate"], errors="coerce"),
        "approved": (raw["action_taken"] == "1").astype(int),
        "race": raw["derived_race"],
        "ethnicity": raw["derived_ethnicity"],
        "sex": raw["derived_sex"]
    })

    needed = ["loan_amount", "loan_term", "income", "dti", "property_value"]
    df = df.dropna(subset=needed)
    df = df[
        df["income"].between(5, 5000)
        & df["loan_amount"].between(5000, 5_000_000)
        & df["loan_term"].between(12, 480)
        & df["property_value"].between(20_000, 20_000_000)
    ]
    return add_ratios(df.reset_index(drop=True))


def hide_some_property_values(df, share=0.3, seed=42):
    # Property value is optional in the API, so the model has to see it missing.
    # Hiding it at random keeps a blank value from hinting at a denial.
    hidden = np.random.default_rng(seed).random(len(df)) < share
    df = df.copy()
    df.loc[hidden, "loan_to_value"] = np.nan
    return df
