import math

import pandas as pd

STATES = [
    "AK", "AL", "AR", "AZ", "CA", "CO", "CT", "DC", "DE", "FL", "GA",
    "HI", "IA", "ID", "IL", "IN", "KS", "KY", "LA", "MA", "MD", "ME",
    "MI", "MN", "MO", "MS", "MT", "NC", "ND", "NE", "NH", "NJ", "NM",
    "NV", "NY", "OH", "OK", "OR", "PA", "RI", "SC", "SD", "TN", "TX",
    "UT", "VA", "VT", "WA", "WI", "WV", "WY"
]

OCCUPANCY_CODES = {
    "Principal Residence": 1,
    "Second Residence": 2,
    "Investment Property": 3
}

PURPOSE_CODES = {
    "Home Purchase": 1,
    "Refinancing": 2,
    "Home Improvement": 3,
    "Other": 4
}

FEATURES = [
    "loan_amount", "loan_term", "income", "dti", "loan_to_income",
    "loan_to_value", "occupancy", "purpose", "state"
]

# More debt never helps and more income never hurts
MONOTONE = {
    "income": 1,
    "dti": -1,
    "loan_to_income": -1,
    "loan_to_value": -1
}


def bucket_dti(dti):
    # HMDA only publishes exact values from 36 to 49, the rest are ranges
    if dti < 20:
        return 10
    if dti < 30:
        return 25
    if dti < 36:
        return 33
    if dti < 50:
        return math.floor(dti)
    if dti <= 60:
        return 55
    return 65


def monthly_payment(principal, years, annual_rate):
    months = years * 12
    rate = annual_rate / 100 / 12
    if rate == 0:
        return principal / months
    return principal * rate / (1 - (1 + rate) ** -months)


def add_ratios(df):
    df["loan_to_income"] = df["loan_amount"] / (df["income"] * 1000)
    df["loan_to_value"] = df["loan_amount"] / df["property_value"] * 100
    return df


def build_row(loan):
    df = pd.DataFrame([{
        "loan_amount": loan["loan_amount"],
        "loan_term": loan["loan_term_years"] * 12,
        "income": loan["monthly_income"] * 12 / 1000,
        "dti": bucket_dti(loan["dti"]),
        "property_value": loan["property_value"] or float("nan"),
        "occupancy": OCCUPANCY_CODES[loan["occupancy_type"]],
        "purpose": PURPOSE_CODES[loan["loan_purpose"]],
        "state": STATES.index(loan["state"])
    }])
    return add_ratios(df)[FEATURES].astype(float)
