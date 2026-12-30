import json
import math
from pathlib import Path

import xgboost as xgb
from flask import Flask, jsonify, request
from flask_cors import CORS

from features import OCCUPANCY_CODES, PURPOSE_CODES, STATES, build_row, monthly_payment

app = Flask(__name__)
CORS(app)

MODEL_DIR = Path(__file__).parent / "model"
model = xgb.Booster(model_file=MODEL_DIR / "loan_approval.ubj")
metadata = json.loads((MODEL_DIR / "metadata.json").read_text())
threshold = metadata["threshold"]


def read_number(data, field, errors, low, high, required=True):
    value = data.get(field)
    if value in (None, ""):
        if required:
            errors[field] = "This field is required"
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        value = math.nan
    if not low <= value <= high:
        errors[field] = f"Must be a number from {low:,} to {high:,}"
    return value


def read_choice(data, field, errors, choices):
    value = data.get(field)
    if value not in list(choices):
        errors[field] = f"Must be one of {', '.join(choices)}"
    return value


def read_loan(data):
    errors = {}
    state = data.get("state")
    if isinstance(state, str):
        data = {**data, "state": state.strip().upper()}

    # Limits match the loans the model was trained on
    loan = {
        "loan_amount": read_number(data, "loan_amount", errors, 5000, 5_000_000),
        "loan_term_years": read_number(data, "loan_term", errors, 1, 40),
        "monthly_income": read_number(data, "income", errors, 420, 400_000),
        "monthly_debt": read_number(data, "monthly_debt", errors, 0, 400_000),
        "property_value": read_number(data, "property_value", errors, 20_000, 20_000_000, required=False),
        "interest_rate": read_number(data, "interest_rate", errors, 0, 20, required=False),
        "occupancy_type": read_choice(data, "occupancy_type", errors, OCCUPANCY_CODES),
        "loan_purpose": read_choice(data, "loan_purpose", errors, PURPOSE_CODES),
        "state": read_choice(data, "state", errors, STATES)
    }
    return loan, errors


def top_reasons(row, loan, count=3):
    impact = model.predict(xgb.DMatrix(row), pred_contribs=True)[0][:-1]
    impact = dict(zip(row.columns, impact.tolist()))

    descriptions = {
        "loan_amount": f"Loan amount of ${loan['loan_amount']:,.0f}",
        "loan_term": f"Loan term of {loan['loan_term_years']:g} years",
        "income": f"Income of ${loan['monthly_income']:,.0f} a month",
        "dti": f"Debt payments take {loan['dti']:.0f}% of income",
        "loan_to_income": f"Loan is {row['loan_to_income'].iloc[0]:.1f} times yearly income",
        "occupancy": f"Property use is {loan['occupancy_type']}",
        "purpose": f"Loan purpose is {loan['loan_purpose']}",
        "state": f"Property is in {loan['state']}"
    }
    if loan["property_value"]:
        descriptions["loan_to_value"] = f"Loan is {row['loan_to_value'].iloc[0]:.0f}% of the property value"

    strongest = sorted(descriptions, key=lambda name: abs(impact[name]), reverse=True)
    return [
        {"reason": descriptions[name], "effect": "helps" if impact[name] > 0 else "hurts"}
        for name in strongest[:count]
    ]


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Send the loan details as a JSON object"}), 400

    loan, errors = read_loan(data)
    if errors:
        return jsonify({"error": "Some fields need fixing", "fields": errors}), 400

    rate = loan["interest_rate"]
    if rate is None:
        rate = metadata["default_interest_rate"]
    # HMDA debt to income includes the payment on the new loan
    payment = monthly_payment(loan["loan_amount"], loan["loan_term_years"], rate)
    loan["dti"] = (loan["monthly_debt"] + payment) / loan["monthly_income"] * 100

    row = build_row(loan)
    probability = float(model.predict(xgb.DMatrix(row))[0])
    approved = probability >= threshold
    amount = f"${loan['loan_amount']:,.0f}"

    return jsonify({
        "prediction": (
            f"Your loan for {amount} has been Approved" if approved
            else f"Sorry, your loan for {amount} has been Rejected"
        ),
        "approved": approved,
        "probability_of_approval": round(probability, 4),
        "approval_threshold": threshold,
        "estimated_monthly_payment": round(payment, 2),
        "debt_to_income": round(loan["dti"], 1),
        "reasons": top_reasons(row, loan)
    })


@app.route("/", methods=["GET"])
def health():
    return "Loan approval API is running"


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080)
