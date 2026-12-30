import json
import sys
from pathlib import Path

import numpy as np
import xgboost as xgb
from sklearn.metrics import balanced_accuracy_score, brier_score_loss, roc_auc_score

sys.path.append(str(Path(__file__).resolve().parent.parent))
from dataset import load_year
from features import FEATURES

TEST_YEAR = 2025
GROUPS = {
    "race": ["White", "Asian", "Black or African American",
             "American Indian or Alaska Native",
             "Native Hawaiian or Other Pacific Islander"],
    "ethnicity": ["Not Hispanic or Latino", "Hispanic or Latino"],
    "sex": ["Male", "Female", "Joint"]
}


def summarize(approved, scores, threshold):
    predicted = scores >= threshold
    return {
        "auc": round(roc_auc_score(approved, scores), 4),
        "brier": round(brier_score_loss(approved, scores), 4),
        "balanced_accuracy": round(balanced_accuracy_score(approved, predicted), 4),
        "approved_loans_caught": round(float(predicted[approved == 1].mean()), 4),
        "denied_loans_caught": round(float((~predicted)[approved == 0].mean()), 4)
    }


def calibration(approved, scores):
    bands = np.minimum((scores * 10).astype(int), 9)
    return [
        {
            "band": f"{b * 10} to {b * 10 + 10}%",
            "loans": int((bands == b).sum()),
            "predicted": round(float(scores[bands == b].mean()), 3),
            "actual": round(float(approved[bands == b].mean()), 3)
        }
        for b in range(10) if (bands == b).any()
    ]


def compare_groups(df, column, names):
    rows = []
    for name in names:
        group = df[df[column] == name]
        rows.append({
            "group": name,
            "loans": len(group),
            "actual_approval_rate": round(float(group["approved"].mean()), 3),
            "model_approval_rate": round(float(group["predicted"].mean()), 3),
            "approved_loans_caught": round(float(group.loc[group["approved"] == 1, "predicted"].mean()), 3)
        })
    # First group is the reference, lenders usually worry below 0.8
    for row in rows:
        row["impact_ratio"] = round(row["model_approval_rate"] / rows[0]["model_approval_rate"], 3)
    return rows


def main():
    booster = xgb.Booster(model_file="model/loan_approval.ubj")
    threshold = json.loads(Path("model/metadata.json").read_text())["threshold"]

    test = load_year(TEST_YEAR)
    approved = test["approved"].to_numpy()
    scores = booster.predict(xgb.DMatrix(test[FEATURES]))
    no_value = booster.predict(xgb.DMatrix(test[FEATURES].assign(loan_to_value=np.nan)))
    test["predicted"] = scores >= threshold

    report = {
        "test_year": TEST_YEAR,
        "test_loans": len(test),
        "actual_approval_rate": round(float(approved.mean()), 4),
        "model": summarize(approved, scores, threshold),
        "model_without_property_value": summarize(approved, no_value, threshold),
        "dti_only_baseline_auc": round(roc_auc_score(approved, -test["dti"]), 4),
        "calibration": calibration(approved, scores),
        "fairness": {
            column: compare_groups(test, column, names) for column, names in GROUPS.items()
        }
    }
    Path("reports").mkdir(exist_ok=True)
    Path("reports/evaluation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
