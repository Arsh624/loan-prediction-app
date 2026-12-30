import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score

sys.path.append(str(Path(__file__).resolve().parent.parent))
from dataset import hide_some_property_values, load_year
from features import FEATURES, MONOTONE

MODEL_DIR = Path("model")
TRAIN_YEARS = [2022, 2023]
VALIDATION_YEAR = 2024


def pick_threshold(approved, scores):
    # Approve the same share of loans that lenders really approved
    return round(float(np.quantile(scores, 1 - approved.mean())), 2)


def main():
    train = pd.concat(load_year(year) for year in TRAIN_YEARS)
    train = hide_some_property_values(train)
    validation = load_year(VALIDATION_YEAR)
    print(f"{len(train):,} training loans, {len(validation):,} validation loans")

    model = xgb.XGBClassifier(
        n_estimators=1500,
        learning_rate=0.1,
        max_depth=5,
        min_child_weight=50,
        subsample=0.8,
        colsample_bytree=0.8,
        monotone_constraints=MONOTONE,
        eval_metric="logloss",
        early_stopping_rounds=30,
        random_state=42
    )
    model.fit(
        train[FEATURES], train["approved"],
        eval_set=[(validation[FEATURES], validation["approved"])],
        verbose=100
    )

    scores = model.predict_proba(validation[FEATURES])[:, 1]
    threshold = pick_threshold(validation["approved"], scores)
    print("validation AUC", round(roc_auc_score(validation["approved"], scores), 4))
    print("threshold", threshold)

    MODEL_DIR.mkdir(exist_ok=True)
    booster = model.get_booster()[:model.best_iteration + 1]
    booster.save_model(MODEL_DIR / "loan_approval.ubj")
    metadata = {
        "threshold": threshold,
        "default_interest_rate": float(validation["interest_rate"].median()),
        "train_years": TRAIN_YEARS,
        "validation_year": VALIDATION_YEAR,
        "training_loans": len(train)
    }
    (MODEL_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
