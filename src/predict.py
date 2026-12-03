"""Score a single transaction with the trained fraud model.

The winning model is the soft-voting ensemble of the tuned XGBoost and
LightGBM models: a transaction's fraud probability is the average of
the two models' probabilities. Which model the app uses is decided by
reports/metrics.json, so this file stays correct even if the best
model changes after retraining.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import joblib
import pandas as pd

from config import HIGH_RISK_THRESHOLD, MODELS, REPORTS, REVIEW_THRESHOLD
from preprocessing import FEATURES


def risk_band(probability):
    """Turn a fraud probability into a plain-language band."""
    if probability >= HIGH_RISK_THRESHOLD:
        return "High"
    if probability >= REVIEW_THRESHOLD:
        return "Medium"
    return "Low"


def load_models():
    """Load the models the best model needs, as listed in metrics.json."""
    with open(REPORTS / "metrics.json") as handle:
        metrics = json.load(handle)
    if metrics["best_model"].startswith("Ensemble"):
        return [
            joblib.load(MODELS / "xgboost_model.joblib"),
            joblib.load(MODELS / "lightgbm_model.joblib"),
        ]
    if metrics["best_model"] == "Random Forest":
        return [joblib.load(MODELS / "random_forest_model.joblib")]
    if metrics["best_model"] == "XGBoost Tuned":
        return [joblib.load(MODELS / "xgboost_model.joblib")]
    if metrics["best_model"] == "LightGBM":
        return [joblib.load(MODELS / "lightgbm_model.joblib")]
    raise ValueError(f"Unknown best model in metrics.json: {metrics['best_model']}")


def score_transaction(features, models=None):
    """Score one transaction. `features` is a dict or Series with the
    columns listed in FEATURES. Returns (probability, band)."""
    if models is None:
        models = load_models()
    row = pd.DataFrame([features], columns=FEATURES)
    probabilities = [float(model.predict_proba(row)[0, 1]) for model in models]
    probability = float(sum(probabilities) / len(probabilities))
    return probability, risk_band(probability)


if __name__ == "__main__":
    from config import DATA_RAW
    from preprocessing import add_features, load_transactions

    transactions = add_features(load_transactions(DATA_RAW))
    fraud_example = transactions[transactions["Class"] == 1].iloc[0]
    legit_example = transactions[transactions["Class"] == 0].iloc[0]
    for label, example in [("Fraud example", fraud_example), ("Legitimate example", legit_example)]:
        probability, band = score_transaction(example[FEATURES])
        print(
            f"{label}: Amount ${example['Amount']:.2f}, "
            f"fraud probability {probability:.3f}, risk {band}, "
            f"actual {'fraud' if example['Class'] == 1 else 'legitimate'}"
        )
