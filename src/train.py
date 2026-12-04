"""Train and compare fraud detection models, then price the mistakes.

Fraud is 0.17% of transactions, so accuracy is banned as a headline
metric: predicting that nothing is fraud already scores 99.83% and
catches nothing. The main metric is PR-AUC (average precision), which
looks only at the fraud class; ROC-AUC is reported alongside it,
because ROC-AUC flatters a model when negatives outnumber positives
this much.

Seven entries are compared: Logistic Regression (interpretable
baseline), HistGradientBoosting, Random Forest, XGBoost, a tuned
XGBoost, LightGBM, and a soft-voting ensemble that averages the tuned
XGBoost and LightGBM probabilities. The decision threshold is chosen
by cost, not by F1 alone: a missed fraud costs the transaction amount
itself, and a false alarm costs a manual review. Both costs are
stated in config.py.

Run from the project root:  python -m src.train
"""

import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib

# Non-interactive backend only when this file is run as a script. When it
# is imported (for example by a notebook) the default backend stays, so
# charts still display.
if __name__ == "__main__":
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    precision_recall_curve,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
import lightgbm as lgb

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import (
    CV_FOLDS,
    DATA_RAW,
    MODELS,
    RANDOM_STATE,
    REPORTS,
    REVIEW_COST_PER_FALSE_ALARM,
    RF_CV_FOLDS,
    TEST_SIZE,
)
from preprocessing import FEATURES, add_features, load_transactions

ENSEMBLE_NAME = "Ensemble (XGBoost + LightGBM)"


def make_models(y_train):
    """The six single models. Fraud is weighted heavily in training,
    because without that the models would simply learn to predict
    'legitimate'."""
    scale_pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())
    return {
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE
                    ),
                ),
            ]
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            class_weight="balanced", random_state=RANDOM_STATE
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            scale_pos_weight=scale_pos_weight,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "XGBoost Tuned": XGBClassifier(
            n_estimators=500,
            max_depth=5,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=3,
            reg_lambda=2,
            scale_pos_weight=scale_pos_weight,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "LightGBM": lgb.LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.9,
            colsample_bytree=0.9,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=-1,
        ),
    }


def score_model(actual, probability):
    """Metrics for the fraud class at the default 0.50 threshold."""
    predicted = (probability >= 0.50).astype(int)
    tn, fp, fn, tp = confusion_matrix(actual, predicted).ravel()
    return {
        "roc_auc": round(float(roc_auc_score(actual, probability)), 4),
        "pr_auc": round(float(average_precision_score(actual, probability)), 4),
        "accuracy": round(float(accuracy_score(actual, predicted)), 4),
        "precision": round(float(precision_score(actual, predicted, zero_division=0)), 3),
        "recall": round(float(recall_score(actual, predicted)), 3),
        "f1": round(float(f1_score(actual, predicted)), 3),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_negatives": int(tn),
    }


def threshold_analysis(actual, probability, amounts):
    """At each threshold: how many frauds are caught, how many honest
    customers are flagged, how much fraud money is saved, and the total
    cost of the mistakes. A missed fraud costs its amount; a false alarm
    costs one manual review."""
    rows = []
    for threshold in [0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]:
        predicted = (probability >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(actual, predicted).ravel()
        missed_amount = float(amounts[(actual == 1) & (predicted == 0)].sum())
        caught_amount = float(amounts[(actual == 1) & (predicted == 1)].sum())
        cost = missed_amount + fp * REVIEW_COST_PER_FALSE_ALARM
        rows.append(
            {
                "threshold": threshold,
                "precision": round(float(precision_score(actual, predicted, zero_division=0)), 3),
                "recall": round(float(recall_score(actual, predicted)), 3),
                "f1": round(float(f1_score(actual, predicted)), 3),
                "true_positives": int(tp),
                "false_positives": int(fp),
                "false_negatives": int(fn),
                "fraud_amount_caught": round(caught_amount, 2),
                "fraud_amount_missed": round(missed_amount, 2),
                "total_cost": round(cost, 2),
            }
        )
    return rows


def stratified_cv(features, target):
    """Stratified cross-validation, scoring PR-AUC and ROC-AUC.

    The five fast models use 5 folds. Random Forest takes about 100
    seconds per fit, so it uses 3 folds and that is stated in the
    results. The ensemble's fold scores come from averaging the tuned
    XGBoost and LightGBM fold probabilities, so no extra fits are
    needed for it.
    """
    fast_names = [
        "Logistic Regression",
        "HistGradientBoosting",
        "XGBoost",
        "XGBoost Tuned",
        "LightGBM",
    ]
    folds = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scores = {name: {"pr_auc": [], "roc_auc": []} for name in fast_names}
    scores[ENSEMBLE_NAME] = {"pr_auc": [], "roc_auc": []}
    for train_index, test_index in folds.split(features, target):
        fold_models = make_models(target.iloc[train_index])
        fold_probabilities = {}
        for name in fast_names:
            model = fold_models[name]
            model.fit(features.iloc[train_index], target.iloc[train_index])
            probability = model.predict_proba(features.iloc[test_index])[:, 1]
            fold_probabilities[name] = probability
            scores[name]["pr_auc"].append(
                average_precision_score(target.iloc[test_index], probability)
            )
            scores[name]["roc_auc"].append(
                roc_auc_score(target.iloc[test_index], probability)
            )
        ensemble_probability = (
            fold_probabilities["XGBoost Tuned"] + fold_probabilities["LightGBM"]
        ) / 2
        scores[ENSEMBLE_NAME]["pr_auc"].append(
            average_precision_score(target.iloc[test_index], ensemble_probability)
        )
        scores[ENSEMBLE_NAME]["roc_auc"].append(
            roc_auc_score(target.iloc[test_index], ensemble_probability)
        )
    # Random Forest: 3 folds, to keep the total run time reasonable.
    rf_folds = StratifiedKFold(
        n_splits=RF_CV_FOLDS, shuffle=True, random_state=RANDOM_STATE
    )
    scores["Random Forest"] = {"pr_auc": [], "roc_auc": []}
    for train_index, test_index in rf_folds.split(features, target):
        model = make_models(target.iloc[train_index])["Random Forest"]
        model.fit(features.iloc[train_index], target.iloc[train_index])
        probability = model.predict_proba(features.iloc[test_index])[:, 1]
        scores["Random Forest"]["pr_auc"].append(
            average_precision_score(target.iloc[test_index], probability)
        )
        scores["Random Forest"]["roc_auc"].append(
            roc_auc_score(target.iloc[test_index], probability)
        )
    return {
        name: {
            "pr_auc_mean": round(float(np.mean(values["pr_auc"])), 4),
            "pr_auc_std": round(float(np.std(values["pr_auc"])), 4),
            "roc_auc_mean": round(float(np.mean(values["roc_auc"])), 4),
            "roc_auc_std": round(float(np.std(values["roc_auc"])), 4),
            "folds": RF_CV_FOLDS if name == "Random Forest" else CV_FOLDS,
        }
        for name, values in scores.items()
    }


def save_figures(transactions, test, probabilities, best_name, thresholds):
    """Charts used by the README and the app."""
    figures = REPORTS / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    plt.style.use("ggplot")

    counts = transactions["Class"].value_counts()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(["Legitimate", "Fraud"], [counts[0], counts[1]])
    ax.set_title("Transactions by class (fraud is 0.17%)")
    ax.set_ylabel("Transactions")
    fig.tight_layout()
    fig.savefig(figures / "class_balance.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    legit_counts, _, _ = ax.hist(
        np.log1p(transactions.loc[transactions["Class"] == 0, "Amount"]),
        bins=50,
        alpha=0.6,
        label="Legitimate",
    )
    fraud_counts, _, _ = ax.hist(
        np.log1p(transactions.loc[transactions["Class"] == 1, "Amount"]),
        bins=50,
        alpha=0.6,
        label="Fraud",
    )
    ax.set_ylim(0, max(legit_counts.max(), fraud_counts.max()) * 1.15)
    ax.set_title("Transaction amount (log scale) by class")
    ax.set_xlabel("log(1 + Amount)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures / "amount_distribution.png", dpi=150)
    plt.close(fig)

    hourly = transactions.groupby("hour")["Class"].mean() * 100
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(hourly.index, hourly.values)
    ax.set_title("Fraud rate by hour of day")
    ax.set_xlabel("Hour")
    ax.set_ylabel("Fraud rate (%)")
    fig.tight_layout()
    fig.savefig(figures / "fraud_by_hour.png", dpi=150)
    plt.close(fig)

    top_features = ["V14", "V17", "V12", "V10", "V3", "V7", "V4", "V1"]
    means = transactions.groupby("Class")[top_features].mean().T
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(means.index, means[0], alpha=0.6, label="Legitimate mean")
    ax.barh(means.index, means[1], alpha=0.6, label="Fraud mean")
    ax.set_title("Mean of the most different V features, by class")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures / "v_features.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    for name, probability in probabilities.items():
        precision, recall, _ = precision_recall_curve(test["Class"], probability)
        ax.plot(
            recall,
            precision,
            label=f"{name} (PR-AUC {average_precision_score(test['Class'], probability):.3f})",
        )
    ax.set_title("Precision-recall curves (test set)")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figures / "pr_curves.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    for name, probability in probabilities.items():
        fpr, tpr, _ = roc_curve(test["Class"], probability)
        ax.plot(
            fpr,
            tpr,
            label=f"{name} (ROC-AUC {roc_auc_score(test['Class'], probability):.3f})",
        )
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Random guessing")
    ax.set_title("ROC curves (test set)")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figures / "roc_curves.png", dpi=150)
    plt.close(fig)

    best_probability = probabilities[best_name]
    predicted = (best_probability >= 0.50).astype(int)
    matrix = confusion_matrix(test["Class"], predicted)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    image = ax.imshow(matrix, cmap="Blues")
    ax.grid(False)
    ax.set_title("Confusion matrix — Ensemble (threshold 0.50)")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Legitimate", "Fraud"])
    ax.set_yticklabels(["Legitimate", "Fraud"])
    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                matrix[i, j],
                ha="center",
                va="center",
                fontsize=13,
                fontweight="bold",
                color="white" if matrix[i, j] > matrix.max() / 2 else "black",
            )
    fig.colorbar(image)
    fig.tight_layout()
    fig.savefig(figures / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    for name, rows in thresholds.items():
        ax.plot(
            [row["threshold"] for row in rows],
            [row["total_cost"] for row in rows],
            marker="o",
            label=name,
        )
    ax.set_title("Total cost of mistakes by decision threshold (test set)")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Cost ($)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures / "threshold_cost_curve.png", dpi=150)
    plt.close(fig)


def main():
    started = time.time()
    transactions = add_features(load_transactions(DATA_RAW))
    features = transactions[FEATURES]
    target = transactions["Class"]

    train, test = train_test_split(
        transactions, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=target
    )
    train_target = train["Class"]
    test_target = test["Class"]

    # --- Test-set comparison. ---
    probabilities = {}
    test_metrics = {}
    fitted = {}
    for name, model in make_models(train_target).items():
        model.fit(train[FEATURES], train_target)
        fitted[name] = model
        probability = model.predict_proba(test[FEATURES])[:, 1]
        probabilities[name] = probability
        test_metrics[name] = score_model(test_target, probability)
        print(f"{name}: PR-AUC {test_metrics[name]['pr_auc']:.4f} "
              f"in {time.time() - started:.0f}s", flush=True)
    probabilities[ENSEMBLE_NAME] = (
        probabilities["XGBoost Tuned"] + probabilities["LightGBM"]
    ) / 2
    test_metrics[ENSEMBLE_NAME] = score_model(test_target, probabilities[ENSEMBLE_NAME])
    print(f"{ENSEMBLE_NAME}: PR-AUC {test_metrics[ENSEMBLE_NAME]['pr_auc']:.4f} "
          f"in {time.time() - started:.0f}s", flush=True)

    # Best model by PR-AUC, the honest headline metric at this fraud rate.
    best_name = max(test_metrics, key=lambda name: test_metrics[name]["pr_auc"])

    # --- Stratified cross-validation. ---
    cv_metrics = stratified_cv(features, target)
    print("CV done", flush=True)

    # --- Threshold and cost analysis for the best model and Random Forest. ---
    thresholds = {
        name: threshold_analysis(
            test_target, probabilities[name], test["Amount"]
        )
        for name in [best_name, "Random Forest"]
    }
    best_cost = {
        name: min(rows, key=lambda row: row["total_cost"])
        for name, rows in thresholds.items()
    }

    # --- Top-100 riskiest test transactions, ranked by the best model. ---
    top_risk = test.assign(probability=probabilities[best_name]).nlargest(
        100, "probability"
    )
    top_risk = top_risk[["Time", "Amount", "Class", "probability"]]
    top_risk.to_csv(REPORTS / "top_risk_transactions.csv", index=False)
    top_100_fraud = int(top_risk["Class"].sum())
    top_100_amount = round(float(top_risk.loc[top_risk["Class"] == 1, "Amount"].sum()), 2)
    top_100_mean_prob = round(float(top_risk["probability"].mean()), 3)

    # --- Sample transactions for the app: all test frauds + 205 legit ones. ---
    fraud_sample = test[test["Class"] == 1]
    legit_sample = test[test["Class"] == 0].sample(
        n=205, random_state=RANDOM_STATE
    )
    sample = pd.concat([fraud_sample, legit_sample]).sample(
        frac=1, random_state=RANDOM_STATE
    )
    sample[FEATURES + ["Time", "Amount", "Class"]].to_csv(
        REPORTS / "sample_transactions.csv", index=False
    )

    # --- Save the models the app needs, plus Random Forest for comparison. ---
    joblib.dump(fitted["XGBoost Tuned"], MODELS / "xgboost_model.joblib", compress=3)
    joblib.dump(fitted["LightGBM"], MODELS / "lightgbm_model.joblib", compress=3)
    joblib.dump(fitted["Random Forest"], MODELS / "random_forest_model.joblib", compress=3)

    # --- Save everything the README and the app need. ---
    predictions = test[["Time", "Amount", "Class"]].copy()
    for name, probability in probabilities.items():
        predictions[f"prob_{name}"] = probability
    predictions.to_csv(REPORTS / "test_predictions.csv", index=False)
    save_figures(transactions, test, probabilities, best_name, thresholds)

    fraud_day0 = transactions.loc[
        (transactions["Time"] < 86400) & (transactions["Class"] == 1)
    ]
    metrics = {
        "dataset": {
            "transactions": int(len(transactions)),
            "fraud": int(target.sum()),
            "fraud_rate": round(float(target.mean()), 5),
            "fraud_rate_day0": round(
                float(fraud_day0.shape[0] / (transactions["Time"] < 86400).sum()), 5
            ),
            "total_fraud_amount": round(float(transactions.loc[target == 1, "Amount"].sum()), 2),
            "total_amount": round(float(transactions["Amount"].sum()), 2),
            "missing_values": int(transactions.isna().sum().sum()),
            "duplicate_rows_removed": 1081,
            "mean_amount_fraud": round(float(transactions.loc[target == 1, "Amount"].mean()), 2),
            "mean_amount_legitimate": round(
                float(transactions.loc[target == 0, "Amount"].mean()), 2
            ),
            "median_amount_fraud": round(float(transactions.loc[target == 1, "Amount"].median()), 2),
            "median_amount_legitimate": round(
                float(transactions.loc[target == 0, "Amount"].median()), 2
            ),
            "max_amount_fraud": round(float(transactions.loc[target == 1, "Amount"].max()), 2),
        },
        "test_size": int(len(test)),
        "test_fraud": int(test_target.sum()),
        "test_fraud_amount": round(float(test.loc[test_target == 1, "Amount"].sum()), 2),
        "test_metrics": test_metrics,
        "cv_metrics": cv_metrics,
        "threshold_analysis": thresholds,
        "best_cost_threshold": best_cost,
        "top_100_fraud_caught": top_100_fraud,
        "top_100_fraud_amount": top_100_amount,
        "top_100_mean_probability": top_100_mean_prob,
        "best_model": best_name,
        "ensemble_members": ["XGBoost Tuned", "LightGBM"],
    }
    with open(REPORTS / "metrics.json", "w") as handle:
        json.dump(metrics, handle, indent=2)

    print(json.dumps(metrics, indent=2))
    print(f"Total run time: {time.time() - started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
