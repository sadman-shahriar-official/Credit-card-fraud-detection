# Credit Card Fraud Detection

Catch fraudulent credit card transactions before the money is gone,
while flagging as few honest customers as possible.

Fraud is 0.17% of transactions. This project builds a classification
model on 283,726 European card transactions, compares seven models,
and turns the best model's probabilities into a review decision —
which transactions to block, which to send to a human analyst, and
what each choice costs.

## Results

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 | CV PR-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.963 | 0.679 | 0.056 | 0.874 | 0.105 | 0.718 ± 0.017 |
| Random Forest | 0.930 | 0.804 | 0.985 | 0.705 | 0.822 | 0.830 ± 0.025 |
| HistGradientBoosting | 0.959 | 0.720 | 0.399 | 0.811 | 0.535 | 0.748 ± 0.033 |
| XGBoost | 0.973 | 0.809 | 0.639 | 0.821 | 0.719 | 0.829 ± 0.010 |
| XGBoost Tuned | 0.977 | 0.819 | 0.843 | 0.789 | 0.815 | 0.844 ± 0.010 |
| LightGBM | 0.972 | 0.804 | 0.890 | 0.768 | 0.825 | 0.835 ± 0.018 |
| **Ensemble (XGBoost + LightGBM)** | **0.977** | **0.822** | **0.892** | **0.779** | **0.831** | **0.845 ± 0.010** |

The ensemble — the average of the tuned XGBoost and LightGBM
probabilities — is the best model on PR-AUC on the test set and in
cross-validation. Its test-set confusion matrix (threshold 0.50) is
[[56642, 9], [21, 74]]: 74 of the 95 test frauds caught, with only
9 honest customers flagged.

PR-AUC is the headline metric here, not ROC-AUC and never accuracy.
ROC-AUC flatters a model when negatives outnumber positives this
much — even Logistic Regression scores 0.963 on ROC-AUC while its
precision is 0.056, meaning 19 of every 20 transactions it flags
are innocent. Accuracy is meaningless: predicting that nothing is
fraud already scores 99.83% and catches nothing, so accuracy is
left out of the table entirely. All models are compared with
stratified cross-validation as well as on a held-out test set
(56,746 transactions, 95 frauds). Random Forest used 3-fold
cross-validation because it takes about 100 seconds per fit; the
other models used 5 folds.

## What the data shows

- **Imbalance:** 473 frauds in 283,726 transactions (0.17%).
  Fraud is only 0.23% of the money — $58,591 of $25,102,002 —
  because most frauds are small.
- **Time of day:** fraud concentrates in the small hours. The
  fraud rate is 1.45% at 02:00 and 1.04% at 04:00, against
  0.05–0.17% during the day. Day 1 of the data had a slightly
  higher fraud rate than day 2 (0.19% vs 0.14%).
- **Amount:** fraud averages $123.87 against $88.41 for legitimate
  transactions, but the median fraud is only $9.82 against
  $22.00 — most frauds are small, with a few large ones. The
  largest single fraud is $2,125.87.
- **The V features:** fraud transactions sit far from legitimate
  ones on a few components. On V14, V3, V17, V12 and V10, fraud
  averages roughly −5.5 to −6.8 where legitimate transactions
  average about 0; on V4 fraud averages +4.5. These gaps are what
  the tree models learn from.
- **Duplicates:** the raw file contains 1,081 exact duplicate rows.
  They are removed before modelling, leaving 283,726 transactions
  and 473 frauds. There are no missing values.

![Transactions by class](reports/figures/class_balance.png)
![Fraud rate by hour](reports/figures/fraud_by_hour.png)
![Amount distribution](reports/figures/amount_distribution.png)
![V feature means by class](reports/figures/v_features.png)
![Precision-recall curves](reports/figures/pr_curves.png)

## From probability to a decision

A model output is not a decision. Thresholds were compared by cost,
using illustrative assumptions: a missed fraud costs the transaction
amount itself, and a false alarm costs a $10 manual review. Doing
nothing — catching no fraud at all — costs $14,766.31 on the test
set, which is the total fraud amount in it.

| Threshold | Flagged | Frauds caught | Fraud money caught | False alarms | Total cost |
| --- | --- | --- | --- | --- | --- |
| 0.05 | 181 | 81 | $12,167.00 | 100 | $3,599.31 |
| 0.10 | 124 | 77 | $10,983.52 | 47 | $4,252.79 |
| 0.20 | 101 | 77 | $10,983.52 | 24 | $4,022.79 |
| 0.30 | 91 | 75 | $10,977.54 | 16 | $3,948.77 |
| 0.40 | 87 | 75 | $10,977.54 | 12 | $3,908.77 |
| 0.50 | 83 | 74 | $10,973.75 | 9 | $3,882.56 |
| 0.60 | 82 | 74 | $10,973.75 | 8 | $3,872.56 |
| 0.70 | 80 | 73 | $10,954.71 | 7 | $3,881.60 |
| 0.80 | 77 | 73 | $10,954.71 | 4 | $3,851.60 |
| 0.90 | 74 | 71 | $10,714.78 | 3 | $4,081.53 |

The cheapest threshold by cost alone is 0.05 ($3,599.31), but the
cost curve is almost flat: 0.50 costs only $283 more and flags 91
fewer honest customers. The recommended operating threshold is
therefore **0.50** — it catches 74 of the 95 test frauds (78%) and
$10,973.75 of the $14,766.31 at risk, with 9 false alarms, for a
total cost of $3,882.56. That is $10,883.75 cheaper than doing
nothing. A team with more review capacity could drop to 0.05 and
catch 7 more frauds for $283 less in total cost, at the price of
100 reviews instead of 9.

The 100 test transactions with the highest predicted fraud
probability are listed in `reports/top_risk_transactions.csv`.
Their mean predicted probability is 0.857, and 76 of the 100 are
actually fraud — this is the list an analyst team would work
through first, and it contains $10,981.30 of fraud money.

## Project structure

```
credit-card-fraud-detection/
├── app.py                  # Streamlit web app (Fraud Operations Centre)
├── requirements.txt        # Pinned dependencies
├── .streamlit/
│   └── config.toml         # Dark theme for the app
├── data/
│   ├── README.md           # Dataset description and column definitions
│   └── raw/
│       └── creditcard_fraud.csv
├── notebooks/
│   ├── 01_exploratory_data_analysis.ipynb
│   └── 02_model_training_and_evaluation.ipynb
├── src/
│   ├── config.py           # Paths, constants and cost assumptions
│   ├── preprocessing.py    # Loading, de-duplication, feature engineering
│   ├── train.py            # Train, evaluate and save all models
│   └── predict.py          # Score a single transaction
├── models/
│   ├── xgboost_model.joblib
│   ├── lightgbm_model.joblib
│   └── random_forest_model.joblib
└── reports/
    ├── metrics.json
    ├── top_risk_transactions.csv
    ├── sample_transactions.csv
    ├── test_predictions.csv
    └── figures/
        ├── class_balance.png
        ├── amount_distribution.png
        ├── fraud_by_hour.png
        ├── v_features.png
        ├── pr_curves.png
        ├── roc_curves.png
        ├── confusion_matrix.png
        └── threshold_cost_curve.png
```

## How to run

Install the dependencies:

```bash
pip install -r requirements.txt
```

Retrain all seven models and regenerate the metrics, figures and
model files:

```bash
python -m src.train
```

Score two example transactions (one fraud, one legitimate):

```bash
python -m src.predict
```

Run the web app:

```bash
streamlit run app.py
```

The app is a Fraud Operations Centre: a live transaction simulator
that scores real transactions with the trained ensemble, an analyst
triage queue built from the top-100 riskiest transactions, model
comparison with the precision-recall curves, and fraud patterns by
hour, amount and V feature.

## Method

1. **Exploratory analysis** — class balance, fraud rate by hour
   and day, amount distributions by class, mean gaps in the V1–V28
   features, missing values (none found) and exact duplicates
   (1,081 removed).
2. **Preprocessing** — exact duplicate rows are dropped. Two
   features are added: the log of the transaction amount (Amount
   is very skewed) and the hour of day, encoded as sine and cosine
   so that hour 23 and hour 0 sit next to each other. The V1–V28
   components are used as they are. An `is_night` flag for hours
   00:00–05:00 was tested and dropped: it changed PR-AUC by less
   than 0.01 in either direction depending on the model.
3. **Modelling** — Logistic Regression (interpretable baseline),
   Random Forest, HistGradientBoosting, XGBoost, a tuned XGBoost,
   LightGBM, and a soft-voting ensemble averaging the tuned XGBoost
   and LightGBM probabilities. Fraud is weighted heavily in
   training (class weights / scale_pos_weight), because without
   that the models would simply learn to predict "legitimate".
   Trained on a stratified 80/20 split (seed 42) and compared with
   stratified cross-validation.
4. **Evaluation** — PR-AUC as the main metric, with ROC-AUC,
   precision, recall, F1 and confusion matrices. Thresholds are
   compared by the cost of their mistakes, not by F1 alone.
5. **Deployment** — the two ensemble member models are saved and
   served through a Streamlit app that scores real transactions
   and supports an analyst triage workflow.

## Dataset

`creditcard_fraud.csv` — credit card transactions made by European
cardholders over two days in September 2013. 284,807 transactions,
31 columns, 492 (0.17%) fraud. There are no missing values. The file
is 144 MB, so it is listed in `.gitignore`; download it from Kaggle
(search "Credit Card Fraud Detection") and place it in `data/raw/`
(see `data/README.md`).

## Limitations

- The V1–V28 features are anonymised principal components, so the
  model cannot say *why* a transaction looks fraudulent in plain
  language — only which components drive the score.
- The data covers two days only, with no card or customer
  identifier, so transaction velocity (many transactions on one
  card in an hour) cannot be used as a feature. Real fraud systems
  lean heavily on exactly that.
- The $10 review cost is an illustrative assumption used to
  compare thresholds, not a measured value.
- With only 95 frauds in the test set, small changes in how many
  are caught move PR-AUC and recall noticeably. The
  cross-validation scores (ensemble PR-AUC 0.845 ± 0.010) are the
  more stable guide.
- The model scores transactions, it does not prove fraud. Every
  flagged transaction still needs a human decision.

## Future work

- Add probability calibration and check that predicted
  probabilities match observed fraud rates.
- If card identifiers become available, add velocity features
  (transactions and total amount per card in the last hour).
- Use a different threshold for high-value transactions: review a
  $2,000 transaction at a lower score than a $10 one.
- Try CatBoost and a stacked model on top of the three tree
  models, and test whether the ensemble still wins.
- Monitor the model over time: fraud patterns change, so a model
  trained once will drift.
