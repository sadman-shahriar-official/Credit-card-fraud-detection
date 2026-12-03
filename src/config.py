"""Project settings for Credit Card Fraud Detection."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = PROJECT_ROOT / "data" / "raw" / "creditcard_fraud.csv"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
REPORTS = PROJECT_ROOT / "reports"
MODELS = PROJECT_ROOT / "models"

RANDOM_STATE = 42

# Target: 1 = fraudulent transaction, 0 = legitimate.
TARGET = "Class"

# Stratified 80/20 split, so the test set keeps the same fraud rate.
TEST_SIZE = 0.20

# Stratified 5-fold cross-validation for the fast models. Random Forest
# takes about 100 seconds per fit, so it uses 3 folds.
CV_FOLDS = 5
RF_CV_FOLDS = 3

# Cost assumptions. These are illustrative, stated openly in the README:
# they are not in the dataset. A missed fraud costs the transaction amount
# itself; a false alarm costs a manual review.
REVIEW_COST_PER_FALSE_ALARM = 10.0

# Decision bands used by the app.
HIGH_RISK_THRESHOLD = 0.50
REVIEW_THRESHOLD = 0.05
