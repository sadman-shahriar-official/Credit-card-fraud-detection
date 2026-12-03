"""Load the transaction data and prepare the modelling features.

The V1–V28 columns are anonymised principal components, so they are used
as they are. Two features are added: the log of the transaction amount
(Amount is very skewed) and the hour of day, encoded as sine and cosine
so that hour 23 and hour 0 sit next to each other.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

V_FEATURES = [f"V{i}" for i in range(1, 29)]
FEATURES = V_FEATURES + ["log_amount", "sin_hour", "cos_hour"]


def load_transactions(path):
    """Read the raw file and remove exact duplicate rows."""
    transactions = pd.read_csv(path)
    transactions = transactions.drop_duplicates().reset_index(drop=True)
    return transactions


def add_features(transactions):
    """Add the engineered features to a copy of the transaction table."""
    transactions = transactions.copy()
    transactions["log_amount"] = np.log1p(transactions["Amount"])
    hour = (transactions["Time"] // 3600) % 24
    transactions["hour"] = hour
    transactions["sin_hour"] = np.sin(2 * np.pi * hour / 24)
    transactions["cos_hour"] = np.cos(2 * np.pi * hour / 24)
    return transactions
