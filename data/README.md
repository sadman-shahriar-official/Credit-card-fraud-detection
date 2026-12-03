# Dataset

`creditcard_fraud.csv` — credit card transactions made by European
cardholders over two days in September 2013.

- 284,807 transactions, 31 columns.
- 492 transactions (0.17%) are fraud.
- `Time`: seconds elapsed since the first transaction in the file.
- `V1`–`V28`: anonymised principal components, produced from the
  original transaction features. Their meanings are not available,
  so they are used as they are.
- `Amount`: the transaction amount.
- `Class`: the target — 1 for fraud, 0 for legitimate.

The file is 144 MB, so it is not stored in this repository. Download
`creditcard.csv` from Kaggle (search "Credit Card Fraud Detection")
and save it in this folder as `creditcard_fraud.csv`.

## Notes

- There are no missing values.
- The file contains 1,081 exact duplicate rows. They are removed
  before modelling, leaving 283,726 transactions and 473 frauds
  (0.17%).
- Fraud is rare and unevenly spread across the day: the fraud rate
  is highest around 02:00 (1.45%) and 04:00 (1.04%).
- Fraud amounts average $123.87 against $88.41 for legitimate
  transactions, but the median fraud amount is lower ($9.82 vs
  $22.00) — most frauds are small, with a few large ones.
