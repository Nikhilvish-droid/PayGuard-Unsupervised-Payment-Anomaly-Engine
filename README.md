# PayGuard - Unsupervised Payment Anomaly Engine

An unsupervised machine learning project that flags unusual card transactions for review using an
Isolation Forest, with a small FastAPI web app to check a transaction.

## Overview

Given the **amount** and **hour** of a transaction, the model says whether it looks suspicious or
normal and gives an anomaly score (higher = more unusual). The fraud labels (`is_fraud`) are never
used to fit the models, only to compare them and check the results. You can try it from the web page
or with `predict.py` in the terminal.

## Project structure

```
PayGuard-Unsupervised-Payment-Anomaly-Engine/
├── data/
│   └── fraud_transaction.csv      # 50,000 card transactions
├── frontend/
│   ├── index.html                 # form to enter amount and hour
│   ├── script.js                  # calls the /predict API and shows the result
│   └── style.css
├── models/
│   └── isolation_forest.pkl       # saved model + scaler + feature names
├── notebooks/
│   ├── EDA.ipynb                  # first look at the data
│   ├── clustering.ipynb           # comparing 7 clustering models
│   └── anomaly_detection.ipynb    # feature selection, model comparison, final model
├── src/
│   ├── train.py                   # script version of the final training
│   ├── predict.py                 # CLI script for checking one transaction
│   └── main.py                    # FastAPI app (API + web page)
├── requirements.txt
└── README.md
```

## Dataset

A 50,000-row sample of simulated credit card transactions, from January 2019 to June 2020. Each row
is one transaction, with columns such as:

- **Transaction**: `trans_date_trans_time`, `amt`, `category`, `merchant`
- **Customer**: `cc_num`, `gender`, `dob`, `job`, `city`, `state`
- **Location**: `lat`, `long`, `merch_lat`, `merch_long`
- **Label**: `is_fraud` (used only for evaluation)

Only 290 of the 50,000 transactions (0.58%) are fraud, so accuracy is misleading here: calling
everything normal would already give 99.4%. Look at precision, recall and average precision instead.

## Approach

1. **EDA** (`notebooks/EDA.ipynb`) — checked nulls, duplicates, the amount range and the fraud count.
2. **Clustering** (`notebooks/clustering.ipynb`) — compared KMeans, MiniBatchKMeans, Gaussian Mixture,
   Agglomerative, Birch, DBSCAN and HDBSCAN. KMeans with 8 clusters was the best fit, but its
   silhouette score was only about 0.27, and it did not find fraud better than simply picking the
   highest amounts.
3. **Features** (`notebooks/anomaly_detection.ipynb`) — hour is converted to `hour_sin` and `hour_cos`,
   so that 23:00 and 00:00 are close to each other. Features comparing the amount with the usual
   amount of the category and card, and age, were also tried, but `amt` + hour had the best average
   precision on the validation data.
4. **Model comparison** — Isolation Forest, Local Outlier Factor, One Class SVM and Elliptic Envelope,
   plus a "highest amount" baseline. Data is split by time, so models are always tested on newer
   transactions than they were trained on.
5. **Final model** (`src/train.py`) — `StandardScaler` + `IsolationForest` with 200 trees and
   `contamination=0.02`, which means around 2% of transactions get flagged. Trained on the oldest 70%
   and tested on the newest 30%.
6. **Prediction** (`src/predict.py` and `src/main.py`) — both load the saved model and apply the same
   steps to a new transaction.

## Getting started

```bash
pip install -r requirements.txt

# retrain the model and print the evaluation
python src/train.py

# check one transaction in the terminal
python src/predict.py

# start the web app, then open http://127.0.0.1:8000
uvicorn src.main:app --reload
```

To run the notebooks, also install `jupyter matplotlib seaborn scipy plotly`.

### API

`POST /predict` with an amount greater than 0 and an hour from 0 to 23:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"amt": 950, "hour": 23}'
```

```json
{"suspicious": true, "score": 0.745}
```

## Model evaluation

Final model on the newest 15,000 transactions (91 of them fraud):

- Flagged --> 265
- Precision --> 19.25%
- Recall --> 56.04%
- Average precision --> 0.2135
- ROC AUC --> 0.8783

Confusion matrix (rows = actual, columns = predicted):

|                  | Predicted normal | Predicted suspicious |
|------------------|-----------------:|---------------------:|
| Actual not fraud | 14,695           | 214                  |
| Actual fraud     | 40               | 51                   |

Model comparison on the same test data, flagging the 300 most suspicious transactions for each model:

| Model | Avg precision | ROC AUC | Fraud caught (of 91) |
|---|---:|---:|---:|
| Isolation Forest | 0.214 | 0.878 | 57 |
| Elliptic Envelope | 0.200 | 0.871 | 60 |
| Baseline (highest amount) | 0.200 | 0.866 | 60 |
| One Class SVM | 0.149 | 0.884 | 51 |
| Local Outlier Factor | 0.013 | 0.731 | 4 |

About 1 in 5 flagged transactions is really fraud, compared with about 1 in 165 overall. But
Isolation Forest is not clearly better than just checking for high amounts.

## Notes / what's next

- **The model mostly depends on the amount.** It flags transactions above roughly $280 to $360, and the
  hour only moves that limit a little. Small-amount fraud is missed.
- An anomaly is not always fraud, so flagged transactions should be reviewed by a person and not
  blocked automatically.
- The data is simulated, so results on real transactions may be different.
- Ideas to try: card behaviour features (number of transactions in the last 24 hours, time since the
  last one), and a supervised model using `is_fraud` with the transaction category to see how much
  the labels help.
