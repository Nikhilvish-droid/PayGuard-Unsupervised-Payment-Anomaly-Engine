from pathlib import Path
import joblib
import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_score, recall_score, average_precision_score, roc_auc_score, confusion_matrix

data_dir = Path(__file__).parent.parent/'data'
model_dir = Path(__file__).parent.parent/'models'

df = pd.read_csv(data_dir/'fraud_transaction.csv')

df['trans_date_trans_time'] = pd.to_datetime(df['trans_date_trans_time'])
df = df.sort_values('trans_date_trans_time').reset_index(drop=True)

df['hour'] = df['trans_date_trans_time'].dt.hour
df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)

features = ['amt', 'hour_sin', 'hour_cos']

# old transactions for training and the newest 30% for testing
split = int(len(df) * 0.7)
train, test = df[:split], df[split:]

scaler = StandardScaler()
X_train = scaler.fit_transform(train[features])
X_test = scaler.transform(test[features])

iso_model = IsolationForest(
    n_estimators=200,
    contamination=0.02,
    random_state=42
)
print("loaded isolation forest model")

# is_fraud is not used in training
iso_model.fit(X_train)
print("model train successfully")


y_true = test['is_fraud']
y_pred = (iso_model.predict(X_test) == -1).astype(int)   # -1 means suspicious
score = -iso_model.score_samples(X_test)

print(f"flagged            : {y_pred.sum()} out of {len(y_pred)}")
print(f"precision          : {precision_score(y_true, y_pred):.4f}")
print(f"recall             : {recall_score(y_true, y_pred):.4f}")
print(f"avg precision      : {average_precision_score(y_true, score):.4f}")
print(f"roc auc            : {roc_auc_score(y_true, score):.4f}")
print("confusion matrix   :")
print(confusion_matrix(y_true, y_pred))


joblib.dump({'model': iso_model, 'scaler': scaler, 'features': features}, model_dir/'isolation_forest.pkl')
print("done")
