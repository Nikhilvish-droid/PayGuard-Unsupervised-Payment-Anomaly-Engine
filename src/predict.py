from pathlib import Path
import joblib
import pandas as pd
import numpy as np

model_dir = Path(__file__).parent.parent/'models'

def load_model():
    saved = joblib.load(model_dir/'isolation_forest.pkl')
    return saved['model'], saved['scaler'], saved['features']

def user():
    amt = float(input("enter transaction amount : "))
    hour = int(input("enter hour of transaction (0 to 23) : "))

    hour_sin = np.sin(2 * np.pi * hour / 24)
    hour_cos = np.cos(2 * np.pi * hour / 24)

    user_input = pd.DataFrame([{
        'amt' : amt,
        'hour_sin' : hour_sin,
        'hour_cos' : hour_cos,
    }])

    model, scaler, features = load_model()
    user_input = scaler.transform(user_input[features])

    pred = model.predict(user_input)[0]
    score = -model.score_samples(user_input)[0]

    if pred == -1:
        print(f"suspicious transaction, please review it --> anomaly score {score:.3f}")
    else:
        print(f"normal transaction --> anomaly score {score:.3f}")



if __name__ == "__main__":
    user()
