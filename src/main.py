from pathlib import Path
import joblib
import pandas as pd
import numpy as np

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

base_dir = Path(__file__).parent.parent

# loading the model only once when the app starts
saved = joblib.load(base_dir/'models'/'isolation_forest.pkl')
model, scaler, features = saved['model'], saved['scaler'], saved['features']

app = FastAPI(title="PayGuard")


class Transaction(BaseModel):
    amt: float = Field(gt=0)
    hour: int = Field(ge=0, le=23)


@app.post("/predict")
def predict(data: Transaction):
    user_input = pd.DataFrame([{
        'amt': data.amt,
        'hour_sin': np.sin(2 * np.pi * data.hour / 24),
        'hour_cos': np.cos(2 * np.pi * data.hour / 24),
    }])
    user_input = scaler.transform(user_input[features])

    pred = model.predict(user_input)[0]
    score = -model.score_samples(user_input)[0]

    return {
        'suspicious': bool(pred == -1),   # -1 means suspicious
        'score': round(float(score), 3)
    }


# this should be at the end, it shows the html page on "/"
app.mount("/", StaticFiles(directory=base_dir/'frontend', html=True))
