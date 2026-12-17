from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

app = FastAPI(title="KNN Customer Intelligence API")

MODEL_PATH = Path("models/knn_pipeline.joblib")
model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None


@app.get("/health")
def health_check():
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict")
def predict(features: dict):
    if model is None:
        raise HTTPException(
            status_code=500,
            detail="Model not found. Run 'python -m src.train' first.",
        )

    try:
        df = pd.DataFrame([features])
        prediction = int(model.predict(df)[0])
        probability = float(model.predict_proba(df)[0][1])
        return {
            "churn_prediction": "Yes" if prediction == 1 else "No",
            "churn_probability": round(probability, 4),
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))