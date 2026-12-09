
from fastapi import FastAPI
from pydantic import BaseModel, Field
import joblib
import pandas as pd
from pathlib import Path

app = FastAPI(
    title="Iris Flower Prediction API",
    description="Predict Iris flower species",
    version="1.0"
)

# Load trained model
MODEL_PATH = Path(__file__).with_name("iris_model.joblib")
model = joblib.load(MODEL_PATH)


class FlowerData(BaseModel):
    sepal_length: float = Field(gt=0)
    sepal_width: float = Field(gt=0)
    petal_length: float = Field(gt=0)
    petal_width: float = Field(gt=0)


@app.get("/")
def home():
    return {
        "message": "Iris Prediction API is running!",
        "docs": "/docs"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": True
    }


@app.post("/predict")
def predict(data: FlowerData):

    input_data = pd.DataFrame([{
        "sepal_length": data.sepal_length,
        "sepal_width": data.sepal_width,
        "petal_length": data.petal_length,
        "petal_width": data.petal_width
    }])

    prediction = model.predict(input_data)[0]
    probabilities = model.predict_proba(input_data)[0]

    return {
        "predicted_species": str(prediction),
        "confidence": round(float(max(probabilities)), 4)
    }
