
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from pathlib import Path
from joblib import load
import pandas as pd

app = FastAPI(
    title="Customer Churn Prediction API",
    description="Predict customer churn using trained ML models",
    version="1.0"
)

# Load trained models
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

models = {
    "Logistic Regression": load(MODEL_DIR / "logistic_model.pkl"),
    "Random Forest": load(MODEL_DIR / "rf_model.pkl"),
    "XGBoost": load(MODEL_DIR / "xgb_model.pkl")
}


# Input data schema
class CustomerData(BaseModel):
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float


class PredictionRequest(BaseModel):
    model_name: str = "Random Forest"
    customer: CustomerData


@app.get("/")
def home():
    return {
        "message": "Customer Churn Prediction API is running"
    }


@app.get("/models")
def get_models():
    return {
        "available_models": list(models.keys())
    }


@app.post("/predict")
def predict_churn(request: PredictionRequest):

    if request.model_name not in models:
        raise HTTPException(
            status_code=400,
            detail="Invalid model name"
        )

    try:
        customer_data = pd.DataFrame([
            request.customer.model_dump()
        ])

        model = models[request.model_name]

        probability = float(
            model.predict_proba(customer_data)[0][1]
        )

        if probability > 0.6:
            risk = "High Risk"
        elif probability > 0.3:
            risk = "Medium Risk"
        else:
            risk = "Low Risk"

        prediction = int(probability > 0.5)

        return {
            "model_used": request.model_name,
            "prediction": prediction,
            "churn_probability": round(probability, 4),
            "risk_level": risk
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )
