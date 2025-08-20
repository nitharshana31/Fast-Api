from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np

# Load model artifacts
model_artifacts = joblib.load("model.pkl")
model = model_artifacts["model"]
target_names = model_artifacts["target_names"]
feature_names = model_artifacts["feature_names"]

# FastAPI app
app = FastAPI(title="Iris ML API", description="Classify iris flowers")

# Input schema
class PredictionInput(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

# Output schema
class PredictionOutput(BaseModel):
    prediction: str
    confidence: float

@app.get("/")
def health_check():
    return {"status": "healthy", "message": "ML Model API is running"}

@app.post("/predict", response_model=PredictionOutput)
def predict(input_data: PredictionInput):
    try:
        features = np.array([[input_data.sepal_length, input_data.sepal_width,
                              input_data.petal_length, input_data.petal_width]])
        probs = model.predict_proba(features)[0]
        pred_class = model.predict(features)[0]

        return PredictionOutput(
            prediction=target_names[pred_class],
            confidence=float(np.max(probs))
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/model-info")
def model_info():
    return {
        "model_type": "RandomForestClassifier",
        "problem_type": "classification",
        "features": feature_names.tolist(),
        "classes": target_names.tolist()
    }
