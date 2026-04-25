from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from pydantic import BaseModel
from typing import List, Dict, Optional, Any
from prometheus_fastapi_instrumentator import Instrumentator
from src.monitoring.prometheus_metrics import PREDICTION_CONFIDENCE
import pandas as pd
import uvicorn
import logging

from src.retraining.retrain import check_and_retrain
from src.deployment.deploy import load_model, save_model
from src.train.train import start_training
from src.train.train_lightgbm import make_numeric

app = FastAPI(
    title="Fraud Detection API", 
    description="MLOps model serving pipeline with dynamic retraining and drift simulation.",
    version="1.0.0"
)

# Start Prometheus API Exporter
Instrumentator().instrument(app).expose(app)

# ======== Schemas ========
class TrainRequest(BaseModel):
    strategy: str = "cw"
    model: str = "lgmb"

class DriftRequest(BaseModel):
    reference_data: str = "data/preprocessed/processed_test.csv"
    current_data: str = "data/preprocessed/simulated_drifted_data.csv"
    threshold: float = 0.05
    ratio: float = 0.2

class InferenceDictRequest(BaseModel):
    features: List[Dict[str, Any]]


# ======== Endpoints ========

@app.get("/", include_in_schema=False)
def root():
    """Redirects the root URL to the interactive Swagger UI documentation."""
    return RedirectResponse(url='/docs')

@app.post("/train")
def train_model(req: TrainRequest):
    """
    Dynamically execute specific models via choice. 
    Examples: strategy="cw", model="lgmb" 
    """
    try:
        if req.strategy == 'cw' and req.model == 'cel':
            trained_model, trained_model_cel, X_val, y_val = start_training(req.strategy, req.model)
            path = save_model(trained_model_cel)
        else:
            trained_model, X_val, y_val = start_training(req.strategy, req.model)
            path = save_model(trained_model)
            
        return {"status": "success", "message": f"Model trained and saved to {path}"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/simulate-drift")
def simulate_drift(req: DriftRequest):
    """
    Hook to simulate incoming drifted batches, triggers the `detect_drift` logic, 
    and automatically retrains and saves the new model dynamically!
    """
    try:
        retrained = check_and_retrain(
            reference_data_path=req.reference_data,
            current_data_path=req.current_data,
            strategy="cw",
            model="lgmb",
            threshold=req.threshold,
            feature_drift_ratio=req.ratio
        )
        return {
            "status": "success", 
            "drift_detected": True, 
            "retrained": retrained,
            "message": "View MLflow tracking server for specific parameters logged." if retrained else "No retraining triggered."
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/sample-payload")
def get_sample_payload():
    """
    Returns a perfectly formatted active 1-row payload for /predict 
    based on the locally generated testing baseline.
    """
    try:
        sample_df = pd.read_csv("data/preprocessed/processed_test.csv", nrows=1)
        # Assuming the inference endpoint should not receive the target metric or metadata IDs
        cols_to_drop = [col for col in ['isFraud', 'TransactionID'] if col in sample_df.columns]
        if cols_to_drop:
            sample_df = sample_df.drop(columns=cols_to_drop)
        return {"features": sample_df.to_dict(orient="records")}
    except Exception as e:
        raise HTTPException(status_code=500, detail="Cannot load default payload: " + str(e))


@app.post("/predict")
def predict(req: InferenceDictRequest):
    """
    Executes live inference utilizing the `active_model.pkl`
    """
    try:
        model = load_model("active_model.pkl")
        
        # Cast Pydantic dict layout cleanly to pandas format matching LightGBM constraints
        df = pd.DataFrame(req.features)
        
        # Strip metadata columns safely
        cols_to_drop = [col for col in ['isFraud', 'TransactionID'] if col in df.columns]
        if cols_to_drop:
            df = df.drop(columns=cols_to_drop)
            
        # Convert object types sequentially as LightGBM expects strict numeric encoding!
        df = make_numeric(df)
        
        predictions = model.predict(df).tolist()
        
        try:
            probs_array = model.predict_proba(df)[:, 1]
            probabilities = probs_array.tolist()
            
            # Observe probabilities via Prometheus Histogram
            for prob in probabilities:
                PREDICTION_CONFIDENCE.observe(prob)
        except:
            probabilities = None
            
        return {
            "status": "success", 
            "predictions": predictions, 
            "probabilities": probabilities
        }
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="No active model detected! Please invoke POST /train first.")
    except Exception as e:
        raise HTTPException(
            status_code=400, 
            detail=f"Model Prediction Failed. This usually occurs because the JSON payload passed to predictions does not match the exact column features the model was trained on! Please use GET /sample-payload to grab a real row of data. Raw Error: {str(e)[:300]}..."
        )


if __name__ == "__main__":
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
