"""
FastAPI endpoints for DriftGuard.
Provides /predict, /health, and /drift_report endpoints.
"""

from fastapi import FastAPI, HTTPException, File, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List, Optional
import pandas as pd
import numpy as np
from io import StringIO
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent))
import config
from model.predict import load_current_model, predict
from monitoring.drift_check import DriftDetector
from graph.workflow import DriftGuardWorkflow

app = FastAPI(
    title="DriftGuard API",
    description="Production ML Drift & Data Quality Monitor",
    version="1.0.0"
)

# Global instances (lazy loaded)
_model = None
_drift_detector = None
_workflow = None

def get_model():
    """Lazy load the model."""
    global _model
    if _model is None:
        _model = load_current_model()
    return _model

def get_drift_detector():
    """Lazy load drift detector."""
    global _drift_detector
    if _drift_detector is None:
        _drift_detector = DriftDetector()
    return _drift_detector

def get_workflow():
    """Lazy load workflow."""
    global _workflow
    if _workflow is None:
        _workflow = DriftGuardWorkflow()
    return _workflow

# Request/Response models
class PredictionRequest(BaseModel):
    """Single transaction prediction request."""
    features: List[float]  # V1-V28, Amount
    
    class Config:
        schema_extra = {
            "example": {
                "features": [0.0] * 29  # 28 PCA features + Amount
            }
        }

class PredictionResponse(BaseModel):
    """Prediction response."""
    prediction: int  # 0 = normal, 1 = fraud
    fraud_probability: float
    model_version: str

class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    model_loaded: bool
    drift_detector_ready: bool

# Endpoints

@app.get("/", response_model=dict)
async def root():
    """Root endpoint with API info."""
    return {
        "service": "DriftGuard",
        "version": "1.0.0",
        "description": "ML Drift & Data Quality Monitor",
        "endpoints": {
            "health": "/health",
            "predict": "/predict",
            "predict_batch": "/predict/batch",
            "drift_report": "/drift_report"
        }
    }

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """
    Health check endpoint.
    Returns service status and component readiness.
    """
    try:
        model = get_model()
        detector = get_drift_detector()
        
        return HealthResponse(
            status="healthy",
            model_loaded=model is not None,
            drift_detector_ready=detector is not None
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Health check failed: {str(e)}")

@app.post("/predict", response_model=PredictionResponse)
async def predict_single(request: PredictionRequest):
    """
    Predict fraud for a single transaction.
    
    Example:
        POST /predict
        {"features": [0.0, 0.1, ...]}  # 29 features
    """
    try:
        model = get_model()
        
        # Convert to DataFrame (model was trained on DataFrames)
        feature_names = [f'V{i}' for i in range(1, 29)] + ['Amount']
        df = pd.DataFrame([request.features], columns=feature_names)
        
        # Predict
        prediction = model.predict(df)[0]
        probability = model.predict_proba(df)[0, 1]
        
        return PredictionResponse(
            prediction=int(prediction),
            fraud_probability=float(probability),
            model_version="v1"  # TODO: Get from MLflow
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@app.post("/predict/batch")
async def predict_batch(file: UploadFile = File(...)):
    """
    Predict on a batch CSV file.
    Also triggers drift detection workflow.
    
    Returns predictions + drift report.
    """
    try:
        # Read CSV
        content = await file.read()
        df = pd.read_csv(StringIO(content.decode('utf-8')))
        
        # Save temporarily for workflow
        temp_path = config.DATA_DIR / "temp_batch.csv"
        df.to_csv(temp_path, index=False)
        
        # Run drift detection workflow
        workflow = get_workflow()
        workflow_result = workflow.run(str(temp_path))
        
        # Get predictions
        model = get_model()
        X = df.drop('Class', axis=1) if 'Class' in df.columns else df
        predictions = model.predict(X)
        probabilities = model.predict_proba(X)[:, 1]
        
        # Clean up
        temp_path.unlink()
        
        return {
            "predictions": predictions.tolist(),
            "probabilities": probabilities.tolist(),
            "n_fraud_detected": int(predictions.sum()),
            "drift_report": {
                "drift_score": workflow_result['drift_report'].get('drift_score', 0),
                "severity": workflow_result['drift_report'].get('severity', 'UNKNOWN'),
                "decision": workflow_result['decision'],
                "alerts_sent": workflow_result['alerts_sent']
            }
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")

@app.get("/drift_report")
async def get_drift_report(batch_path: str):
    """
    Get drift report for a specific batch file.
    
    Example:
        GET /drift_report?batch_path=data/incoming/batch_003.csv
    """
    try:
        detector = get_drift_detector()
        
        # Load batch
        df = pd.read_csv(batch_path)
        if 'Class' in df.columns:
            df = df.drop('Class', axis=1)
        
        # Detect drift
        result = detector.detect(df)
        
        return {
            "batch_path": batch_path,
            "drift_score": result['drift_score'],
            "severity": result['severity'],
            "is_severe": result['is_severe'],
            "is_moderate": result['is_moderate'],
            "drifted_features": result['drifted_features'],
            "n_drifted_features": result['n_drifted_features'],
            "total_features": result['total_features']
        }
    
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Batch file not found: {batch_path}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Drift detection failed: {str(e)}")

# Run with: uvicorn api:app --reload
if __name__ == "__main__":
    import uvicorn
    print("🚀 Starting DriftGuard API...")
    print("📖 Docs available at: http://localhost:8000/docs")
    uvicorn.run(app, host="0.0.0.0", port=8000)
