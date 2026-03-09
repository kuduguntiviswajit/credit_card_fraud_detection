from fastapi import FastAPI, HTTPException
from src.api.schemas import TransactionInput, PredictionOutput, HealthResponse
from src.api.predict import load_model, run_prediction
import time
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)

# Load model once at startup
model = load_model()

app = FastAPI(
    title="Fraud Detection API",
    description="Real-time credit card fraud detection using XGBoost. Returns fraud probability and business decision in under 100ms.",
    version="1.0.0",
)

@app.get("/health", response_model=HealthResponse)
def health_check():
    """Check if API and model are running."""
    return HealthResponse(
        status="ok",
        model_loaded=model is not None,
        model_version="v1.0"
    )

@app.post("/predict", response_model=PredictionOutput)
def predict(transaction: TransactionInput):
    """
    Predict whether a transaction is fraudulent.
    
    Returns:
    - fraud_probability: 0 to 1 (higher = more likely fraud)
    - decision: APPROVE, REVIEW, or BLOCK
    - confidence: HIGH, MEDIUM, or LOW
    - latency_ms: how long inference took
    """
    start = time.time()
    
    try:
        result = run_prediction(transaction.model_dump(), model)
        result["latency_ms"] = round((time.time() - start) * 1000, 2)
        return PredictionOutput(**result)
    
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))