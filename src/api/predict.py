import joblib
import numpy as np
import pandas as pd
from src.features.engineer import engineer_features
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)

MODEL_PATH = "models/fraud_model_v1.pkl"
MODEL_VERSION = "v1.0"

def load_model():
    """Load the trained model from disk."""
    try:
        model = joblib.load(MODEL_PATH)
        logger.info(f"✅ Model loaded from {MODEL_PATH}")
        return model
    except Exception as e:
        logger.error(f"❌ Failed to load model: {e}")
        raise

def get_decision(probability: float) -> str:
    """Convert probability to business decision."""
    if probability >= 0.7:
        return "BLOCK"
    elif probability >= 0.3:
        return "REVIEW"
    else:
        return "APPROVE"

def get_confidence(probability: float) -> str:
    """Convert probability to confidence level."""
    distance = abs(probability - 0.5)
    if distance >= 0.3:
        return "HIGH"
    elif distance >= 0.1:
        return "MEDIUM"
    else:
        return "LOW"

def run_prediction(transaction: dict, model) -> dict:
    """Run inference on a single transaction."""
    
    # Convert to DataFrame
    df = pd.DataFrame([transaction])
    
    # Engineer features (same as training)
    df_engineered = engineer_features(df)
    
    # Remove Class column if present
    if 'Class' in df_engineered.columns:
        df_engineered = df_engineered.drop(columns=['Class'])
    
    # Predict
    probability = model.predict_proba(df_engineered)[0][1]
    
    return {
        "fraud_probability": round(float(probability), 4),
        "decision": get_decision(probability),
        "confidence": get_confidence(probability),
        "model_version": MODEL_VERSION,
    }