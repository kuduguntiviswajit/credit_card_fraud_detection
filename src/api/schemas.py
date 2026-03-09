from pydantic import BaseModel, Field, field_validator
from typing import List

class TransactionInput(BaseModel):
    """Input schema - validates every transaction before it hits the model."""
    
    Time: float = Field(..., ge=0, description="Seconds elapsed since first transaction")
    Amount: float = Field(..., gt=0, description="Transaction amount in USD")
    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float

    @field_validator('Amount')
    @classmethod
    def amount_must_be_reasonable(cls, v):
        if v > 25000:
            raise ValueError('Amount exceeds maximum supported value of $25,000')
        return v

class PredictionOutput(BaseModel):
    """Output schema - what the API returns."""
    
    fraud_probability: float = Field(..., description="Probability of fraud (0-1)")
    decision: str = Field(..., description="APPROVE, REVIEW, or BLOCK")
    confidence: str = Field(..., description="HIGH, MEDIUM, or LOW")
    model_version: str = Field(..., description="Model version used")
    latency_ms: float = Field(..., description="Inference time in milliseconds")

class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    model_loaded: bool
    model_version: str