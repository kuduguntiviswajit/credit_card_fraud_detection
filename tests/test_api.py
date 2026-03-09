from fastapi.testclient import TestClient
from src.api.main import app

client = TestClient(app)

# Valid transaction payload for testing
VALID_TRANSACTION = {
    "Time": 406,
    "Amount": 149.62,
    "V1": -1.3598071, "V2": -0.0727812, "V3": 2.5363467,
    "V4": 1.3781552, "V5": -0.3383208, "V6": 0.4623878,
    "V7": 0.2395986, "V8": 0.0986979, "V9": 0.3637870,
    "V10": 0.0907942, "V11": -0.5515995, "V12": -0.6178009,
    "V13": -0.9913898, "V14": -0.3111694, "V15": 1.4681770,
    "V16": -0.4704005, "V17": 0.2079708, "V18": 0.0257906,
    "V19": 0.4039936, "V20": 0.2514121, "V21": -0.0183068,
    "V22": 0.2778376, "V23": -0.1104740, "V24": 0.0669281,
    "V25": 0.1285394, "V26": -0.1891148, "V27": 0.1335584,
    "V28": -0.0210531
}

# TEST 1: Health check
def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] == True

# TEST 2: Valid prediction returns correct fields
def test_predict_returns_valid_response():
    response = client.post("/predict", json=VALID_TRANSACTION)
    assert response.status_code == 200
    data = response.json()
    assert "fraud_probability" in data
    assert "decision" in data
    assert "confidence" in data
    assert "latency_ms" in data
    assert "model_version" in data

# TEST 3: Decision is always one of three valid values
def test_predict_decision_is_valid():
    response = client.post("/predict", json=VALID_TRANSACTION)
    assert response.status_code == 200
    assert response.json()["decision"] in ["APPROVE", "REVIEW", "BLOCK"]

# TEST 4: Probability is between 0 and 1
def test_predict_probability_range():
    response = client.post("/predict", json=VALID_TRANSACTION)
    assert response.status_code == 200
    prob = response.json()["fraud_probability"]
    assert 0.0 <= prob <= 1.0

# TEST 5: Negative amount is rejected
def test_invalid_negative_amount():
    bad_transaction = VALID_TRANSACTION.copy()
    bad_transaction["Amount"] = -50
    response = client.post("/predict", json=bad_transaction)
    assert response.status_code == 422

# TEST 6: Missing field is rejected
def test_missing_field_rejected():
    bad_transaction = VALID_TRANSACTION.copy()
    del bad_transaction["V1"]
    response = client.post("/predict", json=bad_transaction)
    assert response.status_code == 422

# TEST 7: Confidence is always valid
def test_confidence_is_valid():
    response = client.post("/predict", json=VALID_TRANSACTION)
    assert response.status_code == 200
    assert response.json()["confidence"] in ["HIGH", "MEDIUM", "LOW"]