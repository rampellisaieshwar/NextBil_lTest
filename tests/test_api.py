import os
import sys
import pytest
from fastapi.testclient import TestClient

# Add the project root to python path to import src
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)

from src.main import app

@pytest.fixture(scope="module")
def client():
    """
    Fixture that yields a TestClient.
    The 'with' block is necessary to trigger FastAPI lifespan startup/shutdown events.
    """
    with TestClient(app) as c:
        yield c

def test_read_root(client):
    response = client.get("/")
    assert response.status_code == 200
    json_data = response.json()
    assert json_data["status"] == "healthy"
    assert "NextBill" in json_data["message"]
    assert json_data["model_loaded"] is True

def test_predict_endpoint(client):
    # Test valid request
    payload = {"text": "AWS monthly cloud hosting bill"}
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    json_data = response.json()
    
    assert "category" in json_data
    assert "confidence" in json_data
    assert "all_confidences" in json_data
    
    assert json_data["category"] == "Cloud/Software"
    assert 0.0 <= json_data["confidence"] <= 1.0
    assert len(json_data["all_confidences"]) >= 6
    assert "Cloud/Software" in json_data["all_confidences"]

def test_predict_validation(client):
    # Test empty text error handling
    payload = {"text": "  "}
    response = client.post("/predict", json=payload)
    assert response.status_code == 400
    assert "detail" in response.json()
    
    # Test missing body fields
    payload = {}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
