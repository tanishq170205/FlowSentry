from fastapi.testclient import TestClient

from flowsentry.serving.api import app


client = TestClient(app)


def test_health_and_prediction_contract():
    assert client.get("/health").status_code == 200
    response = client.post("/predict", json={
        "transaction_id": "test-1", "src": "acct-a", "dst": "acct-b",
        "timestamp": 1700000000, "amount": 5000, "amount_to_30d_avg": 8,
        "velocity_count_1h": 12, "merchant_category": "TRANSFER",
    })
    assert response.status_code == 200
    body = response.json()
    assert 0 <= body["risk_score"] <= 1
    assert len(body["shap_top_5_features"]) <= 5
    assert "subgraph_fidelity_score" in body

