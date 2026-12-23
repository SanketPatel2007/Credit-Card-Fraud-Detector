from fastapi.testclient import TestClient

from api.app import app, decide

client = TestClient(app)
good = {"Time": 1000, "Amount": 50.0, "V": [0.0] * 28}


def test_valid_transaction():
    r = client.post("/score", json=good)
    assert r.status_code == 200
    assert 0 <= r.json()["fraud_probability"] <= 1


def test_wrong_number_of_v_values():
    r = client.post("/score", json={**good, "V": [0.0] * 27})
    assert r.status_code == 422


def test_negative_amount():
    r = client.post("/score", json={**good, "Amount": -10})
    assert r.status_code == 422


def test_text_instead_of_number():
    r = client.post("/score", json={**good, "Amount": "abc"})
    assert r.status_code == 422


def test_alert_rule():
    assert decide(0.9, 0.5)
    assert decide(0.5, 0.5)
    assert not decide(0.1, 0.5)
