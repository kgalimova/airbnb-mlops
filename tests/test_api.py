import pickle
import numpy as np
import pytest
from fastapi.testclient import TestClient
import api


class ModelStub:

    def predict(self, X):
        return np.full(len(X), 150.0)

@pytest.fixture
def client(monkeypatch, tmp_path):

    model_path = tmp_path / "model.pkl"

    with model_path.open("wb") as file:
        pickle.dump(ModelStub(), file)

    monkeypatch.setattr(api, "MODEL_PATH", str(model_path))

    with TestClient(api.app) as test_client:
        yield test_client



def test_predict_valid(client):

    data = {
        "latitude": 51.5074,
        "longitude": -0.1278,
        "accommodates": 2,
        "bathrooms": 1.0,
        "bedrooms": 1,
        "beds": 1,
        "minimum_nights": 2,
        "neighbourhood_cleansed": "Westminster",
        "property_type": "Entire rental unit",
        "room_type": "Entire home/apt"
    }

    response = client.post("/predict", json=data)

    assert response.status_code == 200

    body = response.json()

    assert "prediction" in body
    assert isinstance(body["prediction"], float)
    assert body["prediction"] == 150.0



def test_predict_invalid(client):

    response = client.post("/predict", json={})

    assert response.status_code == 422