import pytest
import pandas as pd
import numpy as np
import pickle

from unittest.mock import patch

@pytest.fixture
def sample_data():

    data = pd.DataFrame({
        "listing_id": ["1", "2", "3", "4", "5", "6"],
        "snapshot_date": [
            "2026-03-21",
            "2026-03-21",
            "2026-03-21",
            "2026-03-21",
            "2026-06-19",
            "2026-09-17"
        ],
        "latitude": [51.50, 51.51, 51.52, 51.53, 51.54, 51.55],
        "longitude": [-0.12, -0.13, -0.14, -0.15, -0.16, -0.17],
        "accommodates": [2, 4, 2, 6, 3, 4],
        "bathrooms": [1.0, 2.0, 1.0, 2.0, np.nan, 1.0],
        "bedrooms": [1, 2, 1, 3, np.nan, 2],
        "beds": [1, 2, 1, 3, 2, np.nan],
        "minimum_nights": [2, 3, 1, 2, 2, 3],
        "neighbourhood_cleansed": [
            "Westminster",
            "Camden",
            "Westminster",
            "Camden",
            "Camden",
            "Hackney"
        ],
        "property_type": [
            "Entire rental unit",
            "Entire rental unit",
            "Private room",
            "Entire rental unit",
            "Private room",
            "Entire rental unit"
        ],
        "room_type": [
            "Entire home/apt",
            "Entire home/apt",
            "Private room",
            "Entire home/apt",
            "Private room",
            "Entire home/apt"
        ],
        "price": [150, 220, 80, 300, 100, 180]
    })

    return data

@pytest.fixture
def trained_pipeline(sample_data, monkeypatch, tmp_path):

    with patch("boto3.client"):
        import train

    monkeypatch.setattr(
        train, "read_s3_csv", lambda bucket, key: sample_data
    )

    monkeypatch.setenv("MODEL_DIR", str(tmp_path))

    train.main()

    model_path = tmp_path / "model.pkl"

    with model_path.open("rb") as file:
        pipeline = pickle.load(file)

    return pipeline