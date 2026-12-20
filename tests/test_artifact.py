import pickle
import numpy as np

def test_pickle_roundtrip(trained_pipeline, sample_data, tmp_path):

    X = sample_data.drop(
        columns=["listing_id", "snapshot_date", "price"]
    )

    predictions_before = trained_pipeline.predict(X)

    path = tmp_path / "test_model.pkl"

    with path.open("wb") as file:
        pickle.dump(trained_pipeline, file)

    with path.open("rb") as file:
        restored_pipeline = pickle.load(file)

    predictions_after = restored_pipeline.predict(X)

    np.testing.assert_array_equal(
        predictions_before,
        predictions_after
    )