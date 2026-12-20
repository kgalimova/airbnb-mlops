import numpy as np

def test_pipeline(trained_pipeline, sample_data):

    X = sample_data.drop(
        columns=["listing_id", "snapshot_date", "price"]
    )

    X_transformed = trained_pipeline.named_steps["prepare"].transform(X)

    predictions = trained_pipeline.predict(X)

    assert X_transformed.shape[0] == len(X)

    assert np.isfinite(X_transformed).all()

    assert len(predictions) == len(X)

    assert np.isfinite(predictions).all()