import io
import pandas as pd
import pickle
import numpy as np
from unittest.mock import Mock, patch


def test_read_s3_csv(sample_data):

    csv_data = sample_data.to_csv(index=False).encode("utf-8")

    mock_s3 = Mock()

    mock_s3.get_object.return_value = {
        "Body": io.BytesIO(csv_data)
    }

    with patch("boto3.client", return_value=mock_s3):
        import train

        with patch.object(train, "s3", mock_s3):
            result = train.read_s3_csv("test-bucket", "test.csv")

    pd.testing.assert_frame_equal(
        result,
        sample_data,
        check_dtype=False
    )

    assert result.shape == (6, 13)

    assert all(isinstance(value, str) for value in result["listing_id"])

    mock_s3.get_object.assert_called_once_with(
        Bucket="test-bucket",
        Key="test.csv"
    )


def test_prepare_data(sample_data, monkeypatch, tmp_path):

    data = pd.concat(
        [sample_data, sample_data.iloc[[0]]],
        ignore_index=True
    )

    with patch("boto3.client"):
        import train

    monkeypatch.setattr(
        train, "read_s3_csv", lambda bucket, key: data
    )

    monkeypatch.setenv("MODEL_DIR", str(tmp_path))

    with patch.object(
        train.Pipeline, "fit", autospec=True,
        side_effect=train.Pipeline.fit
    ) as mock_fit:

        train.main()

    X_train = mock_fit.call_args.args[1]
    y_train = mock_fit.call_args.args[2]

    assert X_train.shape == (4, 10)
    assert len(y_train) == 4

    assert "price" not in X_train.columns
    assert "listing_id" not in X_train.columns
    assert "snapshot_date" not in X_train.columns

    assert y_train.name == "price"

    pd.testing.assert_series_equal(
        y_train.reset_index(drop=True),
        sample_data.iloc[:4]["price"].reset_index(drop=True)
    )