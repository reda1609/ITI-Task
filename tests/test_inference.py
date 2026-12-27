import numpy as np
import pytest

from src.load_data import read_scanner
from src.predict import predict_folder, predict_sample
from src.train import train


@pytest.fixture(scope="module")
def bundle():
    return train("data")


@pytest.fixture(scope="module")
def scans():
    ids, _, X = read_scanner("data/Scanner_41.csv")
    return X[ids // 10 == 2]  # blind sample 2


def test_shuffling_scans_preserves_prediction(bundle, scans):
    first = predict_sample(scans, 41, bundle)
    second = predict_sample(scans[[2, 0, 1]], 41, bundle)
    assert first == pytest.approx(second)


def test_missing_channel_raises(bundle, scans):
    with pytest.raises(ValueError, match="257 channels"):
        predict_sample(scans[:, :-1], 41, bundle)


def test_output_format(bundle):
    table = predict_folder("data", bundle)
    assert list(table.columns) == ["scanner_id", "sample_id", "TLC/SUM", "Starch/SUM", "review"]
    assert len(table) == 42
    assert np.isfinite(table[["TLC/SUM", "Starch/SUM"]].to_numpy()).all()
