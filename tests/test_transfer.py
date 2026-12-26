import numpy as np

from src.calibrate import average_repeats, outer_folds, source_data
from src.transfer import fit_bias, kennard_stone, select_standards


def test_kennard_stone_starts_with_the_two_extremes():
    X = np.array([[0.0], [1.0], [5.0], [10.0]])
    assert set(kennard_stone(X, 2)) == {0, 3}
    assert kennard_stone(X, 3)[2] == 2


def test_fit_bias_is_mean_signed_error():
    assert fit_bias([12, 23], [10, 20]) == 2.5


def test_standards_are_six_training_samples():
    info, X = average_repeats(*source_data("data"))
    for held_out in outer_folds(info):
        train = ~info.sample_id.isin(held_out).to_numpy()
        standards = select_standards(info[train], X[train], set(info.sample_id[train]))
        assert len(set(standards)) == 6
        assert not set(standards) & set(held_out.tolist())
