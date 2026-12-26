import numpy as np

from src.calibrate import average_repeats, outer_folds, source_data
from src.load_data import SOURCE_SCANNERS
from src.models import snv


def test_source_data_excludes_blind_and_transfer_scanners():
    meta, X = source_data("data")
    assert len(meta) == len(X) == 360
    assert set(meta.scanner_id) == set(SOURCE_SCANNERS)
    assert not set(meta.sample_id) & {2, 4, 13, 18, 21, 27}


def test_folds_hold_out_every_sample_once():
    info, X = average_repeats(*source_data("data"))
    folds = outer_folds(info)
    assert X.shape == (120, 257)
    assert [len(f) for f in folds] == [4] * 6
    assert sorted(np.concatenate(folds)) == sorted(set(info.sample_id))


def test_snv_removes_offset_and_gain():
    x = np.random.default_rng(0).uniform(20, 90, size=(3, 257))
    np.testing.assert_allclose(snv(x), snv(5 + 1.2 * x))
