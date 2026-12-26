import pytest

from src.load_data import (decode_reading_id, load_dataset, read_scanner,
                           scanner_id_from_name)


@pytest.mark.parametrize("reading_id, expected", [(11, (1, 1)), (111, (11, 1)), (303, (30, 3))])
def test_decode_reading_id(reading_id, expected):
    assert decode_reading_id(reading_id) == expected


@pytest.mark.parametrize("name, expected",
                         [("Scanner_3.csv", 3), ("scanner_74.csv", 74), ("scannerr_52.csv", 52)])
def test_scanner_id_from_name(name, expected):
    assert scanner_id_from_name(name) == expected


def test_dataset_is_complete():
    meta, X, wavenumbers = load_dataset("data")
    assert X.shape == (630, 257)
    assert len(wavenumbers) == 257
    assert meta.labeled.sum() == 504
    assert sorted(meta.loc[~meta.labeled, "sample_id"].unique()) == [2, 4, 13, 18, 21, 27]
    assert (meta.groupby(["scanner_id", "sample_id"]).size() == 3).all()


def test_missing_channel_raises(tmp_path):
    path = tmp_path / "scanner_1.csv"
    header = ",".join(["WVN CM-1"] + [str(4000 + i) for i in range(256)])
    row = ",".join(["11"] + ["50"] * 256)
    path.write_text(f"{header}\n{row}\n")
    with pytest.raises(ValueError, match="expected 257 channels"):
        read_scanner(path)
