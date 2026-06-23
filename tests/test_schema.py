import pandas as pd
import pytest

from flowsentry.schema import TemporalSplit, validate_transactions, verify_temporal_integrity


def test_temporal_split_is_ordered_and_disjoint():
    frame = pd.DataFrame({"timestep": range(1, 50)})
    result = TemporalSplit().apply(frame)
    assert result.loc[result.split.eq("train"), "timestep"].max() == 30
    assert result.loc[result.split.eq("validation"), "timestep"].min() == 31
    assert result.loc[result.split.eq("test"), "timestep"].min() == 41


def test_temporal_integrity_rejects_leakage():
    frame = pd.DataFrame({"timestep": [30, 29], "split": ["train", "validation"]})
    with pytest.raises(ValueError, match="temporal order"):
        verify_temporal_integrity(frame)


def test_transaction_schema_rejects_duplicate_ids():
    frame = pd.DataFrame({
        "transaction_id": ["x", "x"], "src": ["a", "a"], "dst": ["b", "c"],
        "timestamp": [1, 2], "amount": [1, 2], "label": [0, 1], "timestep": [1, 2],
    })
    with pytest.raises(ValueError, match="unique"):
        validate_transactions(frame)

