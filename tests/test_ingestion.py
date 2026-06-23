import numpy as np
import pandas as pd

from flowsentry.ingestion.common import GraphSnapshot, add_velocity_features
from flowsentry.ingestion.ieee import build_ieee_graph
from flowsentry.ingestion.paysim import generate_paysim_stream


def test_velocity_features_use_only_prior_events():
    frame = pd.DataFrame({"src": ["a", "a"], "timestamp": [100, 200], "amount": [10.0, 20.0]})
    result = add_velocity_features(frame)
    assert result.iloc[0].velocity_count_1h == 0
    assert result.iloc[1].velocity_count_1h == 1
    assert result.iloc[1].amount_to_7d_avg == 2.0


def test_ieee_graph_builds_typed_identity_nodes():
    frame = pd.DataFrame({
        "TransactionID": [1, 2], "TransactionDT": [10, 20], "TransactionAmt": [5, 8],
        "isFraud": [0, 1], "card1": [123, 123], "DeviceInfo": ["ios", "ios"],
    })
    nodes, edges = build_ieee_graph(frame)
    assert len(nodes[nodes.node_type.eq("transaction")]) == 2
    assert set(edges.relation) == {"shares_card1", "shares_DeviceInfo"}
    assert edges.dst.nunique() == 2


def test_paysim_has_reproducible_post_drift_pattern():
    left = generate_paysim_stream(2000, drift_timestep=35, seed=3)
    right = generate_paysim_stream(2000, drift_timestep=35, seed=3)
    pd.testing.assert_frame_equal(left, right)
    drifted = left[left.fraud_pattern.eq("post_drift_ring")]
    assert drifted.empty or drifted.timestep.min() >= 35


def test_snapshot_roundtrip(tmp_path):
    snapshot = GraphSnapshot(1, np.array(["a", "b"]), np.ones((2, 3)), np.array([[0], [1]]), np.ones((1, 1)), np.array([1]), np.array([0, 1]), np.array(["a", "b"]))
    loaded = GraphSnapshot.load(snapshot.save(tmp_path / "one.npz"))
    assert loaded.timestep == 1
    np.testing.assert_array_equal(loaded.edge_index, snapshot.edge_index)

