import networkx as nx
import numpy as np
import pandas as pd

from flowsentry.drift.evidently_check import feature_drift
from flowsentry.drift.mmd import maximum_mean_discrepancy
from flowsentry.explainability.subgraphx import SubgraphX


def test_mmd_detects_large_shift():
    rng = np.random.default_rng(42)
    reference = rng.normal(0, 1, (200, 8))
    current = rng.normal(3, 1, (200, 8))
    assert maximum_mean_discrepancy(reference, current, threshold=0.05).drifted


def test_feature_drift_detects_distribution_change():
    rng = np.random.default_rng(2)
    result = feature_drift(pd.DataFrame({"amount": rng.normal(0, 1, 500)}), pd.DataFrame({"amount": rng.normal(4, 1, 500)}))
    assert result.drifted
    assert "amount" in result.drifted_features


def test_subgraph_explanation_has_removal_fidelity():
    graph = nx.Graph()
    graph.add_node("target", risk=0.9)
    graph.add_node("mule", risk=1.0)
    graph.add_node("normal", risk=0.1)
    graph.add_edges_from([("target", "mule"), ("target", "normal")])

    def scorer(g, target):
        base = g.nodes[target]["risk"] if target in g else 0
        neighbors = list(g.neighbors(target)) if target in g else []
        return 0.6 * base + 0.4 * np.mean([g.nodes[n]["risk"] for n in neighbors]) if neighbors else 0.6 * base

    explanation = SubgraphX(scorer).explain(graph, "target", fast_mode=True)
    assert explanation.influential_nodes
    assert explanation.fidelity_score >= 0

