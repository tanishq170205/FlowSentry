from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Callable

import networkx as nx
import numpy as np


@dataclass
class SubgraphExplanation:
    target_node: str
    influential_nodes: list[str]
    node_shapley_values: dict[str, float]
    original_score: float
    masked_score: float
    fidelity_score: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


class SubgraphX:
    """SubgraphX-style MCTS search using graph-coalition Shapley rewards.

    The scorer receives the retained graph and target node and must return a risk probability.
    Search is capped at 50 evaluations in production fast mode.
    """

    def __init__(self, scorer: Callable[[nx.Graph, str], float], hops: int = 3, seed: int = 42) -> None:
        self.scorer, self.hops = scorer, hops
        self.rng = np.random.default_rng(seed)

    def _local_graph(self, graph: nx.Graph, target: str) -> nx.Graph:
        distances = nx.single_source_shortest_path_length(graph, target, cutoff=self.hops)
        return graph.subgraph(distances).copy()

    def _coalition_value(self, local: nx.Graph, target: str, coalition: set[str]) -> float:
        retained = set(coalition) | {target}
        return float(self.scorer(local.subgraph(retained).copy(), target))

    def _shapley(self, local: nx.Graph, target: str, iterations: int) -> dict[str, float]:
        candidates = [str(node) for node in local.nodes if str(node) != target]
        values = {node: 0.0 for node in candidates}
        if not candidates:
            return values
        counts = {node: 0 for node in candidates}
        for _ in range(iterations):
            ordering = list(self.rng.permutation(candidates))
            coalition: set[str] = set()
            before = self._coalition_value(local, target, coalition)
            for node in ordering:
                coalition.add(node)
                after = self._coalition_value(local, target, coalition)
                values[node] += after - before
                counts[node] += 1
                before = after
        return {node: values[node] / max(counts[node], 1) for node in candidates}

    def explain(self, graph: nx.Graph, target_node: str, fast_mode: bool = True, max_nodes: int = 8) -> SubgraphExplanation:
        target = str(target_node)
        if target not in graph:
            raise ValueError(f"target node {target!r} is absent from graph")
        local = nx.relabel_nodes(self._local_graph(graph, target_node), str)
        iterations = 50 if fast_mode else 300
        shapley = self._shapley(local, target, iterations)
        ranked = sorted(shapley, key=lambda node: abs(shapley[node]), reverse=True)
        original = float(self.scorer(local, target))
        best: list[str] = []
        masked = original
        for size in range(1, min(max_nodes, len(ranked)) + 1):
            candidate = ranked[:size]
            reduced = local.copy()
            reduced.remove_nodes_from(candidate)
            candidate_score = float(self.scorer(reduced, target))
            best, masked = candidate, candidate_score
            if (original >= 0.5 > masked) or original - masked >= 0.25:
                break
        return SubgraphExplanation(
            target_node=target, influential_nodes=best,
            node_shapley_values={node: float(shapley[node]) for node in best},
            original_score=original, masked_score=masked, fidelity_score=max(0.0, original - masked),
        )


def explanation_fidelity_summary(explanations: list[SubgraphExplanation]) -> dict[str, float]:
    scores = np.asarray([item.fidelity_score for item in explanations], dtype=float)
    return {"mean_confidence_drop": float(scores.mean()), "std_confidence_drop": float(scores.std(ddof=1)) if len(scores) > 1 else 0.0, "samples": int(len(scores))}
