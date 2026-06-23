from __future__ import annotations

import hashlib
import json
import math
import time
from collections import deque
from pathlib import Path
from threading import RLock

import networkx as nx
import numpy as np
import pandas as pd
import torch

from flowsentry.config import Settings
from flowsentry.explainability.subgraphx import SubgraphX
from flowsentry.models.ensemble import FusionMLP
from flowsentry.models.tgn import TemporalBatch, TemporalGraphEncoder
from flowsentry.models.xgb import XGBoostBranch


class RiskEngine:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings.load()
        self.lock = RLock()
        self.graph = nx.Graph()
        self.events: deque[dict[str, object]] = deque(maxlen=10_000)
        self.xgb: XGBoostBranch | None = None
        self.fusion: FusionMLP | None = None
        self.tgn: TemporalGraphEncoder | None = None
        self.node_map: dict[str, int] = {}
        self.threshold = self.settings.risk_threshold
        self.tabular_explainer = None
        self.loaded = self._load_artifacts(Path(self.settings.artifacts_dir))

    def _load_artifacts(self, directory: Path) -> bool:
        required = [directory / "xgb.joblib", directory / "fusion.pt", directory / "tgn.pt", directory / "node_map.json"]
        if not all(path.exists() for path in required):
            return False
        self.xgb = XGBoostBranch.load(required[0])
        self.fusion = FusionMLP.load(required[1])
        payload = torch.load(required[2], map_location="cpu", weights_only=True)
        self.tgn = TemporalGraphEncoder(
            payload["num_nodes"], payload["message_dim"], payload["memory_dim"],
            payload["time_dim"], payload["embedding_dim"],
        )
        learned = {key: value for key, value in payload["state_dict"].items() if not key.startswith("event_")}
        self.tgn.load_state_dict(learned, strict=False)
        self.tgn.reset_state()
        self.node_map = json.loads(required[3].read_text(encoding="utf-8"))
        metrics_path = directory / "metrics.json"
        if metrics_path.exists():
            self.threshold = float(json.loads(metrics_path.read_text())["threshold"])
        return True

    @staticmethod
    def _hashed_vector(text: str, dimensions: int = 128) -> np.ndarray:
        digest = hashlib.shake_256(text.encode()).digest(dimensions)
        values = np.frombuffer(digest, dtype=np.uint8).astype(np.float32) / 127.5 - 1
        return values / max(np.linalg.norm(values), 1.0)

    @staticmethod
    def _message(row: dict[str, object]) -> np.ndarray:
        categories = ["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"]
        amount = float(row.get("amount", 0))
        base = [math.log1p(max(amount, 0)), float(row.get("amount_to_30d_avg", 1)), float(row.get("hour", 0)) / 23]
        return np.asarray(base + [float(row.get("merchant_category") == value) for value in categories], dtype=np.float32)

    def _tgn_embedding(self, row: dict[str, object]) -> tuple[float, np.ndarray]:
        if self.tgn is None:
            vector = self._hashed_vector(f"{row['src']}|{row['dst']}|{row.get('timestamp')}")
            return float(1 / (1 + np.exp(-vector[:8].sum()))), vector
        size = self.tgn.num_nodes
        src = self.node_map.get(str(row["src"]), hash(str(row["src"])) % size)
        dst = self.node_map.get(str(row["dst"]), hash(str(row["dst"])) % size)
        batch = TemporalBatch(
            src=torch.tensor([src]), dst=torch.tensor([dst]),
            timestamp=torch.tensor([int(row.get("timestamp", time.time()))]),
            message=torch.from_numpy(self._message(row)[None, :]), label=torch.zeros(1),
        )
        score, embedding = self.tgn.encode(batch, update_memory=True)
        return float(score[0]), embedding[0]

    @staticmethod
    def _fallback_score(row: dict[str, object]) -> float:
        amount = max(float(row.get("amount", 0)), 0)
        ratio = max(float(row.get("amount_to_30d_avg", 1)), 0)
        velocity = max(float(row.get("velocity_count_1h", 0)), 0)
        logit = -4.0 + 0.55 * math.log1p(amount) + 0.45 * math.log1p(ratio) + 0.2 * velocity
        return float(1 / (1 + math.exp(-min(max(logit, -30), 30))))

    def _graph_scorer(self, graph: nx.Graph, target: str) -> float:
        base = float(graph.nodes[target].get("risk", 0.5)) if target in graph else 0.0
        neighbors = list(graph.neighbors(target)) if target in graph else []
        if not neighbors:
            return base * 0.6
        influence = np.mean([float(graph.nodes[node].get("risk", 0.5)) for node in neighbors])
        return float(np.clip(0.6 * base + 0.4 * influence + min(len(neighbors), 10) * 0.01, 0, 1))

    def predict(self, row: dict[str, object], fast_mode: bool = True) -> dict[str, object]:
        with self.lock:
            frame = pd.DataFrame([row])
            gnn_score, graph_embedding = self._tgn_embedding(row)
            if self.xgb and self.fusion:
                xgb_score = float(self.xgb.predict_proba(frame)[0])
                leaves = self.xgb.leaf_embeddings(frame)
                risk = float(self.fusion.predict_proba(graph_embedding[None, :], leaves)[0])
                try:
                    from flowsentry.explainability.shap_tabular import TabularExplainer
                    if self.tabular_explainer is None:
                        self.tabular_explainer = TabularExplainer(self.xgb)
                    shap_features = self.tabular_explainer.explain(frame, 5)[0]
                except Exception:
                    shap_features = []
            else:
                xgb_score = self._fallback_score(row)
                risk = 0.5 * gnn_score + 0.5 * xgb_score
                feature_values = {key: abs(float(row.get(key, 0))) for key in ("amount", "amount_to_30d_avg", "velocity_count_1h", "time_gap", "degree")}
                shap_features = [{"feature": key, "shap_value": value} for key, value in sorted(feature_values.items(), key=lambda item: item[1], reverse=True)]
            src, dst = str(row["src"]), str(row["dst"])
            self.graph.add_node(src, risk=risk)
            previous_dst_risk = float(self.graph.nodes[dst].get("risk", 0)) if dst in self.graph else 0.0
            self.graph.add_node(dst, risk=max(xgb_score, previous_dst_risk))
            self.graph.add_edge(src, dst, amount=float(row.get("amount", 0)), timestamp=int(row.get("timestamp", time.time())))
            explanation = SubgraphX(self._graph_scorer).explain(self.graph, src, fast_mode=fast_mode, max_nodes=3)
            result = {
                "transaction_id": str(row.get("transaction_id", f"live-{len(self.events)}")),
                "risk_score": risk, "label": int(risk >= self.threshold),
                "confidence": abs(risk - 0.5) * 2, "gnn_score": gnn_score, "xgboost_score": xgb_score,
                "top_3_explanation_nodes": explanation.influential_nodes[:3],
                "shap_top_5_features": shap_features[:5],
                "subgraph_fidelity_score": explanation.fidelity_score,
                "model_mode": "trained" if self.loaded else "deterministic_cold_start",
            }
            self.events.appendleft(result)
            return result
