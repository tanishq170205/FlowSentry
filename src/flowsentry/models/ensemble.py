from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class FusionMLP(nn.Module):
    def __init__(self, graph_dim: int = 128, leaf_dim: int = 128, dropout: float = 0.3) -> None:
        super().__init__()
        self.graph_dim, self.leaf_dim = graph_dim, leaf_dim
        self.network = nn.Sequential(
            nn.Linear(graph_dim + leaf_dim, 64), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, 1),
        )
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, graph_embeddings: torch.Tensor, leaf_embeddings: torch.Tensor) -> torch.Tensor:
        branch_logit = 8.0 * leaf_embeddings[:, 0]
        learned_interaction = self.network(torch.cat([graph_embeddings, leaf_embeddings], dim=-1)).squeeze(-1)
        return branch_logit + 0.1 * learned_interaction

    def fit_arrays(
        self, graph: np.ndarray, leaves: np.ndarray, labels: np.ndarray,
        epochs: int = 30, batch_size: int = 256, learning_rate: float = 1e-3,
    ) -> list[float]:
        dataset = TensorDataset(
            torch.as_tensor(graph, dtype=torch.float32), torch.as_tensor(leaves, dtype=torch.float32),
            torch.as_tensor(labels, dtype=torch.float32),
        )
        positives, negatives = max(labels.sum(), 1), max((labels == 0).sum(), 1)
        criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float(negatives / positives)))
        optimizer = torch.optim.AdamW(self.parameters(), lr=learning_rate, weight_decay=1e-4)
        history: list[float] = []
        for _ in range(epochs):
            self.train()
            for graph_batch, leaf_batch, target in DataLoader(dataset, batch_size=batch_size, shuffle=True):
                optimizer.zero_grad()
                loss = criterion(self(graph_batch, leaf_batch), target)
                loss.backward()
                optimizer.step()
            predictions = self.predict_proba(graph, leaves)
            history.append(float(average_precision_score(labels, predictions)))
        return history

    @torch.no_grad()
    def predict_proba(self, graph: np.ndarray, leaves: np.ndarray) -> np.ndarray:
        self.eval()
        logits = self(torch.as_tensor(graph, dtype=torch.float32), torch.as_tensor(leaves, dtype=torch.float32))
        return torch.sigmoid(logits).cpu().numpy()

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": self.state_dict(), "graph_dim": self.graph_dim, "leaf_dim": self.leaf_dim}, path)
        return path

    @classmethod
    def load(cls, path: str | Path) -> "FusionMLP":
        payload = torch.load(path, map_location="cpu", weights_only=True)
        model = cls(payload["graph_dim"], payload["leaf_dim"])
        model.load_state_dict(payload["state_dict"])
        model.eval()
        return model
