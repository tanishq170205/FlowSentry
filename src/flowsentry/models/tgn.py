from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn
from torch_geometric.nn import TransformerConv
from torch_geometric.nn.models.tgn import (
    IdentityMessage,
    LastAggregator,
    LastNeighborLoader,
    TGNMemory,
)


class GraphAttentionEmbedding(nn.Module):
    def __init__(self, memory_dim: int, output_dim: int, message_dim: int, time_encoder: nn.Module) -> None:
        super().__init__()
        self.time_encoder = time_encoder
        edge_dim = message_dim + time_encoder.out_channels
        self.conv = TransformerConv(memory_dim, output_dim // 2, heads=2, dropout=0.1, edge_dim=edge_dim)

    def forward(self, memory: Tensor, last_update: Tensor, edge_index: Tensor, timestamps: Tensor, messages: Tensor) -> Tensor:
        if edge_index.numel() == 0:
            return nn.functional.pad(memory, (0, max(0, self.conv.out_channels * 2 - memory.shape[1])))[:, : self.conv.out_channels * 2]
        relative_time = (last_update[edge_index[0]] - timestamps).to(memory.dtype)
        edge_attributes = torch.cat([self.time_encoder(relative_time), messages], dim=-1)
        return self.conv(memory, edge_index, edge_attributes)


class EdgeClassifier(nn.Module):
    def __init__(self, embedding_dim: int, message_dim: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(embedding_dim * 2 + message_dim, 128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 1),
        )

    def forward(self, src: Tensor, dst: Tensor, message: Tensor) -> Tensor:
        return self.network(torch.cat([src, dst, message], dim=-1)).squeeze(-1)


@dataclass
class TemporalBatch:
    src: Tensor
    dst: Tensor
    timestamp: Tensor
    message: Tensor
    label: Tensor


class TemporalGraphEncoder(nn.Module):
    """Stateful temporal transaction classifier backed by PyG's native TGN memory."""

    def __init__(
        self, num_nodes: int, message_dim: int = 8, memory_dim: int = 128,
        time_dim: int = 32, embedding_dim: int = 128, device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        self.num_nodes = num_nodes
        self.message_dim = message_dim
        self.device = torch.device(device)
        message_module = IdentityMessage(message_dim, memory_dim, time_dim)
        self.memory = TGNMemory(
            num_nodes, message_dim, memory_dim, time_dim, message_module, LastAggregator(),
        )
        self.neighbor_loader = LastNeighborLoader(num_nodes, size=20, device=self.device)
        self.embedding = GraphAttentionEmbedding(memory_dim, embedding_dim, message_dim, self.memory.time_enc)
        self.classifier = EdgeClassifier(embedding_dim, message_dim)
        self.register_buffer("event_timestamps", torch.empty(0, dtype=torch.long))
        self.register_buffer("event_messages", torch.empty((0, message_dim), dtype=torch.float32))
        self.to(self.device)

    def reset_state(self) -> None:
        self.memory.reset_state()
        self.neighbor_loader.reset_state()
        self.event_timestamps = torch.empty(0, dtype=torch.long, device=self.device)
        self.event_messages = torch.empty((0, self.message_dim), dtype=torch.float32, device=self.device)

    def detach_memory(self) -> None:
        self.memory.detach()

    def forward_batch(self, batch: TemporalBatch, update_memory: bool = True) -> tuple[Tensor, Tensor]:
        src, dst, timestamp, message = (
            batch.src.to(self.device), batch.dst.to(self.device), batch.timestamp.to(self.device), batch.message.to(self.device)
        )
        nodes = torch.unique(torch.cat([src, dst]))
        neighborhood, edge_index, edge_ids = self.neighbor_loader(nodes)
        association = torch.empty(self.num_nodes, dtype=torch.long, device=self.device)
        association[neighborhood] = torch.arange(neighborhood.size(0), device=self.device)
        memory, last_update = self.memory(neighborhood)
        stored_t = self.event_timestamps[edge_ids]
        stored_msg = self.event_messages[edge_ids]
        embeddings = self.embedding(memory, last_update, edge_index, stored_t, stored_msg)
        logits = self.classifier(embeddings[association[src]], embeddings[association[dst]], message)
        edge_embeddings = (embeddings[association[src]] + embeddings[association[dst]]) / 2
        if update_memory:
            self.memory.update_state(src, dst, timestamp, message)
            self.neighbor_loader.insert(src, dst)
            self.event_timestamps = torch.cat([self.event_timestamps, timestamp.detach()])
            self.event_messages = torch.cat([self.event_messages, message.detach()])
        return logits, edge_embeddings

    @torch.no_grad()
    def encode(self, batch: TemporalBatch, update_memory: bool = True) -> tuple[np.ndarray, np.ndarray]:
        self.eval()
        logits, embeddings = self.forward_batch(batch, update_memory)
        return torch.sigmoid(logits).cpu().numpy(), embeddings.cpu().numpy()


class EvolveGCNHAdapter(nn.Module):
    """EvolveGCN-H snapshot classifier; dependency is isolated to keep TGN installs lean."""

    def __init__(self, feature_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        try:
            from torch_geometric_temporal.nn.recurrent import EvolveGCNH
        except ImportError as error:
            raise ImportError("install FlowSentry with the 'temporal' extra for EvolveGCN-H") from error
        self.convolution = EvolveGCNH(feature_dim)
        self.project = nn.Sequential(nn.Linear(feature_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1))

    def forward(self, features: Tensor, edge_index: Tensor, edge_weight: Tensor | None = None) -> tuple[Tensor, Tensor]:
        embeddings = self.convolution(features, edge_index, edge_weight)
        return self.project(embeddings).squeeze(-1), embeddings
