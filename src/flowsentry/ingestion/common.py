from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class GraphSnapshot:
    timestep: int
    node_ids: np.ndarray
    node_features: np.ndarray
    edge_index: np.ndarray
    edge_features: np.ndarray
    edge_timestamps: np.ndarray
    labels: np.ndarray
    transaction_ids: np.ndarray

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            timestep=np.asarray([self.timestep]), node_ids=self.node_ids,
            node_features=self.node_features, edge_index=self.edge_index,
            edge_features=self.edge_features, edge_timestamps=self.edge_timestamps,
            labels=self.labels, transaction_ids=self.transaction_ids,
        )
        return path

    @classmethod
    def load(cls, path: str | Path) -> "GraphSnapshot":
        with np.load(path, allow_pickle=False) as data:
            return cls(
                timestep=int(data["timestep"][0]), node_ids=data["node_ids"],
                node_features=data["node_features"], edge_index=data["edge_index"],
                edge_features=data["edge_features"], edge_timestamps=data["edge_timestamps"],
                labels=data["labels"], transaction_ids=data["transaction_ids"],
            )


def add_velocity_features(
    frame: pd.DataFrame, account_col: str = "src", time_col: str = "timestamp",
    amount_col: str = "amount",
) -> pd.DataFrame:
    """Compute history-only rolling features; the current row never enters its own baseline."""
    result = frame.sort_values(time_col, kind="stable").copy()
    numeric_time = pd.to_numeric(result[time_col], errors="coerce")
    if numeric_time.isna().any():
        numeric_time = pd.to_datetime(result[time_col], utc=True).astype("int64") / 1e9
    result[time_col] = numeric_time.astype(float)
    output: dict[int, dict[str, float]] = {}
    history: dict[str, deque[tuple[float, float]]] = defaultdict(deque)
    last_seen: dict[str, float] = {}
    for index, row in result.iterrows():
        account, now, amount = str(row[account_col]), float(row[time_col]), float(row[amount_col])
        events = history[account]
        while events and events[0][0] < now - 30 * 86400:
            events.popleft()
        values: dict[str, float] = {}
        for hours in (1, 6, 24):
            recent = [value for timestamp, value in events if timestamp >= now - hours * 3600]
            values[f"velocity_count_{hours}h"] = float(len(recent))
            values[f"velocity_sum_{hours}h"] = float(sum(recent))
        seven = [value for timestamp, value in events if timestamp >= now - 7 * 86400]
        thirty = [value for _, value in events]
        avg7 = float(np.mean(seven)) if seven else max(amount, 1.0)
        avg30 = float(np.mean(thirty)) if thirty else max(amount, 1.0)
        values.update(
            time_gap=float(now - last_seen[account]) if account in last_seen else 30 * 86400.0,
            amount_to_7d_avg=amount / max(avg7, 1e-6),
            amount_to_30d_avg=amount / max(avg30, 1e-6),
            log_amount=float(np.log1p(max(amount, 0))),
        )
        output[index] = values
        events.append((now, amount))
        last_seen[account] = now
    enriched = result.join(pd.DataFrame.from_dict(output, orient="index"))
    enriched["hour"] = pd.to_datetime(enriched[time_col], unit="s", utc=True).dt.hour
    enriched["day_of_week"] = pd.to_datetime(enriched[time_col], unit="s", utc=True).dt.dayofweek
    return enriched.sort_index()


def structural_features(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    src_degree = result.groupby("src")["dst"].nunique()
    dst_degree = result.groupby("dst")["src"].nunique()
    result["degree"] = result["src"].map(src_degree).fillna(0) + result["dst"].map(dst_degree).fillna(0)
    neighbors: dict[str, set[str]] = defaultdict(set)
    for src, dst in result[["src", "dst"]].astype(str).itertuples(index=False):
        neighbors[src].add(dst)
        neighbors[dst].add(src)
    coefficients: dict[str, float] = {}
    for node, adjacent in neighbors.items():
        if len(adjacent) < 2:
            coefficients[node] = 0.0
            continue
        links = sum(b in neighbors[a] for i, a in enumerate(adjacent) for b in list(adjacent)[i + 1 :])
        coefficients[node] = 2.0 * links / (len(adjacent) * (len(adjacent) - 1))
    result["cluster_coefficient"] = result["src"].astype(str).map(coefficients).fillna(0.0)
    return result

