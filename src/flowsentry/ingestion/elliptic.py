from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from flowsentry.ingestion.common import GraphSnapshot
from flowsentry.schema import TemporalSplit, verify_temporal_integrity


LABEL_MAP = {"licit": 0, "illicit": 1, "unknown": -1, "1": 1, "2": 0, "3": -1}


class EllipticLoader:
    """Loader for classic Elliptic and Elliptic++ CSV layouts."""

    def __init__(self, root: str | Path, split: TemporalSplit | None = None) -> None:
        self.root = Path(root)
        self.split = split or TemporalSplit()

    def _find(self, terms: tuple[str, ...]) -> Path:
        candidates = [path for path in self.root.rglob("*.csv") if all(t in path.name.lower() for t in terms)]
        if not candidates:
            raise FileNotFoundError(f"no CSV matching {terms} below {self.root}")
        return sorted(candidates, key=lambda value: (len(value.name), value.name))[0]

    def load(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        feature_path = self._find(("feature",))
        edge_path = self._find(("edge",))
        class_path = self._find(("class",))
        raw_features = pd.read_csv(feature_path, header=None)
        if str(raw_features.iloc[0, 0]).lower() in {"txid", "transaction", "transaction_id"}:
            raw_features = pd.read_csv(feature_path)
        if raw_features.shape[1] < 3:
            raise ValueError("Elliptic feature file must contain id, timestep, and features")
        features = raw_features.copy()
        features.columns = ["transaction_id", "timestep"] + [f"feature_{i}" for i in range(features.shape[1] - 2)]
        raw_edges = pd.read_csv(edge_path)
        if raw_edges.shape[1] < 2:
            raw_edges = pd.read_csv(edge_path, header=None)
        edges = raw_edges.iloc[:, :2].copy()
        edges.columns = ["src", "dst"]
        raw_classes = pd.read_csv(class_path)
        if raw_classes.shape[1] < 2:
            raw_classes = pd.read_csv(class_path, header=None)
        classes = raw_classes.iloc[:, :2].copy()
        classes.columns = ["transaction_id", "raw_label"]
        classes["label"] = classes["raw_label"].astype(str).str.lower().map(LABEL_MAP)
        if classes["label"].isna().any():
            bad = classes.loc[classes["label"].isna(), "raw_label"].unique().tolist()
            raise ValueError(f"unknown Elliptic labels: {bad}")
        nodes = features.merge(classes[["transaction_id", "label"]], on="transaction_id", how="left")
        nodes["label"] = nodes["label"].fillna(-1).astype(int)
        nodes = self.split.apply(nodes, "timestep")
        verify_temporal_integrity(nodes)
        return nodes, edges

    def snapshots(self) -> list[GraphSnapshot]:
        nodes, edges = self.load()
        feature_cols = [column for column in nodes if column.startswith("feature_")]
        snapshots: list[GraphSnapshot] = []
        timestep_by_id = nodes.set_index("transaction_id")["timestep"]
        for timestep, current in nodes.groupby("timestep", sort=True):
            ids = current["transaction_id"].to_numpy()
            id_to_local = {str(node): index for index, node in enumerate(ids)}
            current_edges = edges[
                edges["src"].astype(str).isin(id_to_local) & edges["dst"].astype(str).isin(id_to_local)
            ]
            pairs = [(id_to_local[str(a)], id_to_local[str(b)]) for a, b in current_edges.itertuples(index=False)]
            edge_index = np.asarray(pairs, dtype=np.int64).T if pairs else np.empty((2, 0), dtype=np.int64)
            snapshots.append(GraphSnapshot(
                timestep=int(timestep), node_ids=ids.astype(str),
                node_features=current[feature_cols].to_numpy(dtype=np.float32),
                edge_index=edge_index, edge_features=np.ones((edge_index.shape[1], 1), dtype=np.float32),
                edge_timestamps=np.full(edge_index.shape[1], int(timestep), dtype=np.int64),
                labels=current["label"].to_numpy(dtype=np.int64), transaction_ids=ids.astype(str),
            ))
        if any(timestep_by_id.loc[row.src] > timestep_by_id.loc[row.dst] for row in edges.itertuples() if row.src in timestep_by_id.index and row.dst in timestep_by_id.index):
            raise ValueError("edge points backward from a later Elliptic timestep")
        return snapshots

    def write_processed(self, output: str | Path) -> list[Path]:
        output = Path(output)
        return [snapshot.save(output / f"snapshot_{snapshot.timestep:02d}.npz") for snapshot in self.snapshots()]

