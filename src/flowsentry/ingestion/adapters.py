from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from flowsentry.ingestion.elliptic import EllipticLoader
from flowsentry.ingestion.ieee import IDENTITY_COLUMNS, load_ieee


def elliptic_transactions(root: str | Path) -> pd.DataFrame:
    """Convert transaction nodes and predecessor edges into chronological TGN events."""
    nodes, edges = EllipticLoader(root).load()
    nodes = nodes[nodes["label"].isin([0, 1])].copy()
    predecessor = edges.drop_duplicates("dst").set_index("dst")["src"].astype(str).to_dict()
    first_feature = next((column for column in nodes if column.startswith("feature_")), None)
    proxy_amount = nodes[first_feature].abs() if first_feature else pd.Series(1.0, index=nodes.index)
    return pd.DataFrame({
        "transaction_id": nodes["transaction_id"].astype(str),
        "src": nodes["transaction_id"].map(lambda value: f"tx:{predecessor.get(value, 'origin')}") ,
        "dst": "tx:" + nodes["transaction_id"].astype(str),
        "timestamp": 1_500_000_000 + nodes["timestep"].astype(int) * 86_400,
        "timestep": nodes["timestep"].astype(int), "amount": proxy_amount.astype(float),
        "label": nodes["label"].astype(int), "transaction_type": "TRANSFER",
        "merchant_category": "bitcoin", "device_type": "unknown",
    }).sort_values(["timestamp", "transaction_id"]).reset_index(drop=True)


def ieee_transactions(transaction_csv: str | Path, identity_csv: str | Path | None = None) -> pd.DataFrame:
    """Map identity-linked IEEE rows to chronological transaction events."""
    raw = load_ieee(transaction_csv, identity_csv).sort_values("TransactionDT", kind="stable").reset_index(drop=True)
    available = [column for column in IDENTITY_COLUMNS if column in raw]

    def identity(row: pd.Series, offset: int) -> str:
        for column in available[offset:] + available[:offset]:
            if pd.notna(row[column]) and str(row[column]).strip():
                return f"id:{column}:{row[column]}"
        return "id:unknown"

    minimum, maximum = raw["TransactionDT"].min(), raw["TransactionDT"].max()
    span = max(float(maximum - minimum), 1.0)
    timestep = np.minimum(((raw["TransactionDT"] - minimum) / span * 49).astype(int) + 1, 49)
    return pd.DataFrame({
        "transaction_id": raw["TransactionID"].astype(str),
        "src": raw.apply(identity, axis=1, offset=0), "dst": raw.apply(identity, axis=1, offset=1),
        "timestamp": 1_600_000_000 + raw["TransactionDT"].astype(int), "timestep": timestep,
        "amount": raw.get("TransactionAmt", 0).astype(float), "label": raw["isFraud"].astype(int),
        "transaction_type": raw.get("ProductCD", pd.Series("PAYMENT", index=raw.index)).astype(str),
        "merchant_category": raw.get("ProductCD", pd.Series("unknown", index=raw.index)).astype(str),
        "device_type": raw.get("DeviceType", pd.Series("unknown", index=raw.index)).fillna("unknown").astype(str),
    })


def load_priority_dataset(raw_dir: str | Path, seed: int = 42, smoke: bool = False) -> tuple[str, pd.DataFrame]:
    from flowsentry.ingestion.router import select_dataset

    dataset = select_dataset(raw_dir, seed, smoke)
    return dataset.source, dataset.frame
