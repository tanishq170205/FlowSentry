from __future__ import annotations

from pathlib import Path

import pandas as pd


IDENTITY_COLUMNS = ["card1", "card2", "addr1", "addr2", "P_emaildomain", "DeviceInfo"]


def load_ieee(transaction_csv: str | Path, identity_csv: str | Path | None = None) -> pd.DataFrame:
    transactions = pd.read_csv(transaction_csv)
    if identity_csv and Path(identity_csv).exists():
        identity = pd.read_csv(identity_csv)
        transactions = transactions.merge(identity, on="TransactionID", how="left", validate="one_to_one")
    if "isFraud" not in transactions or "TransactionDT" not in transactions:
        raise ValueError("IEEE-CIS data requires isFraud and TransactionDT")
    return transactions


def build_ieee_graph(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build a bipartite graph: transactions connect to typed identity nodes."""
    if "TransactionID" not in frame:
        raise ValueError("TransactionID is required")
    available = [column for column in IDENTITY_COLUMNS if column in frame]
    transactions = pd.DataFrame({
        "node_id": "tx:" + frame["TransactionID"].astype(str), "node_type": "transaction",
        "transaction_id": frame["TransactionID"].astype(str),
        "timestamp": frame.get("TransactionDT", pd.Series(range(len(frame)))).astype(float),
        "amount": frame.get("TransactionAmt", 0.0), "label": frame.get("isFraud", -1).astype(int),
    })
    links: list[dict[str, str]] = []
    identities: set[tuple[str, str]] = set()
    for row in frame[["TransactionID", *available]].itertuples(index=False):
        transaction_id = f"tx:{row[0]}"
        for column, value in zip(available, row[1:]):
            if pd.isna(value) or str(value).strip() == "":
                continue
            identity_id = f"id:{column}:{value}"
            identities.add((identity_id, column))
            links.append({"src": transaction_id, "dst": identity_id, "relation": f"shares_{column}"})
    identity_nodes = pd.DataFrame(
        [{"node_id": node, "node_type": kind, "transaction_id": "", "timestamp": 0.0, "amount": 0.0, "label": -1}
         for node, kind in sorted(identities)]
    )
    return pd.concat([transactions, identity_nodes], ignore_index=True), pd.DataFrame(links)

