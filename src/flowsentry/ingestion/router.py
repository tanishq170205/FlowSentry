from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from flowsentry.ingestion.adapters import elliptic_transactions, ieee_transactions
from flowsentry.ingestion.paysim import generate_paysim_stream
from flowsentry.schema import validate_transactions


LOGGER = logging.getLogger(__name__)

ELLIPTIC_FILES = ("txs_features.csv", "txs_edgelist.csv", "txs_classes.csv")
IEEE_CIS_FILES = ("train_transaction.csv", "train_identity.csv")


@dataclass(frozen=True)
class TemporalGraphDataset:
    """Source-agnostic transaction-event dataset consumed by FlowSentry training."""

    source: str
    frame: pd.DataFrame
    raw_dir: Path
    reason: str

    def __len__(self) -> int:
        return len(self.frame)


def _present_files(root: Path, filenames: tuple[str, ...]) -> list[Path]:
    return [root / filename for filename in filenames if (root / filename).exists()]


def _validate_dataset(dataset: TemporalGraphDataset) -> TemporalGraphDataset:
    validate_transactions(dataset.frame)
    return dataset


def select_dataset(raw_dir: str | Path = "data/raw", seed: int = 42, smoke: bool = False) -> TemporalGraphDataset:
    """Select Elliptic++, then IEEE-CIS, then generated PaySim as one unified dataset."""
    root = Path(raw_dir)
    elliptic_root = root / "elliptic"
    elliptic_present = _present_files(elliptic_root, ELLIPTIC_FILES)
    if len(elliptic_present) == len(ELLIPTIC_FILES):
        reason = f"found required Elliptic files: {', '.join(ELLIPTIC_FILES)}"
        LOGGER.info("Selected Elliptic++ dataset from %s because %s", elliptic_root, reason)
        return _validate_dataset(TemporalGraphDataset(
            source="elliptic++",
            frame=elliptic_transactions(elliptic_root),
            raw_dir=root,
            reason=reason,
        ))
    LOGGER.info(
        "Elliptic++ not selected from %s; present files were: %s",
        elliptic_root,
        [path.name for path in elliptic_present],
    )

    ieee_root = root / "ieee-cis"
    ieee_present = _present_files(ieee_root, IEEE_CIS_FILES)
    if len(ieee_present) == len(IEEE_CIS_FILES):
        transaction_path = ieee_root / "train_transaction.csv"
        identity_path = ieee_root / "train_identity.csv"
        reason = f"found required IEEE-CIS files: {', '.join(IEEE_CIS_FILES)}"
        LOGGER.info("Selected IEEE-CIS dataset from %s because %s", ieee_root, reason)
        return _validate_dataset(TemporalGraphDataset(
            source="ieee-cis",
            frame=ieee_transactions(transaction_path, identity_path),
            raw_dir=root,
            reason=reason,
        ))
    LOGGER.info(
        "IEEE-CIS not selected from %s; present files were: %s",
        ieee_root,
        [path.name for path in ieee_present],
    )

    transactions = 2_500 if smoke else 20_000
    reason = (
        "required Elliptic++ and IEEE-CIS files were not present; "
        f"generated {transactions:,} PaySim-compatible transactions with seed {seed}"
    )
    LOGGER.info("Selected generated PaySim fallback because %s", reason)
    return _validate_dataset(TemporalGraphDataset(
        source="paysim-generated",
        frame=generate_paysim_stream(transactions=transactions, seed=seed),
        raw_dir=root,
        reason=reason,
    ))
