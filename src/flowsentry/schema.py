from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


TABULAR_FEATURES = [
    "amount", "velocity_count_1h", "velocity_count_6h", "velocity_count_24h",
    "velocity_sum_1h", "velocity_sum_6h", "velocity_sum_24h", "time_gap",
    "amount_to_7d_avg", "amount_to_30d_avg", "log_amount", "hour", "day_of_week",
    "degree", "cluster_coefficient", "merchant_category", "device_type",
]
NUMERIC_FEATURES = [name for name in TABULAR_FEATURES if name not in {"merchant_category", "device_type"}]
CATEGORICAL_FEATURES = ["merchant_category", "device_type"]


@dataclass(frozen=True)
class TemporalSplit:
    train: tuple[int, int] = (1, 30)
    validation: tuple[int, int] = (31, 40)
    test: tuple[int, int] = (41, 49)

    def name_for(self, timestep: int) -> str:
        if self.train[0] <= timestep <= self.train[1]:
            return "train"
        if self.validation[0] <= timestep <= self.validation[1]:
            return "validation"
        if self.test[0] <= timestep <= self.test[1]:
            return "test"
        raise ValueError(f"timestep {timestep} is outside 1..49")

    def apply(self, frame: pd.DataFrame, column: str = "timestep") -> pd.DataFrame:
        result = frame.copy()
        result["split"] = result[column].astype(int).map(self.name_for)
        verify_temporal_integrity(result, column)
        return result


def verify_temporal_integrity(frame: pd.DataFrame, timestep_col: str = "timestep") -> None:
    required = {timestep_col, "split"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"missing temporal columns: {sorted(missing)}")
    groups = {name: set(group[timestep_col].astype(int)) for name, group in frame.groupby("split")}
    if groups.get("train", set()) & (groups.get("validation", set()) | groups.get("test", set())):
        raise ValueError("training timesteps overlap evaluation timesteps")
    if groups.get("validation", set()) & groups.get("test", set()):
        raise ValueError("validation and test timesteps overlap")
    if groups.get("train") and groups.get("validation"):
        if max(groups["train"]) >= min(groups["validation"]):
            raise ValueError("temporal order violation between train and validation")
    if groups.get("validation") and groups.get("test"):
        if max(groups["validation"]) >= min(groups["test"]):
            raise ValueError("temporal order violation between validation and test")


def validate_transactions(frame: pd.DataFrame) -> None:
    required = {"transaction_id", "src", "dst", "timestamp", "amount", "label", "timestep"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"missing transaction columns: {sorted(missing)}")
    if frame["transaction_id"].duplicated().any():
        raise ValueError("transaction_id must be unique")
    if (pd.to_numeric(frame["amount"], errors="coerce") < 0).any():
        raise ValueError("amount must be non-negative")
    if not set(frame["label"].dropna().astype(int).unique()).issubset({0, 1}):
        raise ValueError("label must be binary")

