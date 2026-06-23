from __future__ import annotations

import numpy as np
import pandas as pd


PAYMENT_TYPES = np.asarray(["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"])


def generate_paysim_stream(
    transactions: int = 20_000, accounts: int = 2_000, timesteps: int = 49,
    drift_timestep: int = 35, seed: int = 42,
) -> pd.DataFrame:
    """Generate a PaySim-compatible stream with a post-drift ring-fraud pattern."""
    if not 1 < drift_timestep <= timesteps:
        raise ValueError("drift_timestep must fall within the simulated range")
    rng = np.random.default_rng(seed)
    step = np.sort(rng.integers(1, timesteps + 1, transactions))
    src = rng.integers(0, accounts, transactions)
    dst = rng.integers(0, accounts, transactions)
    dst = np.where(src == dst, (dst + 1) % accounts, dst)
    kind = rng.choice(PAYMENT_TYPES, transactions, p=[.37, .18, .2, .08, .17])
    amount = rng.lognormal(4.0, 1.1, transactions)
    baseline = ((kind == "TRANSFER") | (kind == "CASH_OUT")) & (amount > np.quantile(amount, .985))
    ring_accounts = np.arange(min(30, accounts))
    drift = (step >= drift_timestep) & np.isin(src, ring_accounts) & np.isin(dst, ring_accounts)
    label = (baseline | drift).astype(int)
    amount = np.where(drift, rng.uniform(45, 490, transactions), amount)
    timestamp = 1_700_000_000 + step * 86400 + rng.integers(0, 86400, transactions)
    frame = pd.DataFrame({
        "transaction_id": [f"ps-{i}" for i in range(transactions)], "src": "acct:" + src.astype(str),
        "dst": "acct:" + dst.astype(str), "timestamp": timestamp, "timestep": step,
        "amount": amount.round(2), "transaction_type": kind, "label": label,
        "merchant_category": kind, "device_type": np.where(src % 3 == 0, "mobile", "web"),
        "fraud_pattern": np.where(drift, "post_drift_ring", np.where(baseline, "high_value", "none")),
    })
    return frame.sort_values(["timestamp", "transaction_id"]).reset_index(drop=True)

