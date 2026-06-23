from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from prefect import flow, task

from flowsentry.config import Settings
from flowsentry.drift.evidently_check import feature_drift
from flowsentry.drift.mmd import maximum_mean_discrepancy
from flowsentry.ingestion.common import add_velocity_features, structural_features
from flowsentry.ingestion.router import select_dataset
from flowsentry.training.train import train_pipeline


@task(retries=2, retry_delay_seconds=10)
def ingest_window(settings_path: str = "config.yaml", rows: int = 5_000) -> str:
    settings = Settings.load(settings_path)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = Path(settings.data.processed_dir) / "stream" / f"window_{timestamp}.parquet"
    output.parent.mkdir(parents=True, exist_ok=True)
    dataset = select_dataset(settings.data.raw_dir, settings.data.seed)
    frame = dataset.frame.sort_values(["timestamp", "transaction_id"], kind="stable").tail(rows)
    structural_features(add_velocity_features(frame)).to_parquet(output, index=False)
    return str(output)


@flow(name="flowsentry-daily-ingestion", log_prints=True)
def daily_ingestion_flow(settings_path: str = "config.yaml", rows: int = 5_000) -> str:
    return ingest_window(settings_path, rows)


@task
def calculate_drift(window_path: str, settings_path: str = "config.yaml") -> dict[str, object]:
    settings = Settings.load(settings_path)
    baseline_path = Path(settings.artifacts_dir) / "baseline_embeddings.npy"
    current_path = Path(window_path).with_suffix(".embeddings.npy")
    if not baseline_path.exists():
        raise FileNotFoundError("train a baseline before drift checks")
    baseline = np.load(baseline_path)
    if current_path.exists():
        current = np.load(current_path)
    else:
        frame = pd.read_parquet(window_path)
        numeric = frame.select_dtypes(include="number").fillna(0).to_numpy(dtype=np.float32)
        projection = np.random.default_rng(settings.data.seed).normal(size=(numeric.shape[1], baseline.shape[1])).astype(np.float32)
        current = numeric @ projection / max(numeric.shape[1], 1) ** 0.5
        np.save(current_path, current)
    mmd = maximum_mean_discrepancy(
        baseline[: settings.drift.reference_size], current[: settings.drift.reference_size],
        settings.drift.mmd_threshold, settings.drift.gamma,
    )
    current_frame = pd.read_parquet(window_path)
    baseline_frame_path = Path(settings.data.processed_dir) / "training_features.parquet"
    feature_result = feature_drift(pd.read_parquet(baseline_frame_path), current_frame) if baseline_frame_path.exists() else None
    drifted = mmd.drifted or bool(feature_result and feature_result.drifted)
    output = {
        "checked_at": datetime.now(timezone.utc).isoformat(), "mmd": mmd.score,
        "mmd_threshold": mmd.threshold, "feature_drift_share": feature_result.drift_share if feature_result else 0.0,
        "drifted": drifted,
    }
    history = Path(settings.artifacts_dir) / "drift_history.csv"
    pd.DataFrame([output]).to_csv(history, mode="a", header=not history.exists(), index=False)
    return output


@flow(name="flowsentry-drift-detection", log_prints=True)
def drift_detection_flow(window_path: str, settings_path: str = "config.yaml") -> dict[str, object]:
    return calculate_drift(window_path, settings_path)


@task
def retrain_and_shadow_gate(settings_path: str, minimum_pr_auc: float = 0.5) -> dict[str, object]:
    settings = Settings.load(settings_path)
    metrics = train_pipeline(settings)
    candidate = float(metrics["ablation"]["fusion"]["pr_auc"])
    incumbent_path = Path(settings.artifacts_dir) / "production_metrics.json"
    incumbent = json.loads(incumbent_path.read_text()).get("pr_auc", 0.0) if incumbent_path.exists() else 0.0
    promoted = candidate >= minimum_pr_auc and candidate >= incumbent
    if promoted:
        incumbent_path.write_text(json.dumps({"pr_auc": candidate, "promoted_at": datetime.now(timezone.utc).isoformat()}, indent=2))
        try:
            import mlflow
            client = mlflow.MlflowClient()
            versions = client.search_model_versions("name='FlowSentryFusion'")
            if versions:
                client.transition_model_version_stage("FlowSentryFusion", max(versions, key=lambda v: int(v.version)).version, "Production", archive_existing_versions=True)
        except Exception:
            pass
    return {"retrained": True, "candidate_pr_auc": candidate, "incumbent_pr_auc": incumbent, "promoted": promoted}


@flow(name="flowsentry-conditional-retraining", log_prints=True)
def conditional_retraining_flow(window_path: str, settings_path: str = "config.yaml") -> dict[str, object]:
    drift = drift_detection_flow(window_path, settings_path)
    if not drift["drifted"]:
        return {"retrained": False, "reason": "drift thresholds not exceeded", **drift}
    return {**drift, **retrain_and_shadow_gate(settings_path)}
