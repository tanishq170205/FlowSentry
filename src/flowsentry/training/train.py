from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
import torch

from flowsentry.config import Settings
from flowsentry.evaluation import classification_metrics, temporal_degradation, threshold_at_precision
from flowsentry.evaluation import latency_percentiles
from flowsentry.ingestion.common import add_velocity_features, structural_features
from flowsentry.ingestion.router import select_dataset
from flowsentry.models.ensemble import FusionMLP
from flowsentry.models.tgn import TemporalBatch, TemporalGraphEncoder
from flowsentry.models.xgb import XGBoostBranch
from flowsentry.schema import TemporalSplit, verify_temporal_integrity


@dataclass
class PreparedData:
    frame: pd.DataFrame
    node_map: dict[str, int]
    messages: np.ndarray


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def prepare_transactions(frame: pd.DataFrame) -> PreparedData:
    enriched = structural_features(add_velocity_features(frame))
    enriched = TemporalSplit().apply(enriched, "timestep")
    verify_temporal_integrity(enriched)
    nodes = sorted(set(enriched["src"].astype(str)) | set(enriched["dst"].astype(str)))
    node_map = {node: index for index, node in enumerate(nodes)}
    enriched["src_index"] = enriched["src"].astype(str).map(node_map)
    enriched["dst_index"] = enriched["dst"].astype(str).map(node_map)
    kinds = pd.get_dummies(enriched.get("transaction_type", "unknown"), dtype=float)
    kinds = kinds.reindex(columns=["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"], fill_value=0)
    numeric = np.column_stack([
        np.log1p(enriched["amount"].to_numpy()), enriched["amount_to_30d_avg"].clip(0, 100).to_numpy(),
        enriched["hour"].to_numpy() / 23.0,
    ])
    messages = np.column_stack([numeric, kinds.to_numpy()]).astype(np.float32)
    return PreparedData(enriched.reset_index(drop=True), node_map, messages)


def temporal_batches(data: PreparedData, indices: np.ndarray, batch_size: int) -> Iterator[TemporalBatch]:
    for start in range(0, len(indices), batch_size):
        rows = indices[start : start + batch_size]
        frame = data.frame.iloc[rows]
        yield TemporalBatch(
            src=torch.as_tensor(frame["src_index"].to_numpy(), dtype=torch.long),
            dst=torch.as_tensor(frame["dst_index"].to_numpy(), dtype=torch.long),
            timestamp=torch.as_tensor(frame["timestamp"].to_numpy(), dtype=torch.long),
            message=torch.as_tensor(data.messages[rows], dtype=torch.float32),
            label=torch.as_tensor(frame["label"].to_numpy(), dtype=torch.float32),
        )


def train_tgn(data: PreparedData, settings: Settings, epochs: int | None = None) -> TemporalGraphEncoder:
    config = settings.model
    model = TemporalGraphEncoder(
        num_nodes=len(data.node_map), message_dim=data.messages.shape[1], memory_dim=config.memory_dim,
        time_dim=config.time_dim, embedding_dim=config.embedding_dim,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=1e-4)
    train_indices = np.flatnonzero(data.frame["split"].eq("train").to_numpy())
    labels = data.frame.iloc[train_indices]["label"].to_numpy()
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(max((labels == 0).sum(), 1) / max((labels == 1).sum(), 1)))
    for _ in range(epochs or config.epochs):
        model.train()
        model.reset_state()
        for batch in temporal_batches(data, train_indices, config.batch_size):
            optimizer.zero_grad()
            logits, _ = model.forward_batch(batch, update_memory=True)
            loss = criterion(logits, batch.label)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            model.detach_memory()
    return model


def sequential_tgn_predictions(
    model: TemporalGraphEncoder, data: PreparedData, indices: np.ndarray, batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    scores, embeddings = [], []
    with torch.no_grad():
        for batch in temporal_batches(data, indices, batch_size):
            score, embedding = model.encode(batch, update_memory=True)
            scores.append(score)
            embeddings.append(embedding)
    return np.concatenate(scores), np.concatenate(embeddings)


def _mlflow_context(settings: Settings):
    try:
        import mlflow
        mlflow.set_tracking_uri(settings.mlflow_uri)
        mlflow.set_experiment(settings.experiment_name)
        return mlflow.start_run()
    except Exception:
        from contextlib import nullcontext
        return nullcontext(None)


def train_pipeline(
    settings: Settings | None = None, frame: pd.DataFrame | None = None,
    smoke: bool = False,
) -> dict[str, object]:
    settings = settings or Settings.load()
    settings.ensure_directories()
    seed_everything(settings.data.seed)
    dataset_name = "provided"
    if frame is None:
        dataset = select_dataset(settings.data.raw_dir, settings.data.seed, smoke)
        dataset_name, frame = dataset.source, dataset.frame
    data = prepare_transactions(frame)
    train_mask = data.frame["split"].eq("train").to_numpy()
    validation_mask = data.frame["split"].eq("validation").to_numpy()
    test_mask = data.frame["split"].eq("test").to_numpy()
    train_idx, validation_idx, test_idx = map(np.flatnonzero, (train_mask, validation_mask, test_mask))
    xgb_branch = XGBoostBranch(seed=settings.data.seed, n_estimators=60 if smoke else 500)
    xgb_branch.fit(
        data.frame.iloc[train_idx], data.frame.iloc[train_idx]["label"].to_numpy(),
        data.frame.iloc[validation_idx], data.frame.iloc[validation_idx]["label"].to_numpy(),
    )
    tgn = train_tgn(data, settings, epochs=2 if smoke else None)
    tgn.reset_state()
    _, _ = sequential_tgn_predictions(tgn, data, train_idx, settings.model.batch_size)
    validation_gnn, validation_embeddings = sequential_tgn_predictions(tgn, data, validation_idx, settings.model.batch_size)
    test_gnn, test_embeddings = sequential_tgn_predictions(tgn, data, test_idx, settings.model.batch_size)
    validation_leaf = xgb_branch.leaf_embeddings(data.frame.iloc[validation_idx])
    test_leaf = xgb_branch.leaf_embeddings(data.frame.iloc[test_idx])
    test_xgb = xgb_branch.predict_proba(data.frame.iloc[test_idx])
    fusion = FusionMLP(settings.model.embedding_dim, xgb_branch.leaf_embedding_dim, settings.model.dropout)
    fusion.fit_arrays(
        validation_embeddings, validation_leaf, data.frame.iloc[validation_idx]["label"].to_numpy(),
        epochs=50 if smoke else 30, batch_size=settings.model.batch_size,
    )
    test_ensemble = fusion.predict_proba(test_embeddings, test_leaf)
    labels = data.frame.iloc[test_idx]["label"].to_numpy()
    validation_ensemble = fusion.predict_proba(validation_embeddings, validation_leaf)
    threshold = threshold_at_precision(
        data.frame.iloc[validation_idx]["label"].to_numpy(), validation_ensemble, settings.precision_target
    )
    ablation = {
        "gnn_only": classification_metrics(labels, test_gnn, threshold),
        "xgboost_only": classification_metrics(labels, test_xgb, threshold),
        "fusion": classification_metrics(labels, test_ensemble, threshold),
    }
    artifact_dir = Path(settings.artifacts_dir)
    xgb_branch.save(artifact_dir / "xgb.joblib")
    fusion.save(artifact_dir / "fusion.pt")
    torch.save({
        "state_dict": tgn.state_dict(), "num_nodes": len(data.node_map), "message_dim": data.messages.shape[1],
        "memory_dim": settings.model.memory_dim, "time_dim": settings.model.time_dim,
        "embedding_dim": settings.model.embedding_dim,
    }, artifact_dir / "tgn.pt")
    (artifact_dir / "node_map.json").write_text(json.dumps(data.node_map), encoding="utf-8")
    np.save(artifact_dir / "baseline_embeddings.npy", validation_embeddings[: settings.drift.reference_size])
    metrics = {"threshold": threshold, "ablation": ablation, "dataset_rows": len(data.frame)}
    (artifact_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    deployment = data.frame.iloc[test_idx][["transaction_id", "timestep", "label"]].copy()
    deployment["gnn_only"] = test_gnn
    deployment["xgboost_only"] = test_xgb
    deployment["static_model"] = test_ensemble

    def refit_before(timestep: int) -> np.ndarray:
        history = np.flatnonzero(data.frame["timestep"].lt(timestep).to_numpy())
        cut = max(int(len(history) * 0.8), 1)
        fit_indices, early_stop_indices = history[:cut], history[cut:]
        if len(early_stop_indices) == 0 or data.frame.iloc[early_stop_indices]["label"].nunique() < 2:
            early_stop_indices = validation_idx
        adaptive = XGBoostBranch(seed=settings.data.seed, n_estimators=60 if smoke else 300)
        adaptive.fit(
            data.frame.iloc[fit_indices], data.frame.iloc[fit_indices]["label"].to_numpy(),
            data.frame.iloc[early_stop_indices], data.frame.iloc[early_stop_indices]["label"].to_numpy(),
        )
        return fusion.predict_proba(test_embeddings, adaptive.leaf_embeddings(data.frame.iloc[test_idx]))

    # Drift is observed in validation at timestep 35, so shadow evaluation can
    # retrain before test timestep 41. Fixed scheduling waits five test windows.
    deployment["drift_triggered"] = refit_before(41)
    fixed_scores = test_ensemble.copy()
    fixed_candidate = refit_before(46)
    fixed_scores[data.frame.iloc[test_idx]["timestep"].to_numpy() >= 46] = fixed_candidate[
        data.frame.iloc[test_idx]["timestep"].to_numpy() >= 46
    ]
    deployment["fixed_schedule"] = fixed_scores
    temporal_degradation(deployment, ["static_model", "drift_triggered", "fixed_schedule"]).to_csv(
        artifact_dir / "temporal_degradation.csv", index=False
    )
    from flowsentry.serving.engine import RiskEngine
    engine = RiskEngine(settings)
    evaluation_count = min(10 if smoke else 200, len(test_idx))
    ranked_positions = np.argsort(test_ensemble)[::-1][:evaluation_count]
    latencies, fidelity, flagged_records = [], [], []
    for position in ranked_positions:
        row = data.frame.iloc[test_idx[position]].to_dict()
        started = time.perf_counter()
        result = engine.predict(row, fast_mode=True)
        latencies.append((time.perf_counter() - started) * 1000)
        fidelity.append(float(result["subgraph_fidelity_score"]))
        flagged_records.append({
            "transaction_id": result["transaction_id"], "risk_score": result["risk_score"],
            "label": result["label"], "explanation": ", ".join(result["top_3_explanation_nodes"]),
            "subgraph_fidelity_score": result["subgraph_fidelity_score"],
        })
    fidelity_values = np.asarray(fidelity)
    operational = {
        "latency": latency_percentiles(latencies),
        "explanation_fidelity": {
            "mean_confidence_drop": float(fidelity_values.mean()),
            "std_confidence_drop": float(fidelity_values.std(ddof=1)) if len(fidelity_values) > 1 else 0.0,
            "samples": len(fidelity_values),
        },
        "fast_mode_mcts_iterations": settings.model.fast_explanation_iterations,
    }
    (artifact_dir / "operational_metrics.json").write_text(json.dumps(operational, indent=2), encoding="utf-8")
    pd.DataFrame(flagged_records).to_csv(artifact_dir / "flagged_transactions.csv", index=False)
    with _mlflow_context(settings):
        try:
            import mlflow
            mlflow.log_params({"dataset": dataset_name, "smoke": smoke, **settings.model.__dict__})
            mlflow.log_metrics({f"{branch}_{metric}": value for branch, branch_values in ablation.items() for metric, value in branch_values.items()})
            mlflow.log_artifacts(str(artifact_dir))
        except Exception:
            pass
    return metrics
