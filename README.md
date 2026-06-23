# FlowSentry

FlowSentry is a temporal graph fraud detection system for the kind of abuse that hides in relationships rather than in single rows. Fraud happens in networks: accounts, cards, devices, addresses, merchants, and mule chains can each look ordinary while their evolving neighborhood is suspicious. FlowSentry combines a Temporal Graph Network for event order and graph memory with an XGBoost branch for strong tabular signals, then fuses both views into one risk score. The key design insight is simple: do not force graph structure and transaction features to compete when they explain different parts of the fraud surface.

## Why each architectural decision was made

TGN over static GCN: FlowSentry uses a Temporal Graph Network because payment graphs are event streams, not frozen adjacency matrices. A static GCN can summarize who is connected to whom, but it does not preserve the order in which suspicious behavior emerges. TGN memory lets the model carry forward account and counterparty state as transactions arrive, which matches the operational reality of fraud monitoring and preserves the immutable 1-30 train, 31-40 validation, and 41-49 test split.

XGBoost fusion over pure GNN: A pure GNN is attractive, but fraud data usually contains high-value tabular signal in amount, velocity, hour, device, merchant, and engineered history features. XGBoost is excellent at those non-linear tabular cuts. FlowSentry keeps the tree model as a first-class branch and fuses its leaf-index embeddings with TGN embeddings, giving the final ensemble both graph memory and transaction-level precision.

SubgraphX over GradCAM: GradCAM-style methods are useful for dense feature maps, but FlowSentry needs graph-native attribution. SubgraphX asks which neighboring nodes and edges are responsible for a decision, then FlowSentry checks explanation fidelity by removing the selected subgraph and measuring confidence drop. That produces node-level evidence an analyst can inspect, not only a ranked list of input columns.

Prefect over Airflow: The project uses Prefect because the orchestration stays Python-native and close to the model code. Daily ingestion, drift detection, and conditional retraining can be expressed as normal Python functions with retries and flow metadata, without a YAML-heavy deployment layer. For this portfolio-scale system, that keeps the operational story visible instead of burying it in scheduler ceremony.

Streamlit over Grafana: Grafana is excellent when the main job is dashboarding time-series metrics through PromQL. FlowSentry needs an analyst-facing artifact that shows predictions, explanations, flagged transactions, and model behavior without requiring a metrics backend. Streamlit is sharper here: it is Python-native, demoable in one command, and easier to read as a portfolio product surface.

## Reproduce in one command

Run the full stack:

```bash
docker-compose up
```

Run the main workflows directly:

```bash
flowsentry train
flowsentry serve
streamlit run dashboard/app.py
pytest
```

For a fast local gate, use:

```bash
flowsentry train --smoke
```

Dataset priority is automatic. FlowSentry first checks `data/raw/elliptic/` for `txs_features.csv`, `txs_edgelist.csv`, and `txs_classes.csv`; then checks `data/raw/ieee-cis/` for `train_transaction.csv` and `train_identity.csv`; then generates a self-contained PaySim-compatible stream when neither external dataset is present.

## Key results

These values come from the current artifacts in `artifacts/metrics.json` and `artifacts/operational_metrics.json`.

| Metric | Value |
|---|---:|
| PR-AUC, XGB branch | 0.8667 |
| PR-AUC, TGN branch | 0.1655 |
| PR-AUC, ensemble | 0.8056 |
| F1@precision=0.9 | 0.0000 |
| Explanation fidelity confidence drop | 0.2153 +/- 0.0855 |
| p50 inference latency | 75.9 ms |
| p95 inference latency | 2824.9 ms |
| p99 inference latency | 4563.6 ms |

The strict validation threshold targets 90% precision. In the saved smoke artifact, that threshold produces zero F1 because the tiny test slice has very few positives above the operating cutoff; the PR-AUC values remain the more stable ranking metric for this run.

## Ablation table

| Model | PR-AUC | F1 | precision@500 |
|---|---:|---:|---:|
| GNN-only | 0.1655 | 0.0000 | 0.0065 |
| XGBoost-only | 0.8667 | 0.0000 | 0.0065 |
| Ensemble | 0.8056 | 0.0000 | 0.0065 |

## Temporal degradation

The temporal degradation artifact tracks three deployment strategies across test timesteps: a static model, a drift-triggered retrain, and a fixed-schedule retrain. The intended operational finding is that the static model degrades as fraud behavior shifts, drift-triggered retraining recovers fastest because it responds when the embedding or feature distribution moves, and schedule-based retraining sits in the middle because it eventually refreshes but can wait too long after the first drift signal. Open `notebooks/03_evaluation_curves.ipynb` to reproduce the chart from `artifacts/temporal_degradation.csv`.

## Repository map

- `src/flowsentry/ingestion`: dataset router, Elliptic++ loader, IEEE-CIS graph builder, PaySim fallback, and leakage-safe feature engineering
- `src/flowsentry/models`: Temporal Graph Network, XGBoost branch, and fusion MLP
- `src/flowsentry/explainability`: SubgraphX-style graph explanations and tabular SHAP support
- `src/flowsentry/drift`: MMD embedding drift and feature drift checks
- `src/flowsentry/orchestration`: Prefect ingestion, drift detection, conditional retraining, and promotion gate
- `src/flowsentry/serving` and `dashboard`: FastAPI risk scoring and Streamlit analyst dashboard
- `tests`, `notebooks`, `dvc.yaml`, `Dockerfile`, and `docker-compose.yml`: reproducibility, verification, and local operations
