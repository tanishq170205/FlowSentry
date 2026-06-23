# FlowSentry

> Temporal graph fraud detection -- catching abuse that hides in relationships, not rows.

FlowSentry is a fraud detection system for transactions that are suspicious because of the network around them. A single account, wallet, card, or merchant can look normal by itself while its changing neighborhood shows coordinated abuse. FlowSentry combines a Temporal Graph Network for event order and graph memory with an XGBoost branch for strong transaction features, then fuses both into one risk score. The key design insight is that graph structure and tabular transaction behavior explain different parts of fraud, so the system keeps both views instead of forcing one model to do everything.

## Architecture

```text
Raw transaction events
        |
        +--> TGN branch
        |       Temporal Graph Network
        |       - remembers account and counterparty state over time
        |       - preserves transaction order as edges arrive
        |
        +--> XGBoost branch
                Gradient-boosted trees
                - amount, velocity, hour, device, merchant features
                - leaf-index embeddings passed to the fusion model

TGN embedding + XGBoost leaf embedding
        |
        v
Fusion MLP
        |
        v
Final fraud risk score
```

## Why each architectural decision was made

| Decision | Alternative considered | Why FlowSentry uses it |
|---|---|---|
| TGN over static GCN | Static GCN | Payment and crypto graphs are event streams, not frozen matrices. TGN memory preserves the order in which suspicious behavior emerges and supports the fixed temporal split: timesteps 1-30 train, 31-40 validation, 41-49 test. |
| XGBoost fusion over pure GNN | Pure GNN | Fraud data has high-signal tabular features such as amount, velocity, device, merchant, and timing. XGBoost handles those cuts well, while the TGN handles graph context. Fusion keeps both strengths. |
| SubgraphX over GradCAM | GradCAM | FlowSentry needs graph-native explanations. SubgraphX identifies which neighboring nodes and edges drove a decision, then fidelity is checked by removing that subgraph and measuring confidence drop. |
| Prefect over Airflow | Airflow | Prefect keeps ingestion, drift checks, and conditional retraining as Python functions with retries. That is easier to understand and run locally than a YAML-heavy scheduler setup. |
| Streamlit over Grafana | Grafana | The dashboard is an analyst-facing app with predictions, explanations, flagged transactions, model metrics, and feedback. Streamlit fits that product surface better than a PromQL-style metrics dashboard. |

## Results

These numbers are read from the current local artifacts:

- `artifacts/metrics.json`
- `artifacts/operational_metrics.json`

Current artifact dataset size: **46,564 rows**.

### Key metrics

| Metric | Value |
|---|---:|
| PR-AUC, XGBoost branch | 0.2040 |
| PR-AUC, TGN branch | 0.0587 |
| PR-AUC, ensemble | 0.1566 |
| F1 at precision=0.9 | 0.0000 |
| Explanation fidelity confidence drop | 0.1360 +/- 0.0923 |
| p50 inference latency | 47.9 ms |
| p95 inference latency | 938.1 ms |
| p99 inference latency | 1509.0 ms |

The saved threshold is intentionally strict because it targets high precision. On the current artifact, F1 is 0.0000 at that threshold, so PR-AUC and precision-at-k are the more useful ranking indicators.

### Ablation

| Model | PR-AUC | F1 | precision@100 | precision@500 |
|---|---:|---:|---:|---:|
| GNN-only | 0.0587 | 0.0000 | 0.0000 | 0.0000 |
| XGBoost-only | 0.2040 | 0.0000 | 0.3500 | 0.1840 |
| Ensemble | 0.1566 | 0.0000 | 0.0200 | 0.2260 |

### Temporal degradation

FlowSentry writes a temporal degradation curve to `artifacts/temporal_degradation.csv`. It compares three deployment strategies:

- Static model: keeps the same model and can degrade as fraud patterns shift.
- Drift-triggered retrain: retrains after embedding or feature drift and usually responds fastest.
- Fixed-schedule retrain: refreshes on a calendar schedule, which is simpler but may react late.

Open `notebooks/03_evaluation_curves.ipynb` to reproduce the chart.

## Quickstart

Run commands from the project root:

```powershell
cd C:\Users\Tanis\Documents\FlowSentry
.\.venv\Scripts\Activate.ps1
```

Run tests:

```powershell
python -m pytest --cov=src tests/ -v
```

Train a fast smoke model:

```powershell
flowsentry train --smoke
```

Train normally:

```powershell
flowsentry train
```

Start the FastAPI service:

```powershell
flowsentry serve
```

Then open:

```text
http://localhost:8000/docs
```

Start the Streamlit dashboard in a second terminal:

```powershell
streamlit run dashboard/app.py
```

Then open:

```text
http://localhost:8501
```

Full local stack:

```powershell
docker-compose up
```

## Dataset priority

FlowSentry automatically chooses the best available dataset. It does not mix all datasets in one run; it selects the first complete source in this order:

1. Elliptic++ from `data/raw/elliptic/`
   - `txs_features.csv`
   - `txs_edgelist.csv`
   - `txs_classes.csv`
2. IEEE-CIS from `data/raw/ieee-cis/`
   - `train_transaction.csv`
   - `train_identity.csv`
3. Generated PaySim-compatible fallback
   - used when neither real dataset is available

Check the selected dataset:

```powershell
python -c "from flowsentry.ingestion.router import select_dataset; d=select_dataset('data/raw', smoke=True); print(d.source); print(d.reason)"
```

## Analyst dashboard

The Streamlit dashboard has four main views:

- Live Feed: flagged transactions and risk scores.
- Drift Monitor: distribution shift checks over time.
- Model Performance: PR-AUC, ablations, latency, and degradation curves.
- Analyst Feedback: lets an analyst mark a flagged transaction as a true positive or false positive.

Example feedback IDs from the current flagged artifact include:

```text
155676366  true positive
196089283  false positive
70795614   false positive
```

## Repository layout

```text
src/flowsentry/
  ingestion/        Dataset router, Elliptic++ loader, IEEE-CIS graph builder,
                    PaySim fallback, leakage-safe feature engineering
  models/           Temporal Graph Network, XGBoost branch, fusion MLP
  explainability/   SubgraphX graph explanations, tabular SHAP
  drift/            MMD embedding drift and feature drift checks
  orchestration/    Prefect ingestion, drift detection, conditional retraining
  serving/          FastAPI risk-scoring endpoint

dashboard/          Streamlit analyst dashboard
notebooks/          EDA, graph construction, and evaluation notebooks
tests/              Regression and integration tests
dvc.yaml            Data and artifact pipeline
Dockerfile          Container image definition
docker-compose.yml  Full local stack
```

## Validation split

FlowSentry prevents temporal leakage by splitting on time, never by random shuffling:

| Split | Timesteps |
|---|---|
| Train | 1-30 |
| Validation | 31-40 |
| Test | 41-49 |

That means the model is always evaluated on future transactions relative to its training window.

## Author

Tanishq Sharma -- B.Tech Electronics & Communication Engineering, IIIT Kota

## License

Developed for academic and research purposes. Free to modify and extend for educational use.
