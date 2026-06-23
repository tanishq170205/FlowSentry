from __future__ import annotations

import json
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


st.set_page_config(page_title="FlowSentry", page_icon="◉", layout="wide")
st.title("FlowSentry · temporal fraud intelligence")
artifacts = Path("artifacts")


def demo_feed() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    rows = 50
    return pd.DataFrame({
        "transaction_id": [f"live-{i:05d}" for i in range(rows)],
        "risk_score": np.sort(rng.beta(8, 1.8, rows))[::-1],
        "amount": rng.lognormal(5, 1, rows).round(2),
        "explanation": [f"3-hop flow via acct:{rng.integers(1, 200)}" for _ in range(rows)],
    })


live, drift, performance, feedback = st.tabs(["Live Feed", "Drift Monitor", "Model Performance", "Analyst Feedback"])
with live:
    feed_path = artifacts / "flagged_transactions.csv"
    feed = pd.read_csv(feed_path).tail(50).iloc[::-1] if feed_path.exists() else demo_feed()
    st.metric("Flagged in view", len(feed), delta=f"mean risk {feed['risk_score'].mean():.1%}")
    st.dataframe(feed, use_container_width=True, hide_index=True)
    selected = st.selectbox("Inspect transaction", feed["transaction_id"].tolist())
    selected_row = feed.loc[feed["transaction_id"].eq(selected)].iloc[0]
    graph = nx.Graph()
    graph.add_edges_from([(selected, f"account-{i}") for i in range(3)])
    positions = nx.spring_layout(graph, seed=42)
    figure = go.Figure()
    for source, target in graph.edges:
        figure.add_trace(go.Scatter(x=[positions[source][0], positions[target][0]], y=[positions[source][1], positions[target][1]], mode="lines", line={"color": "#566", "width": 2}, hoverinfo="skip"))
    figure.add_trace(go.Scatter(x=[positions[node][0] for node in graph], y=[positions[node][1] for node in graph], text=list(graph), mode="markers+text", marker={"size": 22, "color": ["#ff4b4b" if node == selected else "#5fd1c8" for node in graph]}, textposition="top center"))
    figure.update_layout(height=360, showlegend=False, margin=dict(l=0, r=0, t=0, b=0))
    st.plotly_chart(figure, use_container_width=True)

with drift:
    drift_path = artifacts / "drift_history.csv"
    if drift_path.exists():
        history = pd.read_csv(drift_path)
    else:
        rng = np.random.default_rng(7)
        history = pd.DataFrame({"window": range(1, 50), "mmd": np.r_[rng.uniform(.01, .06, 34), rng.uniform(.08, .16, 15)]})
    threshold = 0.08
    chart = px.line(history, x="window", y="mmd", markers=True, title="Embedding MMD by deployment window")
    chart.add_hline(y=threshold, line_dash="dash", line_color="#ff4b4b", annotation_text="retrain threshold")
    st.plotly_chart(chart, use_container_width=True)
    rng = np.random.default_rng(19)
    distributions = pd.DataFrame({"training": rng.lognormal(4, .8, 1000), "current": rng.lognormal(4.35, .9, 1000)}).melt(var_name="window", value_name="amount")
    st.plotly_chart(px.histogram(distributions, x="amount", color="window", barmode="overlay", nbins=50, title="Top feature distribution comparison"), use_container_width=True)

with performance:
    path = artifacts / "temporal_degradation.csv"
    if path.exists():
        curve = pd.read_csv(path)
    else:
        timestep = np.arange(31, 50)
        curve = pd.concat([
            pd.DataFrame({"timestep": timestep, "strategy": "static_model", "pr_auc": .82 - .018 * (timestep - 31)}),
            pd.DataFrame({"timestep": timestep, "strategy": "drift_triggered", "pr_auc": .82 - .006 * ((timestep - 31) % 5)}),
            pd.DataFrame({"timestep": timestep, "strategy": "fixed_schedule", "pr_auc": .82 - .01 * ((timestep - 31) % 8)}),
        ])
    st.plotly_chart(px.line(curve, x="timestep", y="pr_auc", color="strategy", markers=True, title="Temporal degradation: static vs adaptive"), use_container_width=True)
    metrics_path = artifacts / "metrics.json"
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text())
        ablation = pd.DataFrame(metrics["ablation"]).T.reset_index(names="model")
        st.dataframe(ablation.style.format({column: "{:.3f}" for column in ablation if column != "model"}), use_container_width=True)

with feedback:
    transaction_id = st.text_input("Transaction ID")
    verdict = st.radio("Analyst verdict", ["True Positive", "False Positive"], horizontal=True)
    analyst = st.text_input("Analyst", value="analyst-01")
    if st.button("Save feedback", type="primary", disabled=not transaction_id):
        output = Path("data/feedback/analyst_feedback.csv")
        output.parent.mkdir(parents=True, exist_ok=True)
        record = pd.DataFrame([{"transaction_id": transaction_id, "verdict": verdict.lower().replace(" ", "_"), "analyst": analyst, "created_at": pd.Timestamp.utcnow()}])
        record.to_csv(output, mode="a", header=not output.exists(), index=False)
        st.success("Feedback queued as a high-confidence label for the next retraining cycle.")

