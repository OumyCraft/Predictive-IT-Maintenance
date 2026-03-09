from __future__ import annotations

import json
from pathlib import Path
import sys
import pandas as pd
import plotly.express as px
import streamlit as st
from joblib import load

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import clean_dataset

st.set_page_config(page_title="Predictive IT Maintenance", page_icon="🛠️", layout="wide")

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "simulated_metrics.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "best_model.joblib"
META_PATH = PROJECT_ROOT / "models" / "metadata.json"

st.title("🛠️ Analyse prédictive de panne IT")
st.caption("Prédiction d'incident à 24h sur serveurs / équipements réseau")

if not DATA_PATH.exists():
    st.error("Dataset introuvable. Lance `python -m src.data_simulation` ou `python -m src.run_all`.")
    st.stop()

if not MODEL_PATH.exists() or not META_PATH.exists():
    st.error("Modèle introuvable. Lance `python -m src.train` ou `python -m src.run_all`.")
    st.stop()

df = clean_dataset(pd.read_csv(DATA_PATH))
model = load(MODEL_PATH)
with open(META_PATH, "r", encoding="utf-8") as f:
    metadata = json.load(f)

feature_cols = [
    "asset_type",
    "cpu_usage",
    "ram_usage",
    "disk_io",
    "net_latency",
    "packet_loss",
    "temperature_c",
    "error_count_1h",
    "warning_count_1h",
    "reboot_count_24h",
]

score_proba = model.predict_proba(df[feature_cols])[:, 1]
df["risk_score"] = score_proba

col1, col2, col3, col4 = st.columns(4)
col1.metric("Lignes dataset", f"{len(df):,}")
col2.metric("Taux incident réel", f"{100*df['incident_next_24h'].mean():.1f}%")
col3.metric("ROC-AUC modèle", f"{metadata['metrics']['roc_auc']:.3f}")
col4.metric("Modèle retenu", metadata["model_name"])

left, right = st.columns([1.2, 1])

with left:
    st.subheader("Risque moyen par type d'équipement")
    risk_by_type = df.groupby("asset_type", as_index=False)["risk_score"].mean()
    fig_type = px.bar(risk_by_type, x="asset_type", y="risk_score", color="asset_type")
    fig_type.update_layout(showlegend=False, yaxis_title="Probabilité moyenne")
    st.plotly_chart(fig_type, use_container_width=True)

    st.subheader("Top actifs à risque")
    top_risk = (
        df.groupby("asset_id", as_index=False)["risk_score"]
        .mean()
        .sort_values("risk_score", ascending=False)
        .head(10)
    )
    st.dataframe(top_risk, use_container_width=True)

with right:
    st.subheader("Simulateur de prédiction")

    asset_type = st.selectbox("Type d'équipement", options=["server", "network"], index=0)
    cpu_usage = st.slider("CPU %", 0, 100, 70)
    ram_usage = st.slider("RAM %", 0, 100, 65)
    disk_io = st.slider("Disk I/O", 0, 1500, 500)
    net_latency = st.slider("Latence réseau (ms)", 0, 200, 30)
    packet_loss = st.slider("Packet loss %", 0.0, 20.0, 1.0)
    temperature_c = st.slider("Température (°C)", 10, 100, 45)
    error_count_1h = st.slider("Errors (1h)", 0, 100, 3)
    warning_count_1h = st.slider("Warnings (1h)", 0, 150, 6)
    reboot_count_24h = st.slider("Reboots (24h)", 0, 10, 0)

    payload = pd.DataFrame(
        [
            {
                "asset_type": asset_type,
                "cpu_usage": cpu_usage,
                "ram_usage": ram_usage,
                "disk_io": disk_io,
                "net_latency": net_latency,
                "packet_loss": packet_loss,
                "temperature_c": temperature_c,
                "error_count_1h": error_count_1h,
                "warning_count_1h": warning_count_1h,
                "reboot_count_24h": reboot_count_24h,
            }
        ]
    )

    proba = float(model.predict_proba(payload)[0, 1])
    pred = int(proba >= 0.5)

    st.metric("Probabilité incident à 24h", f"{proba*100:.1f}%")
    if pred == 1:
        st.error("⚠️ Risque élevé : maintenance préventive recommandée")
    else:
        st.success("✅ Risque modéré")

st.subheader("Distribution des scores de risque")
fig_dist = px.histogram(df, x="risk_score", nbins=30)
fig_dist.update_layout(xaxis_title="Probabilité", yaxis_title="Nombre d'observations")
st.plotly_chart(fig_dist, use_container_width=True)
