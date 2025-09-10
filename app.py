import pandas as pd
import streamlit as st

st.set_page_config("KubeWatch AI — Logs Dashboard", "🛰️", layout="wide")
st.title("🛰️ KubeWatch AI — Logs Anomaly Timeline")

df = pd.read_parquet("data/logs_scored.parquet")
df["ts"] = pd.to_datetime(df["ts"])

col1, col2 = st.columns(2)
with col1:
    st.subheader("Anomaly score over time")
    st.line_chart(df.set_index("ts")[["score"]])

with col2:
    st.subheader("Top anomalous log lines")
    st.dataframe(df.sort_values("score", ascending=False)[["ts","level","message","score"]].head(25))

st.caption("Synthetic data; Isolation Forest on TF-IDF features. Threshold = 95th percentile.")
