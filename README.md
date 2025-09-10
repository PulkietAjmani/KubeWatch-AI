# 🛰️ KubeWatch AI — Logs Anomaly Detection (MVP)

Detect anomalous Kubernetes-style log events using **TF-IDF** features + **Isolation Forest**, serve a real-time scoring API with **FastAPI**, and visualize incidents in a **Streamlit** dashboard.  
No real cluster required — a synthetic data generator ships with the project so anyone can run it locally or with Docker.

---

## 🚀 What this shows
- **ML:** Feature engineering for logs (template normalization → TF-IDF), unsupervised anomaly detection (Isolation Forest), thresholding (P95).
- **Systems:** Data generation → training → artifact storage → serving API → dashboard.
- **MLOps hygiene:** Reproducible env, Dockerized services, clean repo structure, artifacts ignored from VCS.
