import os
import pandas as pd
from src.data.synth_logs import generate_logs
from src.features.logs import build_log_matrix
from src.models.iforest_logs import train_iforest, save_bundle

os.makedirs("data", exist_ok=True)
os.makedirs("models", exist_ok=True)

def main():
    # 1) Generate data
    df = generate_logs()
    df.to_parquet("data/logs_raw.parquet")

    # 2) Features + train
    X, vect = build_log_matrix(df)
    model, scores = train_iforest(X)
    thr = pd.Series(scores).quantile(0.95)

    # 3) Save artifacts + scored data
    save_bundle(model, vect, thr, "models/logs_iforest.joblib")
    df.assign(score=scores, pred=(scores >= thr).astype(int)).to_parquet("data/logs_scored.parquet")

    print(f"✅ Trained IsolationForest | threshold(p95)={thr:.4f}")
    print("📦 Saved: models/logs_iforest.joblib, data/logs_scored.parquet")

if __name__ == "__main__":
    main()
