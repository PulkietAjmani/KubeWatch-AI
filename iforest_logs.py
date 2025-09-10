import joblib
from sklearn.ensemble import IsolationForest
import numpy as np

def train_iforest(X, seed=42):
    model = IsolationForest(n_estimators=300, contamination="auto", random_state=seed)
    model.fit(X)
    scores = -model.decision_function(X)  # higher = more anomalous
    return model, scores

def save_bundle(model, vectorizer, thr, path="models/logs_iforest.joblib"):
    joblib.dump({"model": model, "vectorizer": vectorizer, "thr": float(thr)}, path)

def load_bundle(path="models/logs_iforest.joblib"):
    return joblib.load(path)
