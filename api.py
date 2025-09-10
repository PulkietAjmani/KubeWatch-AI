from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np
from src.models.iforest_logs import load_bundle
from src.features.logs import normalize_msg

app = FastAPI(title="KubeWatch AI - Logs API")
_bundle = load_bundle()  # loads model, vectorizer, thr

class LogEvent(BaseModel):
    level: str
    message: str

@app.get("/")
def root():
    return {"ok": True, "model": "iforest_logs", "threshold": _bundle["thr"]}

@app.post("/score/logs")
def score_logs(events: list[LogEvent]):
    texts = [e.level + " " + normalize_msg(e.message) for e in events]
    X = _bundle["vectorizer"].transform(texts)
    scores = -_bundle["model"].decision_function(X)
    pred = (scores >= _bundle["thr"]).astype(int).tolist()
    return {"scores": scores.tolist(), "pred": pred}
