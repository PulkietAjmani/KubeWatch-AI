from __future__ import annotations
import random, uuid
from datetime import datetime, timedelta
import pandas as pd

LEVELS = ["INFO", "WARN", "ERROR"]
TEMPLATES = [
    "Pulled image {img} for pod={pod}",
    "Probe failed for container={c} on node={n}",
    "OOMKill for pod={pod} container={c}",
    "Back-off restarting failed container {c} in pod {pod}",
    "Latency p95={lat}ms service={svc} route={r}",
]

def generate_logs(n=5000, hours=12, anomaly_ratio=0.03, seed=42) -> pd.DataFrame:
    random.seed(seed)
    start = datetime.now() - timedelta(hours=hours)
    rows = []
    for i in range(n):
        ts = start + timedelta(seconds=i * 3)
        pod = f"svc-{random.randint(1,8)}-{uuid.uuid4().hex[:5]}"
        c = f"app-{random.randint(1,4)}"
        level = random.choices(LEVELS, weights=[0.85, 0.1, 0.05])[0]
        tmpl = random.choice(TEMPLATES)
        msg = tmpl.format(
            img=f"ghcr.io/app:{random.randint(10,30)}",
            pod=pod,
            c=c,
            n=f"node-{random.randint(1,3)}",
            lat=random.randint(40, 200),
            svc=f"svc-{random.randint(1,3)}",
            r=random.choice(['/health','/login','/checkout']),
        )
        label = 0
        # inject anomalies
        if random.random() < anomaly_ratio:
            level = "ERROR"
            if any(x in msg for x in ["Probe failed", "OOMKill", "Back-off"]):
                label = 1
        rows.append((ts.isoformat(timespec="seconds"), level, msg, pod, c, label))
    return pd.DataFrame(rows, columns=["ts","level","message","pod","container","label"])
