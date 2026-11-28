
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src.features.pipeline import (
    clean,
    load_catalog,
    target,
    temporal_split,
)

catalog = load_catalog()
df, _ = clean(pd.read_csv("data/base/base_60.csv"), catalog)
_, test = temporal_split(df, 0.2)

model = joblib.load("models/model_v1.joblib")
y = target(test)

prob = model.predict_proba(
    test[["userId", "movieId", "timestamp"]]
)[:, 1]

rng = np.random.default_rng(42)
roc_scores = []
pr_scores = []

for _ in range(1000):
    idx = rng.integers(0, len(y), size=len(y))

    if len(np.unique(y[idx])) < 2:
        continue

    roc_scores.append(roc_auc_score(y[idx], prob[idx]))
    pr_scores.append(average_precision_score(y[idx], prob[idx]))

result = {
    "n_test": len(y),
    "n_bootstrap": len(roc_scores),
    "roc_auc": float(roc_auc_score(y, prob)),
    "roc_auc_ci95": np.percentile(
        roc_scores, [2.5, 97.5]
    ).tolist(),
    "pr_auc": float(average_precision_score(y, prob)),
    "pr_auc_ci95": np.percentile(
        pr_scores, [2.5, 97.5]
    ).tolist(),
}

out = Path("reports/pr4")
out.mkdir(parents=True, exist_ok=True)

(out / "bootstrap_metrics.json").write_text(
    json.dumps(result, indent=2),
    encoding="utf-8",
)

print(json.dumps(result, indent=2))
