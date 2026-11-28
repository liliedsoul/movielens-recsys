
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.features.pipeline import (
    clean,
    load_catalog,
    target,
    temporal_split,
)

catalog = load_catalog()
df, _ = clean(
    pd.read_csv("data/base/base_60.csv"),
    catalog,
)
train, test = temporal_split(df, 0.2)

y_train = np.asarray(target(train))
y_test = np.asarray(target(test))

majority_class = int(np.mean(y_train) >= 0.5)

# Константная модель: наиболее частый класс
baseline_pred = np.full(
    len(y_test),
    majority_class,
    dtype=int,
)

baseline_prob = np.full(
    len(y_test),
    float(np.mean(y_train)),
)

# Итоговая модель
model = joblib.load("models/model_v1.joblib")
features = ["userId", "movieId", "timestamp"]

model_prob = model.predict_proba(
    test[features]
)[:, 1]
model_pred = (model_prob >= 0.3).astype(int)


def calculate_metrics(y_true, y_pred, y_prob):
    return {
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),
        "precision": float(
            precision_score(
                y_true, y_pred, zero_division=0
            )
        ),
        "recall": float(
            recall_score(y_true, y_pred, zero_division=0)
        ),
        "f1": float(
            f1_score(y_true, y_pred, zero_division=0)
        ),
        "roc_auc": float(
            roc_auc_score(y_true, y_prob)
        ),
        "pr_auc": float(
            average_precision_score(y_true, y_prob)
        ),
    }


results = {
    "n_test": int(len(y_test)),
    "train_positive_rate": float(np.mean(y_train)),
    "majority_class": majority_class,
    "baseline": calculate_metrics(
        y_test, baseline_pred, baseline_prob
    ),
    "final_model": calculate_metrics(
        y_test, model_pred, model_prob
    ),
}

out = Path("reports/pr4")
out.mkdir(parents=True, exist_ok=True)

(out / "baseline_comparison.json").write_text(
    json.dumps(results, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

print("Сравнение с базовым решением:")
print(json.dumps(results, ensure_ascii=False, indent=2))
