
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
)

from src.features.pipeline import (
    clean,
    load_catalog,
    target,
    temporal_split,
)

# Загружаем данные и обученную модель
catalog = load_catalog()
df, _ = clean(
    pd.read_csv("data/base/base_60.csv"),
    catalog,
)
_, test = temporal_split(df, 0.2)

model = joblib.load("models/model_v1.joblib")

features = ["userId", "movieId", "timestamp"]
X = test[features].copy()
y_true = target(test)

# Исходные предсказания
original_prob = model.predict_proba(X)[:, 1]
threshold = 0.3

# Проверяем небольшие смещения времени
# 3600 секунд = 1 час, 86400 секунд = 1 сутки
shifts = {
    "plus_1_hour": 3600,
    "minus_1_hour": -3600,
    "plus_1_day": 86400,
    "minus_1_day": -86400,
}

results = {}

for scenario, shift_seconds in shifts.items():
    X_changed = X.copy()
    X_changed["timestamp"] = (
        X_changed["timestamp"] + shift_seconds
    )

    changed_prob = model.predict_proba(X_changed)[:, 1]

    original_pred = (original_prob >= threshold).astype(int)
    changed_pred = (changed_prob >= threshold).astype(int)

    results[scenario] = {
        "shift_seconds": shift_seconds,
        "mean_absolute_probability_change": float(
            np.mean(np.abs(changed_prob - original_prob))
        ),
        "max_absolute_probability_change": float(
            np.max(np.abs(changed_prob - original_prob))
        ),
        "changed_predictions_count": int(
            np.sum(original_pred != changed_pred)
        ),
        "changed_predictions_share": float(
            np.mean(original_pred != changed_pred)
        ),
        "roc_auc": float(
            roc_auc_score(y_true, changed_prob)
        ),
        "f1": float(f1_score(y_true, changed_pred)),
        "accuracy": float(
            accuracy_score(y_true, changed_pred)
        ),
    }

output = {
    "n_test": int(len(test)),
    "classification_threshold": threshold,
    "baseline": {
        "roc_auc": float(
            roc_auc_score(y_true, original_prob)
        ),
        "f1": float(
            f1_score(
                y_true,
                (original_prob >= threshold).astype(int),
            )
        ),
    },
    "scenarios": results,
}

# Сохраняем результаты
out = Path("reports/pr4")
out.mkdir(parents=True, exist_ok=True)

(out / "robustness_metrics.json").write_text(
    json.dumps(output, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

print(json.dumps(output, ensure_ascii=False, indent=2))
