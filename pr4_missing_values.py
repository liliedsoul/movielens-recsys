
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.features.pipeline import (
    clean,
    load_catalog,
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

# Проверяем пропуски на небольшой части тестовой выборки
sample = X.head(100).copy()

results = {}

for column in features:
    X_changed = sample.copy()

    # Создаём пропуск в первой записи
    X_changed.loc[X_changed.index[0], column] = np.nan

    try:
        probabilities = model.predict_proba(X_changed)[:, 1]

        results[column] = {
            "status": "success",
            "n_rows": int(len(probabilities)),
            "all_probabilities_finite": bool(
                np.isfinite(probabilities).all()
            ),
            "min_probability": float(
                np.min(probabilities)
            ),
            "max_probability": float(
                np.max(probabilities)
            ),
        }

    except Exception as error:
        results[column] = {
            "status": "error",
            "error_type": type(error).__name__,
            "error_message": str(error)[:500],
        }

output = {
    "n_test": int(len(test)),
    "n_sample": int(len(sample)),
    "missing_values_per_scenario": 1,
    "scenarios": results,
}

# Сохраняем результаты
out = Path("reports/pr4")
out.mkdir(parents=True, exist_ok=True)

(out / "missing_values_metrics.json").write_text(
    json.dumps(output, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

print(json.dumps(output, ensure_ascii=False, indent=2))
