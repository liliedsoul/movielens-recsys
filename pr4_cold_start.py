
import json
from pathlib import Path

import joblib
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

# Загружаем данные
catalog = load_catalog()
df, _ = clean(pd.read_csv("data/base/base_60.csv"), catalog)
train, test = temporal_split(df, 0.2)

# Загружаем сохранённую модель
model = joblib.load("models/model_v1.joblib")

y_true = target(test)
y_prob = model.predict_proba(
    test[["userId", "movieId", "timestamp"]]
)[:, 1]
y_pred = (y_prob >= 0.5).astype(int)

# Разделяем тестовые оценки по истории пользователя
known_users = set(train["userId"])
is_known = test["userId"].isin(known_users).to_numpy()

results = {}

for group_name, mask in [
    ("new_users", ~is_known),
    ("known_users", is_known),
]:
    y = y_true[mask]
    prob = y_prob[mask]
    pred = y_pred[mask]

    metrics = {
        "n": int(len(y)),
        "positive_rate": float(y.mean()),
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(
            precision_score(y, pred, zero_division=0)
        ),
        "recall": float(
            recall_score(y, pred, zero_division=0)
        ),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, prob)),
        "pr_auc": float(average_precision_score(y, prob)),
    }

    results[group_name] = metrics

# Сохраняем результаты для отчёта
out = Path("reports/pr4")
out.mkdir(parents=True, exist_ok=True)

(out / "cold_start_metrics.json").write_text(
    json.dumps(results, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

print(json.dumps(results, ensure_ascii=False, indent=2))
