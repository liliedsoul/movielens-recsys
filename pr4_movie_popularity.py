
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

# Загружаем данные
catalog = load_catalog()
df, _ = clean(pd.read_csv("data/base/base_60.csv"), catalog)
train, test = temporal_split(df, 0.2)

# Загружаем модель из ПР3
model = joblib.load("models/model_v1.joblib")

y_true = target(test)
y_prob = model.predict_proba(
    test[["userId", "movieId", "timestamp"]]
)[:, 1]
y_pred = (y_prob >= 0.5).astype(int)

# Количество оценок фильма только в обучающей выборке
movie_counts = train.groupby("movieId").size()
popularity = (
    test["movieId"]
    .map(movie_counts)
    .fillna(0)
    .astype(int)
    .to_numpy()
)

# Группы по числу оценок в истории обучения
groups = {
    "unseen_movies": popularity == 0,
    "rare_movies_1_9": (popularity >= 1) & (popularity < 10),
    "medium_movies_10_49": (popularity >= 10) & (popularity < 50),
    "popular_movies_50_plus": popularity >= 50,
}

results = {}

for group_name, mask in groups.items():
    y = y_true[mask]
    prob = y_prob[mask]
    pred = y_pred[mask]

    if len(y) == 0:
        results[group_name] = {"n": 0}
        continue

    results[group_name] = {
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
        "roc_auc": (
            float(roc_auc_score(y, prob))
            if len(np.unique(y)) == 2
            else None
        ),
        "pr_auc": float(average_precision_score(y, prob)),
    }

# Сохраняем результаты
out = Path("reports/pr4")
out.mkdir(parents=True, exist_ok=True)

(out / "movie_popularity_metrics.json").write_text(
    json.dumps(results, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

print(json.dumps(results, ensure_ascii=False, indent=2))
