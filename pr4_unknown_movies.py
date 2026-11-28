
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

from src.features.pipeline import (
    clean,
    load_catalog,
    target,
    temporal_split,
)

# Загружаем данные
catalog = load_catalog()
df, _ = clean(
    pd.read_csv("data/base/base_60.csv"),
    catalog,
)
train, test = temporal_split(df, 0.2)

model = joblib.load("models/model_v1.joblib")

features = ["userId", "movieId", "timestamp"]
X = test[features].copy()
y_true = np.asarray(target(test))

# Исходные предсказания
original_prob = model.predict_proba(X)[:, 1]

# Определяем фильмы, которые отсутствовали в обучении
known_movie_ids = set(train["movieId"])
unseen_mask = ~X["movieId"].isin(known_movie_ids).to_numpy()

# Создаём искусственный ID, отсутствующий в каталоге
unknown_movie_id = int(
    max(
        X["movieId"].max(),
        train["movieId"].max(),
        catalog["movieId"].max(),
    )
) + 1000000

# Заменяем movieId во всей тестовой выборке
X_changed = X.copy()
X_changed["movieId"] = unknown_movie_id

# Проверяем, может ли модель обработать неизвестный ID
output = {
    "n_test": int(len(X)),
    "unknown_movie_id": unknown_movie_id,
    "original_unseen_movies_count": int(unseen_mask.sum()),
    "scenario": "all_movie_ids_replaced_with_unknown",
}

try:
    changed_prob = model.predict_proba(X_changed)[:, 1]

    threshold = 0.3
    original_pred = original_prob >= threshold
    changed_pred = changed_prob >= threshold

    output.update({
        "status": "success",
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
        "mean_original_probability": float(
            np.mean(original_prob)
        ),
        "mean_changed_probability": float(
            np.mean(changed_prob)
        ),
        "original_f1": float(
            f1_score(y_true, original_pred)
        ),
        "changed_f1": float(
            f1_score(y_true, changed_pred)
        ),
        "original_roc_auc": float(
            roc_auc_score(y_true, original_prob)
        ),
        "changed_roc_auc": float(
            roc_auc_score(y_true, changed_prob)
        ),
    })

except (ValueError, KeyError, TypeError) as error:
    output.update({
        "status": "error",
        "error_type": type(error).__name__,
        "error_message": str(error),
    })

# Сохраняем результаты
out = Path("reports/pr4")
out.mkdir(parents=True, exist_ok=True)

(out / "unknown_movies_metrics.json").write_text(
    json.dumps(output, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

print(json.dumps(output, ensure_ascii=False, indent=2))
