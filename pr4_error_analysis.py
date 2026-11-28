
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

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

# Получаем предсказания сохранённой модели
model = joblib.load("models/model_v1.joblib")
y_true = target(test)
y_prob = model.predict_proba(
    test[["userId", "movieId", "timestamp"]]
)[:, 1]
y_pred = (y_prob >= 0.5).astype(int)

# Формируем таблицу предсказаний
results = test[
    ["userId", "movieId", "rating", "timestamp"]
].copy()

results["y_true"] = y_true
results["probability"] = y_prob
results["y_pred"] = y_pred

results["error_type"] = np.select(
    [
        (y_true == 1) & (y_pred == 1),
        (y_true == 0) & (y_pred == 0),
        (y_true == 0) & (y_pred == 1),
        (y_true == 1) & (y_pred == 0),
    ],
    ["TP", "TN", "FP", "FN"],
    default="unknown",
)

# Отмечаем новых пользователей и фильмы
results["new_user"] = ~results["userId"].isin(
    train["userId"]
)
results["new_movie"] = ~results["movieId"].isin(
    train["movieId"]
)

out = Path("reports/pr4")
out.mkdir(parents=True, exist_ok=True)

# Сохраняем полную таблицу
results.to_csv(
    out / "test_predictions.csv",
    index=False,
    encoding="utf-8-sig",
)

# Самые уверенные ошибочные прогнозы
false_positive = (
    results[results["error_type"] == "FP"]
    .sort_values("probability", ascending=False)
    .head(10)
)

false_negative = (
    results[results["error_type"] == "FN"]
    .sort_values("probability", ascending=True)
    .head(10)
)

false_positive.to_csv(
    out / "top_false_positives.csv",
    index=False,
    encoding="utf-8-sig",
)

false_negative.to_csv(
    out / "top_false_negatives.csv",
    index=False,
    encoding="utf-8-sig",
)

print("Матрица ошибок:")
print(confusion_matrix(y_true, y_pred))

print("\nКоличество ошибок по типам:")
print(results["error_type"].value_counts())

print("\n10 наиболее уверенных ложноположительных прогнозов:")
print(
    false_positive[
        ["userId", "movieId", "rating", "probability"]
    ].to_string(index=False)
)

print("\n10 наиболее уверенных ложноотрицательных прогнозов:")
print(
    false_negative[
        ["userId", "movieId", "rating", "probability"]
    ].to_string(index=False)
)

print("\nРезультаты сохранены в reports/pr4/")
