
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
)

from src.features.pipeline import (
    clean,
    load_catalog,
    target,
    temporal_split,
)

# 1. Загружаем данные
catalog = load_catalog()
df, _ = clean(
    pd.read_csv("data/base/base_60.csv"),
    catalog,
)

# 2. Отделяем финальный тест
train, test = temporal_split(df, 0.2)

# 3. Делим только обучающую часть по времени
inner_train, validation = temporal_split(train, 0.2)

features = ["userId", "movieId", "timestamp"]

X_train = inner_train[features]
y_train = target(inner_train)

X_val = validation[features]
y_val = target(validation)

# 4. Создаём новую независимую копию модели
# с теми же параметрами, что у модели из ПР3
original_model = joblib.load("models/model_v1.joblib")
model = clone(original_model)

# Обучаем только на inner_train
model.fit(X_train, y_train)

# 5. Получаем вероятности на валидации
y_prob = model.predict_proba(X_val)[:, 1]

# 6. Сравниваем пороги
thresholds = np.round(np.arange(0.10, 0.91, 0.05), 2)

results = []

for threshold in thresholds:
    y_pred = (y_prob >= threshold).astype(int)

    results.append({
        "threshold": float(threshold),
        "precision": float(
            precision_score(y_val, y_pred, zero_division=0)
        ),
        "recall": float(
            recall_score(y_val, y_pred, zero_division=0)
        ),
        "f1": float(
            f1_score(y_val, y_pred, zero_division=0)
        ),
    })

metrics = pd.DataFrame(results)

# 7. Выбираем лучший порог по F1
best = metrics.loc[metrics["f1"].idxmax()]

output = {
    "n_inner_train": int(len(inner_train)),
    "n_validation": int(len(validation)),
    "n_final_test": int(len(test)),
    "selection_metric": "f1",
    "best_threshold": float(best["threshold"]),
    "best_validation_f1": float(best["f1"]),
    "threshold_metrics": results,
}

# 8. Сохраняем результаты
out = Path("reports/pr4")
out.mkdir(parents=True, exist_ok=True)

(out / "threshold_validation.json").write_text(
    json.dumps(output, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

metrics.to_csv(
    out / "threshold_validation.csv",
    index=False,
)

print("Обучающая подвыборка:", len(inner_train))
print("Валидационная выборка:", len(validation))
print("Финальный тест (не использовался):", len(test))

print("\nРезультаты подбора порога:")
print(metrics.round(4).to_string(index=False))

print("\nЛучший порог по F1:", round(best["threshold"], 2))
print("F1 на валидации:", round(best["f1"], 4))
print("\nРезультаты сохранены в reports/pr4/")
