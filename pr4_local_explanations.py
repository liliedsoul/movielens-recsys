
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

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
_, test = temporal_split(df, 0.2)

pipeline = joblib.load("models/model_v1.joblib")
X = test[["userId", "movieId", "timestamp"]].copy()

# Преобразуем признаки так же, как при предсказании
X_row = pipeline.named_steps["row"].transform(X)
X_history = pipeline.named_steps["history"].transform(X_row)
X_prepared = pipeline.named_steps["prep"].transform(X_history)

if hasattr(X_prepared, "toarray"):
    X_prepared = X_prepared.toarray()

X_prepared = np.asarray(X_prepared, dtype=float)

feature_names = list(
    pipeline.named_steps["prep"].get_feature_names_out()
)
classifier = pipeline.named_steps["model"]

probabilities = classifier.predict_proba(
    X_prepared
)[:, 1]
y_true = np.asarray(target(test))
y_pred = (probabilities >= 0.3).astype(int)

# Выбираем верное и ошибочное предсказания
tp_indices = np.where(
    (y_true == 1) & (y_pred == 1)
)[0]
fn_indices = np.where(
    (y_true == 1) & (y_pred == 0)
)[0]

examples = {
    "true_positive": int(
        tp_indices[np.argmax(probabilities[tp_indices])]
    ),
    "false_negative": int(
        fn_indices[np.argmin(probabilities[fn_indices])]
    ),
}

# Рассматриваем содержательные числовые признаки
numeric_features = [
    "year",
    "n_genres",
    "movie_age",
    "movie_pop_log",
    "movie_bayes_mean",
    "user_n_log",
    "user_bias",
    "user_genre_affinity",
]

feature_indices = {
    name: feature_names.index(name)
    for name in numeric_features
}

# Типичное значение = медиана преобразованного признака
reference_values = np.median(
    X_prepared,
    axis=0,
)

results = {}

for case_name, index in examples.items():
    original_row = X_prepared[index:index + 1].copy()
    original_probability = float(probabilities[index])

    contributions = []

    for feature, column_index in feature_indices.items():
        modified_row = original_row.copy()
        modified_row[0, column_index] = (
            reference_values[column_index]
        )

        modified_probability = float(
            classifier.predict_proba(modified_row)[0, 1]
        )

        contributions.append({
            "feature": feature,
            "original_value": float(
                original_row[0, column_index]
            ),
            "reference_value": float(
                reference_values[column_index]
            ),
            "probability_change": float(
                original_probability - modified_probability
            ),
        })

    contributions.sort(
        key=lambda item: abs(item["probability_change"]),
        reverse=True,
    )

    results[case_name] = {
        "userId": int(test.iloc[index]["userId"]),
        "movieId": int(test.iloc[index]["movieId"]),
        "rating": float(test.iloc[index]["rating"]),
        "true_class": int(y_true[index]),
        "predicted_class": int(y_pred[index]),
        "probability": original_probability,
        "contributions": contributions,
    }

out = Path("reports/pr4")
out.mkdir(parents=True, exist_ok=True)

(out / "local_explanations.json").write_text(
    json.dumps(results, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

for case_name, info in results.items():
    print(f"\nСлучай: {case_name}")
    print("Пользователь:", info["userId"])
    print("Фильм:", info["movieId"])
    print("Оценка:", info["rating"])
    print("Вероятность:", round(info["probability"], 4))
    print("Наиболее заметные изменения вероятности:")

    for item in info["contributions"][:5]:
        print(
            f"  {item['feature']}: "
            f"{item['probability_change']:+.4f}"
        )

print("\nРезультаты сохранены в reports/pr4/")
