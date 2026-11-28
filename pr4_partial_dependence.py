
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import expit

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

pipeline = joblib.load("models/model_v1.joblib")

X = test[["userId", "movieId", "timestamp"]].copy()

# Применяем преобразования до классификатора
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

# Выбираем три содержательных признака
selected_features = [
    "movie_bayes_mean",
    "movie_pop_log",
    "user_bias",
]

out = Path("reports/pr4")
out.mkdir(parents=True, exist_ok=True)

results = {}

for feature in selected_features:
    feature_index = feature_names.index(feature)

    # Используем диапазон 5–95% наблюдаемых значений
    values = X_prepared[:, feature_index]

    grid = np.linspace(
        np.percentile(values, 5),
        np.percentile(values, 95),
        30,
    )

    mean_probabilities = []

    for value in grid:
        X_changed = X_prepared.copy()
        X_changed[:, feature_index] = value

        probability = classifier.predict_proba(
            X_changed
        )[:, 1]

        mean_probabilities.append(
            float(np.mean(probability))
        )

    results[feature] = {
        "grid": grid.tolist(),
        "mean_probability": mean_probabilities,
    }

    # Строим отдельный график
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(
        grid,
        mean_probabilities,
        linewidth=2,
    )

    ax.set_xlabel(
        f"{feature} (шкала после предобработки)"
    )
    ax.set_ylabel(
        "Средняя предсказанная вероятность"
    )
    ax.set_title(
        f"Частичная зависимость: {feature}"
    )
    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        out / f"pdp_{feature}.png",
        dpi=300,
    )

    plt.close(fig)

# Сохраняем числовые результаты
(out / "partial_dependence.json").write_text(
    json.dumps(results, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

print("Графики частичной зависимости построены:")
for feature in selected_features:
    values = results[feature]["mean_probability"]
    print(
        f"{feature}: "
        f"от {min(values):.4f} "
        f"до {max(values):.4f}"
    )

print("\nРезультаты сохранены в reports/pr4/")
