
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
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

OUT = Path("reports/pr4")
OUT.mkdir(parents=True, exist_ok=True)

FEATURES = ["userId", "movieId", "timestamp"]
PSI_FEATURES = [
    "movie_pop_log",
    "movie_bayes_mean",
    "user_bias",
]
THRESHOLD = 0.3

catalog = load_catalog()
model = joblib.load("models/model_v1.joblib")


def historical_features(data):
    """Получаем признаки из сохранённого пайплайна."""
    x = data[FEATURES].copy()
    x = model.named_steps["row"].transform(x)
    return model.named_steps["history"].transform(x)


def calculate_psi(reference, current, bins=10):
    """PSI по интервалам исходного распределения."""
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)

    reference = reference[np.isfinite(reference)]
    current = current[np.isfinite(current)]

    if len(reference) == 0 or len(current) == 0:
        return None

    edges = np.unique(
        np.quantile(reference, np.linspace(0, 1, bins + 1))
    )

    if len(edges) < 2:
        return 0.0 if np.all(current == reference[0]) else None

    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(reference, bins=edges)
    cur_counts, _ = np.histogram(current, bins=edges)

    # Сглаживание нулевых долей
    eps = 1e-6
    ref_share = np.maximum(ref_counts / len(reference), eps)
    cur_share = np.maximum(cur_counts / len(current), eps)

    return float(
        np.sum(
            (cur_share - ref_share)
            * np.log(cur_share / ref_share)
        )
    )


def evaluate(data):
    y = np.asarray(target(data))
    probabilities = model.predict_proba(data[FEATURES])[:, 1]
    predictions = (probabilities >= THRESHOLD).astype(int)

    return {
        "n": int(len(data)),
        "positive_rate": float(np.mean(y)),
        "mean_probability": float(np.mean(probabilities)),
        "roc_auc": (
            float(roc_auc_score(y, probabilities))
            if len(np.unique(y)) == 2
            else None
        ),
        "pr_auc": float(
            average_precision_score(y, probabilities)
        ),
        "precision": float(
            precision_score(y, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(y, predictions, zero_division=0)
        ),
        "f1": float(f1_score(y, predictions, zero_division=0)),
        "accuracy": float(accuracy_score(y, predictions)),
    }


# Исторический контрольный период:
# отложенная тестовая часть исходного набора.
base = pd.read_csv("data/base/base_60.csv")
base, _ = clean(base, catalog)
_, reference = temporal_split(base, 0.2)

reference_features = historical_features(reference)

results = []

for path in sorted(Path("data/incoming").glob("batch_*.csv")):
    batch = pd.read_csv(path)
    batch, _ = clean(batch, catalog)

    if batch.empty:
        raise ValueError(f"Пустая порция: {path.name}")

    metrics = evaluate(batch)
    batch_features = historical_features(batch)

    for feature in PSI_FEATURES:
        metrics[f"psi_{feature}"] = calculate_psi(
            reference_features[feature],
            batch_features[feature],
        )

    metrics["batch"] = path.stem
    results.append(metrics)

    print(
        f"{path.stem}: "
        f"n={metrics['n']}, "
        f"ROC-AUC={metrics['roc_auc']:.4f}, "
        f"F1={metrics['f1']:.4f}"
    )

if len(results) != 4:
    raise ValueError(
        f"Ожидалось 4 порции, найдено {len(results)}"
    )

table = pd.DataFrame(results)

# Таблица для отчёта
table.to_csv(
    OUT / "batch_evaluation.csv",
    index=False,
    encoding="utf-8-sig",
)

(OUT / "batch_evaluation.json").write_text(
    json.dumps(results, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

# График качества модели
fig, ax = plt.subplots(figsize=(9, 5))

ax.plot(
    table["batch"], table["roc_auc"],
    marker="o", label="ROC-AUC",
)
ax.plot(
    table["batch"], table["f1"],
    marker="s", label="F1 (порог 0,3)",
)
ax.plot(
    table["batch"], table["recall"],
    marker="^", label="Recall",
)

ax.set_xlabel("Порция данных")
ax.set_ylabel("Значение метрики")
ax.set_title("Качество модели на новых порциях")
ax.set_ylim(0, 1)
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "batch_quality.png", dpi=300)
plt.close(fig)

# График изменения распределений
fig, ax = plt.subplots(figsize=(9, 5))

for feature in PSI_FEATURES:
    ax.plot(
        table["batch"],
        table[f"psi_{feature}"],
        marker="o",
        label=feature,
    )

ax.axhline(
    0.1, linestyle="--", color="gray",
    label="PSI = 0,10",
)
ax.axhline(
    0.25, linestyle="--", color="red",
    label="PSI = 0,25",
)

ax.set_xlabel("Порция данных")
ax.set_ylabel("PSI")
ax.set_title("Изменение распределений признаков")
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "batch_psi.png", dpi=300)
plt.close(fig)

print("\nИтоговая таблица:")
columns = [
    "batch", "n", "positive_rate",
    "mean_probability", "roc_auc",
    "pr_auc", "precision", "recall", "f1",
    "psi_movie_pop_log",
    "psi_movie_bayes_mean",
    "psi_user_bias",
]
print(table[columns].round(4).to_string(index=False))

print("\nРезультаты сохранены в reports/pr4/")
