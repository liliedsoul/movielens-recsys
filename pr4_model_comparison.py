
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from src.features.pipeline import (
    clean,
    load_catalog,
    target,
    temporal_split,
)

OUT = Path("reports/pr4")
OUT.mkdir(parents=True, exist_ok=True)

FEATURES = ["userId", "movieId", "timestamp"]

# Загружаем данные
catalog = load_catalog()
df, _ = clean(
    pd.read_csv("data/base/base_60.csv"),
    catalog,
)
train, test = temporal_split(df, 0.2)

X_train = train[FEATURES].copy()
y_train = np.asarray(target(train))

X_test = test[FEATURES].copy()
y_test = np.asarray(target(test))

# Модель 1: итоговая логистическая регрессия из ПР3
logreg = joblib.load("models/model_v1.joblib")
prob_logreg = logreg.predict_proba(X_test)[:, 1]

# Модель 2: лучший градиентный бустинг из ПР3
# Используем тот же пайплайн подготовки признаков
hgb = clone(logreg)

hgb.set_params(
    model=HistGradientBoostingClassifier(
        learning_rate=0.03,
        max_depth=3,
        max_iter=300,
        min_samples_leaf=20,
        random_state=42,
    )
)

hgb.fit(X_train, y_train)
prob_hgb = hgb.predict_proba(X_test)[:, 1]

# Метрики обеих моделей
auc_logreg = roc_auc_score(y_test, prob_logreg)
auc_hgb = roc_auc_score(y_test, prob_hgb)

ap_logreg = average_precision_score(y_test, prob_logreg)
ap_hgb = average_precision_score(y_test, prob_hgb)

# Парный бутстреп:
# одни и те же индексы для обеих моделей
rng = np.random.default_rng(42)
n_bootstrap = 1000
differences = []

for _ in range(n_bootstrap):
    indices = rng.integers(
        0,
        len(y_test),
        size=len(y_test),
    )

    y_sample = y_test[indices]

    if len(np.unique(y_sample)) < 2:
        continue

    auc_1 = roc_auc_score(
        y_sample,
        prob_logreg[indices],
    )
    auc_2 = roc_auc_score(
        y_sample,
        prob_hgb[indices],
    )

    differences.append(auc_1 - auc_2)

differences = np.asarray(differences)

ci_lower, ci_upper = np.percentile(
    differences, [2.5, 97.5]
)

# Нуль вне доверительного интервала:
# статистически значимое различие по этому критерию
significant = bool(
    ci_lower > 0 or ci_upper < 0
)

results = {
    "n_test": int(len(y_test)),
    "n_bootstrap": int(len(differences)),
    "models": {
        "logistic_regression": {
            "roc_auc": float(auc_logreg),
            "pr_auc": float(ap_logreg),
            "params": {"C": 0.1},
        },
        "gradient_boosting": {
            "roc_auc": float(auc_hgb),
            "pr_auc": float(ap_hgb),
            "params": {
                "learning_rate": 0.03,
                "max_depth": 3,
                "max_iter": 300,
                "min_samples_leaf": 20,
            },
        },
    },
    "roc_auc_difference": float(
        auc_logreg - auc_hgb
    ),
    "difference_ci95": [
        float(ci_lower),
        float(ci_upper),
    ],
    "statistically_significant": significant,
}

# Сохраняем результаты
(OUT / "model_comparison.json").write_text(
    json.dumps(results, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

print("Сравнение моделей на тестовой выборке")
print("------------------------------------")
print(f"Логистическая регрессия: ROC-AUC = {auc_logreg:.4f}")
print(f"Градиентный бустинг:     ROC-AUC = {auc_hgb:.4f}")
print(f"Разность ROC-AUC:        {auc_logreg - auc_hgb:+.4f}")
print(
    f"95% доверительный интервал: "
    f"[{ci_lower:.4f}; {ci_upper:.4f}]"
)
print("Статистически значимо:", significant)
print("\nРезультаты сохранены в reports/pr4/model_comparison.json")
