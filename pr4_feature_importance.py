
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance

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
_, test = temporal_split(df, 0.2)

# 2. Загружаем итоговую модель из ПР3
model = joblib.load("models/model_v1.joblib")

features = ["userId", "movieId", "timestamp"]
X_test = test[features].copy()
y_test = target(test)

# 3. Рассчитываем перестановочную важность
# ROC-AUC используется как метрика оценки
result = permutation_importance(
    model,
    X_test,
    y_test,
    scoring="roc_auc",
    n_repeats=10,
    random_state=42,
    n_jobs=1,
)

importance = pd.DataFrame({
    "feature": features,
    "importance_mean": result.importances_mean,
    "importance_std": result.importances_std,
})

importance = importance.sort_values(
    "importance_mean",
    ascending=False,
)

# 4. Сохраняем числовые результаты
out = Path("reports/pr4")
out.mkdir(parents=True, exist_ok=True)

importance.to_csv(
    out / "feature_importance.csv",
    index=False,
)

(out / "feature_importance.json").write_text(
    json.dumps(
        importance.to_dict(orient="records"),
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)

# 5. Строим график
fig, ax = plt.subplots(figsize=(8, 5))

ax.barh(
    importance["feature"],
    importance["importance_mean"],
    xerr=importance["importance_std"],
    capsize=4,
)

ax.invert_yaxis()
ax.set_xlabel("Снижение ROC-AUC при перемешивании")
ax.set_ylabel("Входной признак")
ax.set_title("Перестановочная важность признаков")

fig.tight_layout()
fig.savefig(
    out / "feature_importance.png",
    dpi=300,
)
plt.close(fig)

# 6. Выводим результаты
print("Перестановочная важность признаков:")
print(importance.round(5).to_string(index=False))
print("\nРезультаты сохранены в reports/pr4/")
