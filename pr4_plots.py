
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
)

from src.features.pipeline import (
    clean,
    load_catalog,
    target,
    temporal_split,
)

# Загружаем данные и выделяем отложенную выборку
catalog = load_catalog()
df, _ = clean(pd.read_csv("data/base/base_60.csv"), catalog)
_, test = temporal_split(df, 0.2)

# Загружаем обученную модель из ПР3
model = joblib.load("models/model_v1.joblib")

y_true = target(test)
y_prob = model.predict_proba(
    test[["userId", "movieId", "timestamp"]]
)[:, 1]
y_pred = (y_prob >= 0.5).astype(int)

# Папка для результатов ПР4
out = Path("reports/pr4")
out.mkdir(parents=True, exist_ok=True)

# 1. ROC-кривая
fig, ax = plt.subplots(figsize=(7, 5))
RocCurveDisplay.from_predictions(y_true, y_prob, ax=ax)
ax.plot([0, 1], [0, 1], "k--", label="Random classifier")
ax.set_title("ROC curve — test set")
ax.legend()
fig.tight_layout()
fig.savefig(out / "roc_curve.png", dpi=300)
plt.close(fig)

# 2. Precision-Recall-кривая
fig, ax = plt.subplots(figsize=(7, 5))
PrecisionRecallDisplay.from_predictions(y_true, y_prob, ax=ax)
ax.axhline(
    y_true.mean(),
    linestyle="--",
    color="gray",
    label="Positive class prevalence",
)
ax.set_title("Precision-Recall curve — test set")
ax.legend()
fig.tight_layout()
fig.savefig(out / "pr_curve.png", dpi=300)
plt.close(fig)

# 3. Матрица ошибок
fig, ax = plt.subplots(figsize=(7, 5))
ConfusionMatrixDisplay.from_predictions(
    y_true,
    y_pred,
    display_labels=["Not relevant", "Relevant"],
    cmap="Blues",
    ax=ax,
)
ax.set_title("Confusion matrix — threshold 0.5")
fig.tight_layout()
fig.savefig(out / "confusion_matrix.png", dpi=300)
plt.close(fig)

print("Графики сохранены в reports/pr4/")
