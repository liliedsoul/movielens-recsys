
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

# Загружаем сохранённые предсказания на тестовой выборке
data = pd.read_csv("reports/pr4/test_predictions.csv")

y_true = data["y_true"]
y_prob = data["probability"]

results = {}

# Сравниваем исходный и выбранный на валидации пороги
for threshold in [0.5, 0.3]:
    y_pred = (y_prob >= threshold).astype(int)

    results[str(threshold)] = {
        "precision": float(precision_score(y_true, y_pred)),
        "recall": float(recall_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "confusion_matrix": confusion_matrix(
            y_true, y_pred
        ).tolist(),
    }

# Сохраняем результаты в JSON
output_path = Path("reports/pr4/threshold_test_metrics.json")
output_path.parent.mkdir(parents=True, exist_ok=True)

output_path.write_text(
    json.dumps(results, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

print("Файл успешно создан:", output_path)
print(json.dumps(results, ensure_ascii=False, indent=2))

