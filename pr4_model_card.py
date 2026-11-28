
import json
from datetime import date
from pathlib import Path

OUT = Path("reports/pr4")


def read_json(filename):
    return json.loads(
        (OUT / filename).read_text(encoding="utf-8")
    )


bootstrap = read_json("bootstrap_metrics.json")
thresholds = read_json("threshold_test_metrics.json")
validation = read_json("threshold_validation.json")
batches = read_json("batch_evaluation.json")
importance = read_json("feature_importance.json")
cold_start = read_json("cold_start_metrics.json")
popularity = read_json("movie_popularity_metrics.json")

model_metadata = json.loads(
    Path("models/model_v1.json").read_text(
        encoding="utf-8"
    )
)

best_threshold = validation["best_threshold"]
selected = thresholds[str(best_threshold)]

model_card = {
    "title": "Паспорт рекомендательной модели MovieLens",
    "model_file": "models/model_v1.joblib",
    "metadata": model_metadata,
    "purpose": (
        "Прогнозирование вероятности положительной "
        "оценки фильма пользователем"
    ),
    "target": "rating >= 4.0",
    "data": {
        "dataset": "MovieLens",
        "base_file": "data/base/base_60.csv",
        "test_size": bootstrap["n_test"],
        "incoming_batches": [
            item["batch"] for item in batches
        ],
    },
    "evaluation": {
        "roc_auc": bootstrap["roc_auc"],
        "roc_auc_ci95": bootstrap["roc_auc_ci95"],
        "pr_auc": bootstrap["pr_auc"],
        "pr_auc_ci95": bootstrap["pr_auc_ci95"],
        "selected_threshold": best_threshold,
        "precision": selected["precision"],
        "recall": selected["recall"],
        "f1": selected["f1"],
        "accuracy": selected["accuracy"],
    },
    "feature_importance": importance,
    "cold_start_results": cold_start,
    "movie_popularity_results": popularity,
    "batch_results": batches,
    "monitoring": {
        "psi_warning": 0.1,
        "psi_critical": 0.25,
        "note": (
            "Пороги PSI использованы как ориентиры "
            "мониторинга; критерии приемки модели "
            "должны быть зафиксированы отдельно."
        ),
    },
    "limitations": [
        "Низкая полнота для ранее неизвестных фильмов",
        "Неравномерное качество для разных пользователей",
        "Снижение ROC-AUC на последовательных порциях",
        "Возможный дрейф распределений исторических признаков",
        "Оценка выполнена по наблюдаемым рейтингам, "
        "а не по результатам реальной выдачи рекомендаций",
    ],
    "decision": (
        "Использовать с ограничениями; рекомендовать "
        "мониторинг и последующую доработку модели"
    ),
}

# Машиночитаемый паспорт
(OUT / "model_card.json").write_text(
    json.dumps(model_card, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

# Текстовый паспорт
lines = [
    "# Паспорт модели MovieLens",
    "",
    "## Назначение",
    model_card["purpose"],
    "",
    "## Модель",
    f"Файл: {model_card['model_file']}",
    f"Целевая переменная: {model_card['target']}",
    "",
    "## Качество на тестовой выборке",
    f"ROC-AUC: {bootstrap['roc_auc']:.4f}",
    f"95% ДИ ROC-AUC: {bootstrap['roc_auc_ci95']}",
    f"PR-AUC: {bootstrap['pr_auc']:.4f}",
    f"95% ДИ PR-AUC: {bootstrap['pr_auc_ci95']}",
    f"Порог классификации: {best_threshold}",
    f"Precision: {selected['precision']:.4f}",
    f"Recall: {selected['recall']:.4f}",
    f"F1: {selected['f1']:.4f}",
    "",
    "## Качество на новых порциях",
]

for batch in batches:
    lines.append(
        f"{batch['batch']}: "
        f"ROC-AUC={batch['roc_auc']:.4f}, "
        f"F1={batch['f1']:.4f}"
    )

lines.extend([
    "",
    "## Известные ограничения",
])

for limitation in model_card["limitations"]:
    lines.append(f"- {limitation}")

lines.extend([
    "",
    "## Решение",
    model_card["decision"],
    "",
    "## Мониторинг",
    "PSI > 0,10: предупреждение.",
    "PSI > 0,25: существенный дрейф, требуется анализ.",
])

(OUT / "model_card.md").write_text(
    "\n".join(lines),
    encoding="utf-8",
)

print("Паспорт модели создан:")
print("reports/pr4/model_card.json")
print("reports/pr4/model_card.md")
print("\nРешение:", model_card["decision"])
