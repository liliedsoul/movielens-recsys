
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.features.pipeline import load_catalog

REQUIRED_COLUMNS = [
    "userId",
    "movieId",
    "rating",
    "timestamp",
]

INPUT_DIR = Path("data/incoming")
OUTPUT_DIR = Path("reports/pr4")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

catalog = load_catalog()
valid_movie_ids = set(
    pd.to_numeric(catalog["movieId"], errors="coerce")
    .dropna()
    .astype(int)
)


def check_quality(df):
    """Проверка требований к качеству входных данных."""

    checks = {}

    # Q1. Обязательные столбцы
    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    checks["Q1_required_columns"] = {
        "violations": len(missing_columns),
        "blocking": True,
        "details": missing_columns,
    }

    # При отсутствии столбцов остальные проверки
    # не могут быть выполнены корректно
    if missing_columns:
        return {
            "ok": False,
            "rows": len(df),
            "checks": checks,
        }

    # Q2. Пропущенные обязательные значения
    null_count = int(
        df[REQUIRED_COLUMNS].isna().sum().sum()
    )

    checks["Q2_no_missing_values"] = {
        "violations": null_count,
        "blocking": True,
    }

    # Q3. Корректность рейтинга MovieLens
    ratings = pd.to_numeric(
        df["rating"], errors="coerce"
    )

    valid_ratings = (
        ratings.between(0.5, 5.0)
        & np.isclose(ratings * 2, np.round(ratings * 2))
    )

    checks["Q3_valid_rating"] = {
        "violations": int((~valid_ratings).sum()),
        "blocking": True,
    }

    # Q4. Повторные оценки пары пользователь-фильм
    duplicates = int(
        df.duplicated(
            subset=["userId", "movieId"]
        ).sum()
    )

    checks["Q4_duplicate_user_movie"] = {
        "violations": duplicates,
        "blocking": False,
    }

    # Q5. Идентификаторы фильмов из каталога
    movie_ids = pd.to_numeric(
        df["movieId"], errors="coerce"
    )

    invalid_movies = ~movie_ids.isin(valid_movie_ids)

    checks["Q5_movie_in_catalog"] = {
        "violations": int(invalid_movies.sum()),
        "blocking": True,
    }

    # Q6. Корректность временной метки
    timestamps = pd.to_numeric(
        df["timestamp"], errors="coerce"
    )

    invalid_timestamps = (
        ~np.isfinite(timestamps)
        | (timestamps <= 0)
    )

    checks["Q6_valid_timestamp"] = {
        "violations": int(invalid_timestamps.sum()),
        "blocking": True,
    }

    # Q7. Положительные целочисленные ID
    users = pd.to_numeric(
        df["userId"], errors="coerce"
    )

    valid_users = (
        np.isfinite(users)
        & (users > 0)
        & (users == np.floor(users))
    )

    valid_movies = (
        np.isfinite(movie_ids)
        & (movie_ids > 0)
        & (movie_ids == np.floor(movie_ids))
    )

    checks["Q7_valid_identifiers"] = {
        "violations": int(
            (~valid_users | ~valid_movies).sum()
        ),
        "blocking": True,
    }

    ok = not any(
        item["blocking"] and item["violations"] > 0
        for item in checks.values()
    )

    return {
        "ok": bool(ok),
        "rows": int(len(df)),
        "checks": checks,
    }


# Проверяем все реальные порции
results = {}

for path in sorted(INPUT_DIR.glob("batch_*.csv")):
    df = pd.read_csv(path)

    report = check_quality(df)
    results[path.name] = report

    print(f"\n{path.name}:")
    print("Строк:", report["rows"])
    print("Допущена к обработке:", report["ok"])

    for name, info in report["checks"].items():
        print(f"  {name}: {info['violations']}")


# Создаём искусственно испорченную копию
batch_files = sorted(INPUT_DIR.glob("batch_*.csv"))

if not batch_files:
    raise FileNotFoundError(
        "В data/incoming не найдены batch_*.csv"
    )

corrupted = pd.read_csv(batch_files[0]).head(100).copy()

corrupted.loc[corrupted.index[0], "userId"] = np.nan
corrupted.loc[corrupted.index[1], "rating"] = 8.0
corrupted.loc[corrupted.index[2], "movieId"] = -999
corrupted.loc[corrupted.index[3], "timestamp"] = -1

# Дублируем одну пару пользователь-фильм
corrupted.loc[
    corrupted.index[5],
    ["userId", "movieId"],
] = corrupted.loc[
    corrupted.index[4],
    ["userId", "movieId"],
].to_numpy()

corrupted_path = OUTPUT_DIR / "corrupted_batch.csv"

corrupted.to_csv(
    corrupted_path,
    index=False,
)

corrupted_report = check_quality(corrupted)
results["corrupted_batch.csv"] = corrupted_report

print("\nИСПОРЧЕННАЯ ПОРЦИЯ:")
print("Допущена к обработке:", corrupted_report["ok"])

for name, info in corrupted_report["checks"].items():
    print(f"  {name}: {info['violations']}")

# Сохраняем отчёт о качестве
report_path = OUTPUT_DIR / "data_quality.json"

report_path.write_text(
    json.dumps(results, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

print("\nРезультаты сохранены:", report_path)
