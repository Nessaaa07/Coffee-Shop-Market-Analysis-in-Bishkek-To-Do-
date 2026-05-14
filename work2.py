"""
L Pipeline: Обучение моделей на данных о кофейнях
Целевая переменная: высокий рейтинг (rating >= 4.5)
Модели: Логистическая регрессия (Lasso/L1), Lasso (как классификатор), Дерево решений
"""

import json
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
import warnings
warnings.filterwarnings("ignore")

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import (
    cross_val_score, StratifiedKFold, learning_curve, train_test_split
)
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    classification_report, confusion_matrix
)
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

# ─────────────────────────────────────────────
# 1. ЗАГРУЗКА И ПАРСИНГ ДАННЫХ
# ─────────────────────────────────────────────

def load_data(path: str) -> pd.DataFrame:
    with open(path, "r", encoding="utf-8") as f:
        records = json.load(f)
    return pd.DataFrame(records)


# ─────────────────────────────────────────────
# 2. FEATURE ENGINEERING
# ─────────────────────────────────────────────

def parse_hours(hours_text: str) -> dict:
    """Извлекает признаки из текста часов работы."""
    if not isinstance(hours_text, str):
        return {"works_weekends": 0, "open_early": 0, "open_late": 0, "hours_filled": 0}

    works_weekends = int(
        bool(re.search(r"(суббота|воскресенье):\s*\d", hours_text))
    )
    open_early = int(bool(re.search(r"0[5-7]:\d{2}", hours_text)))
    open_late  = int(bool(re.search(r"(22|23|00):\d{2}", hours_text)))
    return {
        "works_weekends": works_weekends,
        "open_early": open_early,
        "open_late": open_late,
        "hours_filled": 1,
    }


def count_review_sentiment(review_texts: str) -> dict:
    """Простой подсчёт позитивных/негативных слов и средней оценки в отзывах."""
    if not isinstance(review_texts, str):
        return {"avg_review_stars": 0, "review_count_text": 0, "positive_words": 0}

    stars = re.findall(r"(\d)★", review_texts)
    avg_stars = np.mean([int(s) for s in stars]) if stars else 0

    positive = ["вкусный", "отлично", "уютно", "хороший", "рекомендую",
                "отличный", "вежливый", "хорошее", "нравится", "люблю"]
    positive_count = sum(review_texts.lower().count(w) for w in positive)

    return {
        "avg_review_stars": avg_stars,
        "review_count_text": len(stars),
        "positive_words": positive_count,
    }


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    # Часы работы
    hours_features = df["hours_text"].apply(parse_hours).apply(pd.Series)

    # Анализ отзывов
    review_features = df["review_texts"].apply(count_review_sentiment).apply(pd.Series)

    # Булевы признаки → int
    bool_cols = [
        "serves_breakfast", "serves_brunch", "serves_lunch",
        "serves_dinner", "serves_beer", "serves_wine",
        "takeout", "delivery", "dine_in", "reservable", "wheelchair",
    ]
    for col in bool_cols:
        df[col] = df[col].map({True: 1, False: 0, None: 0, np.nan: 0})

    # Тип заведения (количество тегов)
    df["types_count"] = df["types"].apply(
        lambda x: len(x.split("|")) if isinstance(x, str) else 0
    )

    # Наличие контактов
    df["has_phone"]   = df["phone"].notna().astype(int)
    df["has_website"] = df["website"].notna().astype(int)

    # Статус
    df["is_operational"] = (df["business_status"] == "OPERATIONAL").astype(int)

    # price_level (заполнить медианой)
    df["price_level"] = pd.to_numeric(df["price_level"], errors="coerce")

    feature_cols = bool_cols + [
        "reviews_count", "types_count",
        "has_phone", "has_website", "is_operational", "price_level",
    ]

    X = pd.concat([
        df[feature_cols].reset_index(drop=True),
        hours_features.reset_index(drop=True),
        review_features.reset_index(drop=True),
    ], axis=1)

    return X


def build_target(df: pd.DataFrame, threshold: float = 4.5) -> pd.Series:
    """Бинарная целевая переменная: 1 = высокий рейтинг (>= threshold)."""
    return (df["rating"] >= threshold).astype(int)


# ─────────────────────────────────────────────
# 3. МОДЕЛИ
# ─────────────────────────────────────────────

def make_pipelines():
    imputer = SimpleImputer(strategy="median")
    scaler  = StandardScaler()

    models = {
        "Linear Regression\n(Logistic, L2)": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler",  StandardScaler()),
            ("clf",     LogisticRegression(penalty="l2", C=1.0,
                                           max_iter=1000, random_state=42)),
        ]),
        "Lasso\n(Logistic, L1)": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler",  StandardScaler()),
            ("clf",     LogisticRegression(penalty="l1", C=1.0,
                                           solver="liblinear", max_iter=1000,
                                           random_state=42)),
        ]),
        "Decision Tree": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf",     DecisionTreeClassifier(max_depth=5, random_state=42)),
        ]),
    }
    return models


# ─────────────────────────────────────────────
# 4. ОБУЧЕНИЕ И ОЦЕНКА
# ─────────────────────────────────────────────

def evaluate_models(X, y, models, cv=5):
    cv_strategy = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
    results = {}

    for name, pipe in models.items():
        acc  = cross_val_score(pipe, X, y, cv=cv_strategy, scoring="accuracy")
        prec = cross_val_score(pipe, X, y, cv=cv_strategy, scoring="precision")
        rec  = cross_val_score(pipe, X, y, cv=cv_strategy, scoring="recall")

        results[name] = {
            "accuracy_mean":  acc.mean(),  "accuracy_std":  acc.std(),
            "precision_mean": prec.mean(), "precision_std": prec.std(),
            "recall_mean":    rec.mean(),  "recall_std":    rec.std(),
        }
        print(f"\n{'─'*50}")
        print(f"  {name.replace(chr(10),' ')}")
        print(f"  Accuracy : {acc.mean():.3f} ± {acc.std():.3f}")
        print(f"  Precision: {prec.mean():.3f} ± {prec.std():.3f}")
        print(f"  Recall   : {rec.mean():.3f} ± {rec.std():.3f}")

    return results


# ─────────────────────────────────────────────
# 5. ВИЗУАЛИЗАЦИЯ
# ─────────────────────────────────────────────

PALETTE = {
    "bg":     "#0f1117",
    "card":   "#1a1d27",
    "grid":   "#2a2d3a",
    "accent": ["#7c6af7", "#f76a8c", "#6af7c8"],
    "text":   "#e8e8f0",
    "muted":  "#8888aa",
}

def apply_style():
    plt.rcParams.update({
        "figure.facecolor":  PALETTE["bg"],
        "axes.facecolor":    PALETTE["card"],
        "axes.edgecolor":    PALETTE["grid"],
        "axes.labelcolor":   PALETTE["text"],
        "axes.titlecolor":   PALETTE["text"],
        "xtick.color":       PALETTE["muted"],
        "ytick.color":       PALETTE["muted"],
        "text.color":        PALETTE["text"],
        "grid.color":        PALETTE["grid"],
        "grid.linestyle":    "--",
        "grid.alpha":        0.5,
        "font.family":       "DejaVu Sans",
        "figure.dpi":        130,
    })

# ── 5a. Метрики ──────────────────────────────

def plot_metrics(results: dict, save_path="metrics_comparison.png"):
    apply_style()
    short_names = [n.replace("\n", " ") for n in results.keys()]
    metrics = ["accuracy", "precision", "recall"]
    colors  = PALETTE["accent"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Model Metrics Comparison (Cross-Validation)",
                 fontsize=16, fontweight="bold", color=PALETTE["text"], y=1.02)

    for ax, metric, color in zip(axes, metrics, colors):
        means = [results[k][f"{metric}_mean"] for k in results]
        stds  = [results[k][f"{metric}_std"]  for k in results]

        bars = ax.bar(short_names, means, yerr=stds,
                      color=color, alpha=0.85, capsize=6,
                      error_kw={"ecolor": PALETTE["muted"], "linewidth": 1.5},
                      zorder=3)
        ax.set_ylim(0, 1.12)
        ax.set_title(metric.capitalize(), fontsize=13, fontweight="bold")
        ax.set_ylabel("Score", fontsize=10)
        ax.yaxis.grid(True, zorder=0)
        ax.set_axisbelow(True)

        for bar, mean in zip(bars, means):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.03,
                    f"{mean:.3f}", ha="center", va="bottom",
                    color=PALETTE["text"], fontsize=10, fontweight="bold")

        ax.tick_params(axis="x", rotation=10)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close()
    print(f"  ✓ Saved: {save_path}")


# ── 5b. Feature Importance (скрыт avg_review_stars) ─────────────────

def plot_feature_importance(X, y, models, feature_names, save_path="feature_importance.png"):
    apply_style()
    # Исключаем признак avg_review_stars только из визуализации
    exclude = {"avg_review_stars"}
    keep_idx = [i for i, name in enumerate(feature_names) if name not in exclude]
    filtered_names = [feature_names[i] for i in keep_idx]
    
    top_n = 12
    n_models = len(models)
    fig, axes = plt.subplots(1, n_models, figsize=(6 * n_models, 7))
    fig.suptitle("Feature Importance per Model",
                 fontsize=16, fontweight="bold", color=PALETTE["text"], y=1.01)

    for ax, (name, pipe), color in zip(axes, models.items(), PALETTE["accent"]):
        pipe.fit(X, y)
        clf = pipe.named_steps["clf"]

        if hasattr(clf, "coef_"):
            importances = np.abs(clf.coef_[0])
        else:
            importances = clf.feature_importances_

        # Фильтруем важности
        filtered_imp = importances[keep_idx]

        idx = np.argsort(filtered_imp)[-top_n:]
        feat_names = [filtered_names[i] for i in idx]
        vals = filtered_imp[idx]

        ax.barh(feat_names, vals, color=color, alpha=0.85, zorder=3)
        ax.set_title(name.replace("\n", "\n"), fontsize=12, fontweight="bold")
        ax.set_xlabel("Importance", fontsize=10)
        ax.xaxis.grid(True, zorder=0)
        ax.set_axisbelow(True)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close()
    print(f"  ✓ Saved: {save_path}")


# ── 5c. Predicted vs Actual ──────────────────

def plot_predicted_vs_actual(X, y, models, save_path="predicted_vs_actual.png"):
    apply_style()
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )

    n = len(models)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5))
    fig.suptitle("Predicted vs Actual (Test Set)",
                 fontsize=16, fontweight="bold", color=PALETTE["text"], y=1.02)

    labels = ["Low Rating\n(< 4.5)", "High Rating\n(≥ 4.5)"]

    for ax, (name, pipe), color in zip(axes, models.items(), PALETTE["accent"]):
        pipe.fit(X_tr, y_tr)
        y_pred = pipe.predict(X_te)

        cm = confusion_matrix(y_te, y_pred)
        im = ax.imshow(cm, cmap="Blues", alpha=0.85)

        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_yticklabels(labels, fontsize=9)
        ax.set_xlabel("Predicted", fontsize=11)
        ax.set_ylabel("Actual", fontsize=11)
        ax.set_title(name.replace("\n", " "), fontsize=12, fontweight="bold")

        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]),
                        ha="center", va="center",
                        fontsize=20, fontweight="bold",
                        color=PALETTE["text"])

        acc = accuracy_score(y_te, y_pred)
        ax.text(0.5, -0.18, f"Accuracy: {acc:.3f}",
                ha="center", transform=ax.transAxes,
                color=color, fontsize=11, fontweight="bold")

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close()
    print(f"  ✓ Saved: {save_path}")


# ── 5d. Learning Curve ───────────────────────

def plot_learning_curves(X, y, models, save_path="learning_curves.png"):
    apply_style()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    n = len(models)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5))
    fig.suptitle("Learning Curves",
                 fontsize=16, fontweight="bold", color=PALETTE["text"], y=1.02)

    for ax, (name, pipe), color in zip(axes, models.items(), PALETTE["accent"]):
        train_sizes, train_scores, val_scores = learning_curve(
            pipe, X, y, cv=cv, scoring="accuracy",
            train_sizes=np.linspace(0.15, 1.0, 8),
            n_jobs=-1
        )

        tr_mean = train_scores.mean(axis=1)
        tr_std  = train_scores.std(axis=1)
        va_mean = val_scores.mean(axis=1)
        va_std  = val_scores.std(axis=1)

        ax.plot(train_sizes, tr_mean, "o-", color=color,
                label="Train", linewidth=2)
        ax.fill_between(train_sizes, tr_mean - tr_std, tr_mean + tr_std,
                        alpha=0.15, color=color)

        ax.plot(train_sizes, va_mean, "s--", color=PALETTE["muted"],
                label="Validation", linewidth=2)
        ax.fill_between(train_sizes, va_mean - va_std, va_mean + va_std,
                        alpha=0.1, color=PALETTE["muted"])

        ax.set_title(name.replace("\n", " "), fontsize=12, fontweight="bold")
        ax.set_xlabel("Training Samples", fontsize=10)
        ax.set_ylabel("Accuracy", fontsize=10)
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=9)
        ax.yaxis.grid(True, zorder=0)
        ax.set_axisbelow(True)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close()
    print(f"  ✓ Saved: {save_path}")


# ─────────────────────────────────────────────
# 6. ГЕНЕРАЦИЯ СИНТЕТИЧЕСКИХ ДАННЫХ (если нет файла)
# ─────────────────────────────────────────────

def generate_synthetic_data(n=300) -> pd.DataFrame:
    """Генерирует реалистичные синтетические данные в том же формате."""
    rng = np.random.default_rng(42)

    def make_hours(early, late, weekend):
        days = ["понедельник","вторник","среда","четверг","пятница"]
        start = "07:00" if early else "09:00"
        end   = "00:00" if late else "21:00"
        parts = [f"{d}: {start}–{end}" for d in days]
        if weekend:
            parts += ["суббота: 08:00–00:00", "воскресенье: 08:00–00:00"]
        return " | ".join(parts)

    records = []
    for _ in range(n):
        rating = round(rng.uniform(3.5, 5.0), 1)
        rev_count = int(rng.integers(5, 500))
        has_breakfast = bool(rng.integers(0, 2))
        has_lunch = True
        has_dinner = bool(rng.integers(0, 2))
        open_late = bool(rng.integers(0, 2))
        early = bool(rng.integers(0, 2))
        weekend = bool(rng.integers(0, 2))

        # Создаём «умеренно реалистичные» отзывы
        stars_pool = [5, 5, 4, 5, 4, 3] if rating >= 4.5 else [3, 4, 3, 2, 4]
        reviews_parts = []
        for _ in range(rng.integers(2, 6)):
            s = rng.choice(stars_pool)
            text = rng.choice([
                "Вкусный кофе, приятная атмосфера",
                "Хорошее место, рекомендую",
                "Уютно, вежливый персонал",
                "Средненько, бывало лучше",
                "Отличное обслуживание",
                "Долго ждали заказ",
            ])
            reviews_parts.append(f"Аноним ({s}★): {text}")

        records.append({
            "source": "google",
            "city": "Bishkek",
            "search_query": "coffee",
            "place_id_google": f"ChIJ{rng.integers(1e10,9e10)}",
            "name": f"Cafe {_}",
            "address": "ул. Примерная, Бишкек",
            "lat": 42.85 + rng.uniform(-0.1, 0.1),
            "lon": 74.60 + rng.uniform(-0.1, 0.1),
            "rating": rating,
            "reviews_count": rev_count,
            "price_level": rng.choice([None, 1, 2, 3]),
            "hours_text": make_hours(early, open_late, weekend),
            "phone": "+996 500 000 000",
            "phone_intl": "+996 500 000 000",
            "website": "https://example.com" if rng.random() > 0.4 else None,
            "business_status": rng.choice(["OPERATIONAL"]*9 + ["CLOSED_TEMPORARILY"]),
            "types": rng.choice(["cafe|food|establishment", "restaurant|food", "cafe|store|food"]),
            "wheelchair": None,
            "serves_breakfast": has_breakfast,
            "serves_brunch": None,
            "serves_lunch": has_lunch,
            "serves_dinner": has_dinner,
            "serves_beer": bool(rng.integers(0, 2)),
            "serves_wine": bool(rng.integers(0, 2)),
            "takeout": bool(rng.integers(0, 2)),
            "delivery": bool(rng.integers(0, 2)),
            "dine_in": True,
            "reservable": None,
            "review_texts": " ||| ".join(reviews_parts),
            "collected_at": "2026-04-18T15:58:55",
        })

    return pd.DataFrame(records)

# ─────────────────────────────────────────────
# 7. MAIN
# ─────────────────────────────────────────────

def main(data_path: str = "data_clean.json"):
    print("=" * 55)
    print("  ML Pipeline: Coffee Shop Rating Prediction")
    print("=" * 55)

    # Загрузка данных
    print(f"\n[1] Loading data from: {data_path}")
    try:
        df = load_data(data_path)
    except FileNotFoundError:
        print("⚠️ Файл не найден. Генерирую синтетические данные...")
        df = generate_synthetic_data(300)

    print(f"    Dataset size: {len(df)} rows, {df.shape[1]} columns")
    print(f"    Rating range: {df['rating'].min()} – {df['rating'].max()}")

    # Feature engineering
    print("\n[2] Building features...")
    X = build_features(df)
    y = build_target(df)
    feature_names = X.columns.tolist()

    print(f"    Features: {X.shape[1]}")
    print(f"    Target balance: {y.sum()} high-rated / {len(y)-y.sum()} low-rated")

    # Модели
    print("\n[3] Training models with cross-validation...")
    models = make_pipelines()
    results = evaluate_models(X, y, models, cv=5)

    # Таблица результатов
    print("\n" + "=" * 55)
    print("  SUMMARY TABLE")
    print("=" * 55)
    header = f"{'Model':<28} {'Accuracy':>10} {'Precision':>10} {'Recall':>10}"
    print(header)
    print("─" * 58)
    for name, r in results.items():
        short = name.replace("\n", " ")
        print(f"{short:<28} {r['accuracy_mean']:>10.3f} {r['precision_mean']:>10.3f} {r['recall_mean']:>10.3f}")

    # Графики
    print("\n[4] Generating plots...")
    plot_metrics(results)
    plot_feature_importance(X.values, y.values, models, feature_names)
    plot_predicted_vs_actual(X.values, y.values, models)
    plot_learning_curves(X.values, y.values, models)

    print("\n✅ Done! Check the generated PNG files.")


if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "data_clean.json"
    main(path)