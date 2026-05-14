import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json

# загрузка JSON
with open("data_clean.json", "r", encoding="utf-8") as f:
    data = json.load(f)

df = pd.DataFrame(data)

# базовый осмотр
print(df.head())
print(df.info())


# Очистка и подготовка признаков
# числовые признаки
numeric_cols = ["rating", "reviews_count", "lat", "lon"]

# приведение типов
for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# бинарные признаки → int
bool_cols = [
    "serves_breakfast", "serves_lunch",
    "serves_dinner", "takeout", "delivery", "dine_in"
]

for col in bool_cols:
    df[col] = df[col].astype(float)

# удалим строки без целевой переменной
df = df.dropna(subset=["rating"])


# Гистограммы
df[numeric_cols].hist(figsize=(10, 8))
plt.suptitle("Гистограммы числовых признаков")
plt.show()


# Корреляционная матрица
corr = df[numeric_cols + bool_cols].corr()

plt.figure(figsize=(8, 6))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Корреляционная матрица")
plt.show()


# Heatmap 
plt.figure(figsize=(10, 8))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="viridis")
plt.title("Heatmap всех числовых признаков")
plt.show()


# Распределение целевой переменной (rating)
plt.figure(figsize=(8, 5))
sns.histplot(df["rating"], bins=20, kde=True)
plt.title("Распределение рейтинга")
plt.xlabel("Rating")
plt.ylabel("Количество")
plt.show()

# Boxplot для выявления выбросов
plt.figure(figsize=(6, 4))
sns.boxplot(x=df["rating"])
plt.title("Boxplot рейтинга")
plt.show()


# Scatter-анализ (пример зависимости)
plt.figure(figsize=(6, 5))
sns.scatterplot(x="reviews_count", y="rating", data=df)
plt.title("Зависимость рейтинга от количества отзывов")
plt.show()