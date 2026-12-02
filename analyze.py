from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from PIL import Image, ImageOps
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_predict

NAMES = {"sokolniki": "Сокольники", "marino": "Марьино", "tverskoy": "Тверской"}
CLASSES = {  # признак: (подпись, цвет, классы модели)
    "greenery": ("Зелень", (0, 170, 0), ["vegetation", "terrain"]),
    "sky": ("Небо", (0, 150, 255), ["sky"]),
    "vehicles": ("Транспорт", (255, 0, 0), ["car", "truck", "bus", "motorcycle"]),
    "buildings": ("Здания и стены", (255, 190, 0), ["building", "wall"]),
}

data = pd.read_csv("ratings.csv").merge(
    pd.read_csv("features.csv"), on="path", validate="one_to_one")
data["district"] = data["path"].str.split("/").str[-2].map(NAMES)

# прогноз для каждого фото делает модель, не видевшая его при обучении
data["prediction"] = cross_val_predict(
    LinearRegression(), data[list(CLASSES)], data["rating"],
    cv=KFold(n_splits=5, shuffle=True, random_state=42))
data["error"] = (data["rating"] - data["prediction"]).abs()
data.sort_values("error", ascending=False).to_csv("errors.csv", index=False)

# 1. Распределение оценок
counts = pd.crosstab(data["rating"], data["district"])[["Сокольники", "Марьино", "Тверской"]]
ax = counts.plot.bar(rot=0, figsize=(9, 5), width=0.8,
                     color=["#2e8b57", "#4c78a8", "#e08a2c"])
for container in ax.containers:
    ax.bar_label(container, padding=2, fontsize=9)
ax.set_xlabel("Оценка комфорта (1 — очень некомфортно, 5 — очень комфортно)")
ax.set_ylabel("Количество фото")
ax.set_title("Распределение оценок по районам (по 50 фото на район)")
ax.set_ylim(0, counts.values.max() + 3)
ax.legend(title="Район", frameon=False)
ax.spines[["top", "right"]].set_visible(False)
ax.figure.tight_layout()
ax.figure.savefig("ratings_distribution.png", dpi=150)
print(counts)

# 2. Оценка и прогноз
fig, ax = plt.subplots(figsize=(8, 5.5))
rng = np.random.default_rng(0)
colors = {"Сокольники": "#2e8b57", "Марьино": "#4c78a8", "Тверской": "#e08a2c"}
for name, part in data.groupby("district"):
    ax.scatter(part["rating"] + rng.uniform(-0.18, 0.18, len(part)),
               part["prediction"], s=28, alpha=0.7, color=colors[name], label=name)
slope, intercept = np.polyfit(data["rating"], data["prediction"], 1)
ax.plot([1, 5], [intercept + slope, intercept + 5 * slope], "-", color="black",
        lw=2, label=f"Линия тренда прогноза (наклон {slope:.2f})")
ax.plot([1, 5], [1, 5], "--", color="gray", label="Идеальный прогноз")
ax.set(xlabel="Моя оценка", ylabel="Прогноз модели", xticks=range(1, 6),
       title="Оценка автора и прогноз линейной регрессии")
ax.legend(frameon=False)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("predictions.png", dpi=150)

print("\nСредняя ошибка по оценкам:")
print(data.groupby("rating")["error"].mean().round(2))
print("\nСредняя ошибка по районам:")
print(data.groupby("district")["error"].mean().round(2))

# 3. Примеры: в каждом районе лучший и худший прогноз
from transformers import pipeline
segment = pipeline("image-segmentation",
                   model="nvidia/segformer-b0-finetuned-cityscapes-1024-1024")

examples = []
for _, part in data.groupby("district"):
    examples += [part.loc[part["error"].idxmin()], part.loc[part["error"].idxmax()]]

fig, ax = plt.subplots(len(examples), 2, figsize=(10, 4 * len(examples)))
for number, row in enumerate(examples):
    image = ImageOps.exif_transpose(Image.open(row["path"])).convert("RGB")
    original = np.array(image)
    colored = original.copy()
    for item in segment(image):
        for _, color, labels in CLASSES.values():
            if item["label"] in labels:
                mask = np.array(item["mask"]) > 0
                colored[mask] = (0.45 * original[mask] + 0.55 * np.array(color)).astype(np.uint8)
    kind = "лучший прогноз" if number % 2 == 0 else "наибольшая ошибка"
    ax[number, 0].imshow(original)
    ax[number, 0].set_title(f"{row['district']}: {kind}")
    ax[number, 1].imshow(colored)
    ax[number, 1].set_title(f"оценка {row['rating']}, прогноз {row['prediction']:.2f}")
    ax[number, 0].text(0, -0.03, "Источник: Mapillary",
        transform=ax[number, 0].transAxes, va="top", fontsize=8)
    for a in ax[number]:
        a.axis("off")
fig.legend(handles=[Patch(color=np.array(c) / 255, label=n)
                    for n, c, _ in CLASSES.values()], loc="upper center", ncol=4)
fig.tight_layout(rect=(0, 0, 1, 0.98), h_pad=3)
fig.savefig("segmentation.png", dpi=100)
print("\nГотово")