
"""Сравнение нескольких нейросетей сегментации как источников признаков."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict

GROUPS = {
    "greenery": ["vegetation", "terrain"],
    "sky": ["sky"],
    "vehicles": ["car", "truck", "bus", "motorcycle"],
    "buildings": ["building", "wall"],
}
FEATURES = list(GROUPS)

# название: (модель на Hugging Face, файл с признаками)
SEGMENTERS = {
    "SegFormer-B0": ("nvidia/segformer-b0-finetuned-cityscapes-1024-1024", "features.csv"),
    "SegFormer-B5": ("nvidia/segformer-b5-finetuned-cityscapes-1024-1024", "features_segformer_b5.csv"),
    "Mask2Former-tiny": ("facebook/mask2former-swin-tiny-cityscapes-semantic", "features_mask2former_tiny.csv"),
}

ratings = pd.read_csv("ratings.csv")


def compute_features(model_name, out_file):
    from transformers import pipeline
    segment = pipeline("image-segmentation", model=model_name)
    rows = []
    for number, path in enumerate(ratings["path"], 1):
        image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        shares = {r["label"]: (np.array(r["mask"]) > 0).mean()
                  for r in segment(image, subtask="semantic")}
        row = {"path": path}
        for name, labels in GROUPS.items():
            row[name] = sum(shares.get(label, 0) for label in labels)
        rows.append(row)
        print(f"{model_name}: {number} из {len(ratings)}", flush=True)
    pd.DataFrame(rows).to_csv(out_file, index=False)


cv = KFold(n_splits=5, shuffle=True, random_state=42)
y = ratings["rating"]
results, means = [], []

for title, (model_name, file) in SEGMENTERS.items():
    if not Path(file).exists():
        try:
            compute_features(model_name, file)
        except Exception as error:  # модель не скачалась или не подошла
            print(f"\nПропускаю {title}: {error}\n")
            continue
    data = ratings.merge(pd.read_csv(file), on="path", validate="one_to_one")
    X = data[FEATURES]
    means.append({"Нейросеть": title, **(100 * X.mean()).round(1).to_dict()})

    for method, estimator in {
        "Линейная регрессия": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=300, min_samples_leaf=5, random_state=42),
    }.items():
        p = cross_val_predict(estimator, X, y, cv=cv)
        results.append({
            "Нейросеть": title, "Модель": method,
            "MAE": mean_absolute_error(y, p),
            "RMSE": np.sqrt(mean_squared_error(y, p)),
            "R2": r2_score(y, p),
        })

baseline = mean_absolute_error(y, cross_val_predict(DummyRegressor(), ratings[[]].assign(c=1), y, cv=cv))
table = pd.DataFrame(results).round(3)
table.to_csv("model_comparison.csv", index=False)
print(f"\nПрогноз средней оценкой: MAE {baseline:.3f}\n")
print(table.to_string(index=False))
print("\nСредние доли признаков, % кадра:")
print(pd.DataFrame(means).to_string(index=False))

# график: MAE линейной регрессии и Random Forest для каждой нейросети
pivot = table.pivot(index="Нейросеть", columns="Модель", values="MAE")
pivot = pivot.loc[[t for t in SEGMENTERS if t in pivot.index]]
ax = pivot.plot.bar(rot=0, figsize=(8, 5), color=["#4c78a8", "#e08a2c"])
ax.axhline(baseline, color="gray", ls="--", label="Прогноз средней оценкой")
for container in ax.containers:
    ax.bar_label(container, fmt="%.3f", padding=2)
ax.set_ylabel("MAE, баллы (меньше — лучше)")
ax.set_xlabel("")
ax.set_title("Ошибка прогноза при разных нейросетях сегментации")
ax.set_ylim(0, baseline * 1.3)
ax.legend(frameon=False, loc="upper center", ncol=3, fontsize=9)
ax.spines[["top", "right"]].set_visible(False)
ax.figure.tight_layout()
ax.figure.savefig("model_comparison.png", dpi=150)
print("\nГотово: model_comparison.csv, model_comparison.png")
