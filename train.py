from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold, cross_val_predict

GROUPS = {
    "greenery": ["vegetation", "terrain"],
    "sky": ["sky"],
    "vehicles": ["car", "truck", "bus", "motorcycle"],
    "buildings": ["building", "wall"],
}
FEATURES = list(GROUPS)

ratings = pd.read_csv("ratings.csv")

# 1. Признаки каждого фото
if not Path("features.csv").exists():
    from transformers import pipeline
    segment = pipeline("image-segmentation",
                       model="nvidia/segformer-b0-finetuned-cityscapes-1024-1024")
    rows = []
    for number, path in enumerate(ratings["path"], 1):
        image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        s = {r["label"]: (np.array(r["mask"]) > 0).mean() for r in segment(image)}
        row = {"path": path}
        for name, labels in GROUPS.items():
            row[name] = sum(s.get(label, 0) for label in labels)
        rows.append(row)
        print(number, "из", len(ratings), flush=True)
    pd.DataFrame(rows).to_csv("features.csv", index=False)

data = ratings.merge(pd.read_csv("features.csv"), on="path", validate="one_to_one")
if len(data) != len(ratings):
    raise SystemExit("features.csv не совпадает с оценками: удали его и запусти снова")
X, y = data[FEATURES], data["rating"]

# 2. Кросс-валидация: каждое фото проверяется моделью, которая его не видела
models = {
    "Средняя оценка": DummyRegressor(),
    "Линейная регрессия": LinearRegression(),
    "Random Forest": RandomForestRegressor(
        n_estimators=300, min_samples_leaf=5, random_state=42),
}
cv = KFold(n_splits=5, shuffle=True, random_state=42)
print("\nСредняя ошибка в баллах (чем меньше, тем лучше):")
errors = {}
for name, model in models.items():
    prediction = cross_val_predict(model, X, y, cv=cv)
    errors[name] = mean_absolute_error(y, prediction)
    print(f"  {name}: {errors[name]:.3f}")
pd.Series(errors, name="MAE").to_csv("model_errors.csv")

# 3. Какую связь нашла линейная регрессия 
linear = LinearRegression().fit(X, y)
print("\nИзменение прогноза при +10 п.п. признака:")
for name, coef in zip(FEATURES, linear.coef_):
    print(f"  {name}: {coef * 0.1:+.2f}")

# 4. Сравнение районов оценкам и признакам
data["district"] = data["path"].str.split("/").str[-2]
table = data.groupby("district")[["rating"] + FEATURES].mean()
table["n_photos"] = data.groupby("district").size()
print("\n", table.round(3).to_string())
table.to_csv("district_results.csv")