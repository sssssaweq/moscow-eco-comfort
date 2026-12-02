import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict

data = pd.read_csv("ratings.csv").merge(
    pd.read_csv("features.csv"), on="path", validate="one_to_one")
X, y = data[["greenery", "sky", "vehicles", "buildings"]], data["rating"]

models = {
    "Средняя оценка": DummyRegressor(),
    "Линейная регрессия": LinearRegression(),
    "Random Forest": RandomForestRegressor(
        n_estimators=300, min_samples_leaf=5, random_state=42),
}
cv = KFold(n_splits=5, shuffle=True, random_state=42)
rows = []
for name, model in models.items():
    p = cross_val_predict(model, X, y, cv=cv)
    rows.append({
        "Модель": name,
        "MAE": mean_absolute_error(y, p),
        "RMSE": np.sqrt(mean_squared_error(y, p)),
        "R2": r2_score(y, p),
        "Ошибка не более 1 балла, %": 100 * np.mean(np.abs(y - p) <= 1),
        "Округлённый прогноз верен, %": 100 * np.mean(np.clip(np.round(p), 1, 5) == y),
    })
table = pd.DataFrame(rows).set_index("Модель")
print(table.round(3).to_string())
table.round(3).to_csv("metrics.csv")
