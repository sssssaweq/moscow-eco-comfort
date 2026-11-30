import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

NAMES = {"sokolniki": "Сокольники", "marino": "Марьино", "tverskoy": "Тверской"}
areas = pd.read_csv("district_results.csv", index_col="district").rename(index=NAMES)
errors = pd.read_csv("model_errors.csv", index_col=0)["MAE"]

fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))

bars = ax[0].bar(areas.index, areas["rating"])
ax[0].bar_label(bars, fmt="%.2f")
ax[0].set_ylim(0, 5)
ax[0].set_title("Средняя оценка автора (1–5)")

features = areas[["greenery", "sky", "vehicles", "buildings"]] * 100
features.columns = ["Зелень", "Небо", "Транспорт", "Здания и стены"]
features.plot.bar(ax=ax[1], rot=0)
ax[1].set_xlabel("")
ax[1].set_title("Средняя доля кадра, %")

bars = ax[2].barh(["Средняя\nоценка", "Линейная\nрегрессия", "Random\nForest"],
                  errors.values)
ax[2].bar_label(bars, fmt="%.3f", padding=3)
ax[2].set_xlim(0, errors.max() * 1.2)
ax[2].invert_yaxis()
ax[2].set_title("MAE в баллах (меньше — лучше)")

fig.tight_layout()
fig.savefig("results.png", dpi=150)
print("Сохранено: results.png")
