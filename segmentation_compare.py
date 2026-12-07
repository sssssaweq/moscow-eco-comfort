
"""Одни и те же фото в разметке трёх нейросетей."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from PIL import Image, ImageOps
from transformers import pipeline

NETS = {
    "SegFormer-B0": ("nvidia/segformer-b0-finetuned-cityscapes-1024-1024", "features.csv"),
    "SegFormer-B5": ("nvidia/segformer-b5-finetuned-cityscapes-1024-1024", "features_segformer_b5.csv"),
    "Mask2Former-tiny": ("facebook/mask2former-swin-tiny-cityscapes-semantic", "features_mask2former_tiny.csv"),
}
CLASSES = {
    "greenery": ("Зелень", (0, 170, 0), ["vegetation", "terrain"]),
    "sky": ("Небо", (0, 150, 255), ["sky"]),
    "vehicles": ("Транспорт", (255, 0, 0), ["car", "truck", "bus", "motorcycle"]),
    "buildings": ("Здания и стены", (255, 190, 0), ["building", "wall"]),
}

tables = {n: pd.read_csv(f).set_index("path") for n, (_, f) in NETS.items()}
paths = tables["SegFormer-B0"].index

# 3 фото с наибольшим расхождением по транспорту между Mask2Former и B0 + 2 случайных
gap = (tables["Mask2Former-tiny"]["vehicles"] - tables["SegFormer-B0"]["vehicles"]).abs()
chosen = list(gap.sort_values(ascending=False).index[:3])
rest = [p for p in paths if p not in chosen]
chosen += list(np.random.default_rng(42).choice(rest, 2, replace=False))
print("Выбранные фото:", *chosen, sep="\n  ")

segmenters = {n: pipeline("image-segmentation", model=m) for n, (m, _) in NETS.items()}


def colorize(image, result):
    original = np.array(image)
    colored = original.copy()
    for item in result:
        for _, color, labels in CLASSES.values():
            if item["label"] in labels:
                mask = np.array(item["mask"]) > 0
                colored[mask] = (0.45 * original[mask] + 0.55 * np.array(color)).astype(np.uint8)
    return colored


fig, ax = plt.subplots(len(chosen), 4, figsize=(16, 3.4 * len(chosen)))
for row, path in enumerate(chosen):
    image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    image.thumbnail((640, 640))
    ax[row, 0].imshow(image)
    ax[row, 0].set_title("Исходное фото" + ("\n(большое расхождение по транспорту)" if row < 3 else "\n(случайное фото)"),
                         fontsize=9)
    for col, (name, _) in enumerate(NETS.items(), start=1):
        result = segmenters[name](image, subtask="semantic")
        ax[row, col].imshow(colorize(image, result))
        share = 100 * tables[name].loc[path, "vehicles"]
        ax[row, col].set_title(f"{name}\nтранспорт {share:.0f}% кадра", fontsize=9)
    for a in ax[row]:
        a.axis("off")
    print(f"{row + 1} из {len(chosen)}", flush=True)

fig.legend(handles=[Patch(color=np.array(c) / 255, label=n) for n, c, _ in CLASSES.values()],
           loc="upper center", ncol=4)
fig.text(0.01, 0.003, "Источник фото: Mapillary", fontsize=8)
fig.tight_layout(rect=(0, 0.01, 1, 0.97))
fig.savefig("segmentation_compare.png", dpi=90)
print("Готово: segmentation_compare.png")
