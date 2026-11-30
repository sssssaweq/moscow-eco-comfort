import csv, random
from pathlib import Path
from PIL import Image, ImageOps
import matplotlib.pyplot as plt

out = Path("ratings.csv")
done = set()
if out.exists():
    with out.open(encoding="utf-8") as f:
        done = {row["path"] for row in csv.DictReader(f)}
else:
    out.write_text("path,rating\n", encoding="utf-8")

files = [p for p in Path("data/photos").glob("*/*") if p.as_posix() not in done]
random.shuffle(files)

plt.ion()
for number, path in enumerate(files, 1):
    plt.clf()
    plt.imshow(ImageOps.exif_transpose(Image.open(path)))
    plt.axis("off")
    plt.pause(0.5)

    answer = ""
    while answer not in {"1", "2", "3", "4", "5", "q"}:
        answer = input(f"{number}/{len(files)}. Оценка 1-5 (q - выход): ").strip()
    if answer == "q":
        break

    with out.open("a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([path.as_posix(), answer])