import csv, json, random, urllib.error, urllib.parse, urllib.request
from collections import Counter
from pathlib import Path

# примерные прямоугольники: запад, юг, восток, север
AREAS = {
    "sokolniki": (37.665, 55.785, 37.695, 55.805),
    "marino":    (37.725, 55.645, 37.765, 55.662),
    "tverskoy":  (37.592, 55.763, 37.612, 55.778),
}
N = 50
TOKEN = input("Вставь токен Mapillary: ").strip()
random.seed(42)

def search(x, y):
    query = urllib.parse.urlencode({
        "bbox": f"{x-0.001},{y-0.0006},{x+0.001},{y+0.0006}",
        "fields": "id,thumb_2048_url,is_pano,captured_at,creator,sequence",
        "limit": 100})
    request = urllib.request.Request(
        "https://graph.mapillary.com/images?" + query,
        headers={"Authorization": "OAuth " + TOKEN})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)["data"]

rows = []
for name, (west, south, east, north) in AREAS.items():
    folder = Path("data/photos_new") / name
    folder.mkdir(parents=True, exist_ok=True)
    used, series, count = set(), Counter(), 0
    for _ in range(600):                      # максимум 600 случайных точек
        if count == N:
            break
        try:
            found = search(random.uniform(west, east), random.uniform(south, north))
            found = [p for p in found
                     if not p.get("is_pano") and "thumb_2048_url" in p
                     and p["id"] not in used and series[p.get("sequence")] < 3]
            if not found:
                continue
            photo = random.choice(found)
            with urllib.request.urlopen(photo["thumb_2048_url"], timeout=60) as r:
                content = r.read()
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                raise SystemExit("Токен не принят, проверь его")
            print("Ошибка сервера:", e.code)
            continue
        except OSError as e:
            print("Ошибка сети:", e)
            continue
        (folder / f"{photo['id']}.jpg").write_bytes(content)
        used.add(photo["id"])
        series[photo.get("sequence")] += 1
        count += 1
        rows.append([name, photo["id"], photo.get("captured_at"),
                     photo.get("creator", {}).get("username")])
        print(name, count, "из", N)

with open("sources.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["district", "image_id", "captured_at_ms", "author"])
    writer.writerows(rows)
