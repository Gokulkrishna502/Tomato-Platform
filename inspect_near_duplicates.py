import csv
import random
from pathlib import Path
from PIL import Image, ImageDraw

REPORT = Path("near_duplicate_report.csv")
OUTPUT = Path("near_duplicate_samples.jpg")

random.seed(42)

# Load matches
with open(REPORT, newline="", encoding="utf-8") as f:
    matches = list(csv.DictReader(f))

# Select representative pairs
selected = []

for distance, limit in [(0, 1), (2, 8), (4, 8)]:

    group = [
        row for row in matches
        if int(row["hash_distance"]) == distance
    ]

    selected.extend(random.sample(group, min(limit, len(group))))

# Contact sheet dimensions
columns = 2
tile_width = 760
tile_height = 230

rows = (len(selected) + columns - 1) // columns

sheet = Image.new(
    "RGB",
    (columns * tile_width, rows * tile_height),
    "white"
)

draw = ImageDraw.Draw(sheet)


def add_image(path, x, y):

    try:
        with Image.open(path) as img:

            img = img.convert("RGB")
            img.thumbnail((350, 165))

            sheet.paste(img, (x, y))

    except Exception as error:
        print("Image error:", path, error)


# Draw comparison pairs
for index, row in enumerate(selected):

    col = index % columns
    row_index = index // columns

    x = col * tile_width
    y = row_index * tile_height

    draw.text(
        (x + 10, y + 5),
        f"Pair {index + 1} | Hash distance: {row['hash_distance']}",
        fill="black"
    )

    add_image(row["image_1"], x + 10, y + 35)
    add_image(row["image_2"], x + 380, y + 35)

    draw.text(
        (x + 10, y + 205),
        f"{row['split_1']} / {row['class_1']}",
        fill="black"
    )

    draw.text(
        (x + 380, y + 205),
        f"{row['split_2']} / {row['class_2']}",
        fill="black"
    )

sheet.save(OUTPUT, quality=90)

print("Inspection sheet created:", OUTPUT.resolve())
print("Pairs included:", len(selected))