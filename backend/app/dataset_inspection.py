
from pathlib import Path
from PIL import Image, ImageDraw
import hashlib
import math

# ==========================================
# TOMATO AI - DATASET INSPECTION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

ROOT = PROJECT_ROOT / "validator_dataset"

OUTPUT_FILE = PROJECT_ROOT / "dataset_contact_sheet.jpg"

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".bmp"
}

THUMB_WIDTH = 220
THUMB_HEIGHT = 180
LABEL_HEIGHT = 45
COLUMNS = 4

MAX_IMAGES_PER_CLASS = 100

# ==========================================
# START INSPECTION
# ==========================================

print("\n====================================")
print("TOMATO AI DATASET INSPECTION")
print("====================================")

print("\nDataset location:", ROOT)

# ==========================================
# CHECK REQUIRED FOLDERS
# ==========================================

required_folders = [
    ROOT / "train" / "Tomato",
    ROOT / "train" / "Not_Tomato",
    ROOT / "validation" / "Tomato",
    ROOT / "validation" / "Not_Tomato",
    ROOT / "test" / "Tomato",
    ROOT / "test" / "Not_Tomato"
]

for folder in required_folders:

    if not folder.is_dir():

        print("\nMISSING FOLDER:", folder)

        print("\nPlease check validator_dataset.")

        raise SystemExit(1)

# ==========================================
# INSPECT IMAGES
# ==========================================

unique_images = {}
invalid_images = []

total_files = 0

print("\nStarting image inspection...")

for folder in required_folders:

    print("\nChecking:", folder)

    for path in sorted(folder.iterdir()):

        if not path.is_file():
            continue

        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        total_files += 1

        try:

            # Verify image integrity
            with Image.open(path) as img:
                img.verify()

            # Calculate SHA256 hash
            digest = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()

            if digest not in unique_images:

                unique_images[digest] = {
                    "path": path,
                    "class": folder.name,
                    "split": folder.parent.name
                }

        except Exception as error:

            invalid_images.append(path)

            print(
                "INVALID IMAGE:",
                path.name,
                error
            )

# ==========================================
# DATASET STATISTICS
# ==========================================

images = list(unique_images.values())

tomato_count = sum(
    1 for item in images
    if item["class"] == "Tomato"
)

non_tomato_count = sum(
    1 for item in images
    if item["class"] == "Not_Tomato"
)

duplicate_count = (
    total_files
    - len(unique_images)
    - len(invalid_images)
)

print("\n====================================")
print("DATASET SUMMARY")
print("====================================")

print("Total image files:", total_files)

print("Unique images:", len(unique_images))

print("Tomato images:", tomato_count)

print("Not Tomato images:", non_tomato_count)

print("Invalid images:", len(invalid_images))

print("Duplicate copies:", duplicate_count)

# ==========================================
# CREATE SMALL CONTACT SHEET
# ==========================================

print("\nCreating dataset preview...")

preview_images = []

for class_name in ["Tomato", "Not_Tomato"]:

    class_images = [
        item for item in images
        if item["class"] == class_name
    ]

    selected_images = class_images[
        :MAX_IMAGES_PER_CLASS
    ]

    preview_images.extend(selected_images)

# ==========================================
# CHECK PREVIEW
# ==========================================

if not preview_images:

    print("\nNo valid images available for preview.")

    raise SystemExit(1)

# ==========================================
# CREATE PREVIEW CANVAS
# ==========================================

rows = math.ceil(
    len(preview_images) / COLUMNS
)

sheet_width = COLUMNS * THUMB_WIDTH

sheet_height = rows * (
    THUMB_HEIGHT + LABEL_HEIGHT
)

sheet = Image.new(
    "RGB",
    (sheet_width, sheet_height),
    "white"
)

draw = ImageDraw.Draw(sheet)

# ==========================================
# ADD PREVIEW IMAGES
# ==========================================

for index, item in enumerate(preview_images):

    path = item["path"]

    try:

        with Image.open(path) as original:

            image = original.convert("RGB")

            image.thumbnail(
                (210, 170)
            )

        x = (
            index % COLUMNS
        ) * THUMB_WIDTH

        y = (
            index // COLUMNS
        ) * (
            THUMB_HEIGHT + LABEL_HEIGHT
        )

        image_x = x + (
            THUMB_WIDTH - image.width
        ) // 2

        image_y = y + (
            THUMB_HEIGHT - image.height
        ) // 2

        sheet.paste(
            image,
            (image_x, image_y)
        )

        # Class label
        draw.text(
            (x + 5, y + THUMB_HEIGHT),
            item["class"],
            fill="black"
        )

        # Filename
        draw.text(
            (x + 5, y + THUMB_HEIGHT + 16),
            path.name[:28],
            fill="blue"
        )

    except Exception as error:

        print(
            "PREVIEW ERROR:",
            path.name,
            error
        )

# ==========================================
# SAVE CONTACT SHEET
# ==========================================

sheet.save(
    OUTPUT_FILE,
    format="JPEG",
    quality=90
)

# ==========================================
# FINAL REPORT
# ==========================================

print("\n====================================")
print("DATASET INSPECTION COMPLETED")
print("====================================")

print("Total image files:", total_files)

print("Unique images:", len(unique_images))

print("Tomato images:", tomato_count)

print("Not Tomato images:", non_tomato_count)

print("Invalid images:", len(invalid_images))

print("Duplicate copies:", duplicate_count)

print("Preview images:", len(preview_images))

print("\nContact sheet saved at:")

print(OUTPUT_FILE)

print("\nOriginal dataset images were not modified.")

print("No images were deleted or moved.")

print("\n====================================")
