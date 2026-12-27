from pathlib import Path
from PIL import Image, ImageDraw
import hashlib
import math
import traceback

# ==========================================
# TOMATO AI DATASET INSPECTION
# ==========================================

ROOT = Path(__file__).resolve().parent / "validation_dataset"

OUTPUT_FILE = Path(__file__).resolve().parent / "dataset_contact_sheet.jpg"

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp", ".bmp"
}

THUMB_WIDTH = 220
THUMB_HEIGHT = 180
LABEL_HEIGHT = 45
COLUMNS = 4

def main():

    print("\n====================================")
    print(" TOMATO AI DATASET INSPECTION")
    print("====================================\n")

    # --------------------------------------
    # CHECK FOLDERS
    # --------------------------------------

    required_folders = [
        ROOT / "train" / "Tomato",
        ROOT / "train" / "Not_Tomato",
        ROOT / "validation" / "Tomato",
        ROOT / "validation" / "Not_Tomato",
        ROOT / "test" / "Tomato",
        ROOT / "test" / "Not_Tomato"
    ]

    for folder in required_folders:

        if not folder.exists():

            print("ERROR: Missing folder:", folder)
            return

    print("All dataset folders found.")

    # --------------------------------------
    # FIND UNIQUE IMAGES
    # --------------------------------------

    unique_images = {}
    invalid_images = []
    total_files = 0

    for folder in required_folders:

        print("\nChecking:", folder)

        for path in sorted(folder.iterdir()):

            if not path.is_file():
                continue

            if path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            total_files += 1

            try:

                # Validate image
                with Image.open(path) as img:
                    img.verify()

                # Calculate image hash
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
                    "Invalid image:",
                    path.name,
                    error
                )

    images = list(unique_images.values())

    # --------------------------------------
    # DATASET SUMMARY
    # --------------------------------------

    tomato_count = sum(
        1 for item in images
        if item["class"].lower() == "tomato"
    )

    non_tomato_count = sum(
        1 for item in images
        if item["class"].lower() == "not_tomato"
    )

    print("\n====================================")
    print(" DATASET SUMMARY")
    print("====================================")

    print("Total image files:", total_files)
    print("Unique images:", len(images))
    print("Tomato images:", tomato_count)
    print("Non-tomato images:", non_tomato_count)
    print("Invalid images:", len(invalid_images))

    print(
        "Duplicate copies:",
        total_files - len(images) - len(invalid_images)
    )

    if not images:

        print("\nERROR: No valid images found.")
        return

    # --------------------------------------
    # CREATE CONTACT SHEET
    # --------------------------------------

    rows = math.ceil(len(images) / COLUMNS)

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

    # --------------------------------------
    # ADD IMAGES
    # --------------------------------------

    for index, item in enumerate(images):

        path = item["path"]

        try:

            with Image.open(path) as original:

                image = original.convert("RGB")

                image.thumbnail(
                    (
                        THUMB_WIDTH - 10,
                        THUMB_HEIGHT - 10
                    )
                )

            x = (index % COLUMNS) * THUMB_WIDTH

            y = (index // COLUMNS) * (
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

            label = (
                item["class"] + " | " +
                item["split"]
            )

            draw.text(
                (x + 5, y + THUMB_HEIGHT),
                label,
                fill="black"
            )

            draw.text(
                (x + 5, y + THUMB_HEIGHT + 17),
                path.name[:28],
                fill="blue"
            )

        except Exception as error:

            print("Image error:", path.name, error)

    # --------------------------------------
    # SAVE CONTACT SHEET
    # --------------------------------------

    sheet.save(
        OUTPUT_FILE,
        format="JPEG",
        quality=90
    )

    print("\n====================================")
    print(" INSPECTION COMPLETED")
    print("====================================")

    print("Contact sheet created successfully!")

    print("Saved location:")
    print(OUTPUT_FILE)

    print("\nOriginal images were not modified.")

    print("====================================")

if __name__ == "__main__":

    try:
        main()

    except Exception:

        print("\nUNEXPECTED ERROR:")
        traceback.print_exc()

    input("\nPress Enter to close...")