import os
import hashlib
import random
import shutil
from pathlib import Path
from collections import defaultdict

# ==================================================
# CONFIGURATION
# ==================================================

SOURCE_DIR = Path("PlantVillage-Dataset/raw/color")
OUTPUT_DIR = Path("validator_dataset")

RANDOM_SEED = 42

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp"
}

# ==================================================
# TOMATO CATEGORIES
# ==================================================

TOMATO_PREFIX = "Tomato___"

# ==================================================
# FUNCTIONS
# ==================================================

def calculate_hash(file_path):

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:

        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def get_image_files(folder):

    return [
        file for file in folder.rglob("*")
        if file.is_file()
        and file.suffix.lower() in IMAGE_EXTENSIONS
    ]


def collect_images():

    images = {
        "Tomato": [],
        "Not_Tomato": []
    }

    print("\nScanning PlantVillage dataset...\n")

    for category in SOURCE_DIR.iterdir():

        if not category.is_dir():
            continue

        if category.name.startswith(TOMATO_PREFIX):
            label = "Tomato"
        else:
            label = "Not_Tomato"

        category_images = get_image_files(category)

        images[label].extend(category_images)

        print(
            f"{category.name}: "
            f"{len(category_images)} images -> {label}"
        )

    return images


def remove_duplicates(images):

    print("\nChecking duplicate images...\n")

    unique_images = {
        "Tomato": [],
        "Not_Tomato": []
    }

    seen_hashes = {}

    duplicate_count = 0
    conflict_count = 0

    all_images = (
        [(path, "Tomato") for path in images["Tomato"]]
        + [(path, "Not_Tomato") for path in images["Not_Tomato"]]
    )

    for image_path, label in all_images:

        image_hash = calculate_hash(image_path)

        if image_hash in seen_hashes:

            duplicate_count += 1

            previous_label = seen_hashes[image_hash]

            if previous_label != label:
                conflict_count += 1

            continue

        seen_hashes[image_hash] = label
        unique_images[label].append(image_path)

    print("Duplicate images removed:", duplicate_count)
    print("Cross-label duplicate conflicts:", conflict_count)

    return unique_images


def split_images(image_list):

    random.shuffle(image_list)

    total = len(image_list)

    train_end = int(total * TRAIN_RATIO)
    validation_end = train_end + int(total * VALIDATION_RATIO)

    return {
        "train": image_list[:train_end],
        "validation": image_list[train_end:validation_end],
        "test": image_list[validation_end:]
    }


def copy_images(images):

    if OUTPUT_DIR.exists():

        raise FileExistsError(
            f"\n{OUTPUT_DIR} already exists.\n"
            "Please rename or inspect that folder before running again."
        )

    OUTPUT_DIR.mkdir(parents=True)

    for label in ["Tomato", "Not_Tomato"]:

        print(f"\nPreparing {label} images...")

        splits = split_images(images[label])

        for split_name, file_list in splits.items():

            destination = OUTPUT_DIR / split_name / label

            destination.mkdir(parents=True, exist_ok=True)

            for index, source_file in enumerate(file_list):

                extension = source_file.suffix.lower()

                destination_file = (
                    destination / f"{label}_{index:06d}{extension}"
                )

                shutil.copy2(source_file, destination_file)

            print(
                f"{split_name}: {len(file_list)} images"
            )


def main():

    random.seed(RANDOM_SEED)

    if not SOURCE_DIR.exists():

        raise FileNotFoundError(
            f"Source dataset not found: {SOURCE_DIR}"
        )

    print("=" * 55)
    print("TOMATO VALIDATOR DATASET PREPARATION")
    print("=" * 55)

    images = collect_images()

    print("\nOriginal image totals:")

    for label, files in images.items():
        print(f"{label}: {len(files)}")

    images = remove_duplicates(images)

    print("\nUnique image totals:")

    for label, files in images.items():
        print(f"{label}: {len(files)}")

    if not images["Tomato"] or not images["Not_Tomato"]:

        raise ValueError("Both classes must contain images.")

    copy_images(images)

    print("\n" + "=" * 55)
    print("DATASET PREPARATION COMPLETED")
    print("=" * 55)

    print("\nOutput location:", OUTPUT_DIR.resolve())

    print("\nDataset structure:")

    for split in ["train", "validation", "test"]:

        for label in ["Tomato", "Not_Tomato"]:

            folder = OUTPUT_DIR / split / label

            count = len(list(folder.glob("*")))

            print(f"{split}/{label}: {count} images")


if __name__ == "__main__":

    main()