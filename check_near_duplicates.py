import csv
from pathlib import Path
from PIL import Image
import imagehash

# ==========================================
# CONFIGURATION
# ==========================================

DATASET_DIR = Path("validator_dataset")

SPLITS = ["train", "validation", "test"]

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp"
}

HASH_THRESHOLD = 5

OUTPUT_CSV = Path("near_duplicate_report.csv")


# ==========================================
# BK TREE
# ==========================================

class BKTree:

    def __init__(self):
        self.root = None

    def add(self, item):

        value, record = item

        if self.root is None:
            self.root = [value, [record], {}]
            return

        node = self.root

        while True:

            distance = value - node[0]

            if distance == 0:
                node[1].append(record)
                return

            if distance not in node[2]:
                node[2][distance] = [value, [record], {}]
                return

            node = node[2][distance]

    def search(self, value, threshold):

        results = []

        if self.root is None:
            return results

        stack = [self.root]

        while stack:

            node = stack.pop()

            distance = value - node[0]

            if distance <= threshold:
                for record in node[1]:
                    results.append((distance, record))

            low = distance - threshold
            high = distance + threshold

            for edge, child in node[2].items():

                if low <= edge <= high:
                    stack.append(child)

        return results


# ==========================================
# IMAGE HASH
# ==========================================

def calculate_phash(image_path):

    try:

        with Image.open(image_path) as image:

            image = image.convert("RGB")

            return imagehash.phash(image)

    except Exception as error:

        print("Image error:", image_path, error)

        return None


# ==========================================
# SCAN DATASET
# ==========================================

def scan_dataset():

    records = []

    print("\nScanning images...\n")

    for split in SPLITS:

        split_path = DATASET_DIR / split

        if not split_path.exists():
            raise FileNotFoundError(split_path)

        for class_path in split_path.iterdir():

            if not class_path.is_dir():
                continue

            files = [
                file for file in class_path.iterdir()
                if file.is_file()
                and file.suffix.lower() in IMAGE_EXTENSIONS
            ]

            for image_path in files:

                image_hash = calculate_phash(image_path)

                if image_hash is None:
                    continue

                records.append({
                    "path": str(image_path),
                    "split": split,
                    "class": class_path.name,
                    "hash": image_hash
                })

            print(
                f"{split}/{class_path.name}: "
                f"{len(files)} images"
            )

    return records


# ==========================================
# FIND CROSS-SPLIT MATCHES
# ==========================================

def find_duplicates(records):

    print("\nBuilding hash index...\n")

    tree = BKTree()

    matches = []

    for index, record in enumerate(records):

        if index % 5000 == 0:
            print(f"Indexed {index}/{len(records)} images")

        image_hash = record["hash"]

        # Search only images already inserted.
        # This prevents duplicate pair reporting.
        previous_matches = tree.search(
            image_hash,
            HASH_THRESHOLD
        )

        for distance, previous in previous_matches:

            if record["split"] != previous["split"]:

                matches.append({
                    "image_1": previous["path"],
                    "split_1": previous["split"],
                    "class_1": previous["class"],
                    "image_2": record["path"],
                    "split_2": record["split"],
                    "class_2": record["class"],
                    "hash_distance": distance
                })

        tree.add((image_hash, record))

    return matches


# ==========================================
# SAVE REPORT
# ==========================================

def save_report(matches):

    columns = [
        "image_1",
        "split_1",
        "class_1",
        "image_2",
        "split_2",
        "class_2",
        "hash_distance"
    ]

    with open(
        OUTPUT_CSV,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=columns
        )

        writer.writeheader()
        writer.writerows(matches)


# ==========================================
# MAIN
# ==========================================

def main():

    if not DATASET_DIR.exists():
        raise FileNotFoundError(DATASET_DIR)

    records = scan_dataset()

    print("\nTotal images:", len(records))

    matches = find_duplicates(records)

    save_report(matches)

    print("\n================================")
    print("SCAN COMPLETED")
    print("================================")

    print("Potential cross-split matches:", len(matches))

    print("Report:", OUTPUT_CSV.resolve())

    print("\nNo images were deleted or modified.")


if __name__ == "__main__":
    main()