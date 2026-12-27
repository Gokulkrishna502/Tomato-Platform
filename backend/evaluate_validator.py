
from pathlib import Path
import numpy as np
import onnxruntime as ort

from PIL import Image

# ==========================================
# TOMATO AI - VALIDATOR MODEL EVALUATION
# No Scikit-learn dependency
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent

MODEL_PATH = BASE_DIR / "tomato_validator.onnx"
TEST_DIR = PROJECT_DIR / "validator_dataset" / "test"

REPORT_PATH = BASE_DIR / "validator_evaluation_report.txt"

IMAGE_SIZE = 160
THRESHOLD = 0.50
BATCH_SIZE = 32

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp", ".bmp"
}

CLASS_FOLDERS = {
    "Not_Tomato": 0,
    "Tomato": 1
}


# ==========================================
# CHECK FILES
# ==========================================

print("\n====================================")
print("TOMATO AI VALIDATOR EVALUATION")
print("====================================")

if not MODEL_PATH.exists():
    raise FileNotFoundError(MODEL_PATH)

for class_name in CLASS_FOLDERS:
    folder = TEST_DIR / class_name

    if not folder.is_dir():
        raise FileNotFoundError(folder)


# ==========================================
# LOAD ONNX MODEL
# ==========================================

print("\nLoading ONNX model...")

session = ort.InferenceSession(
    str(MODEL_PATH),
    providers=["CPUExecutionProvider"]
)

input_info = session.get_inputs()[0]
output_info = session.get_outputs()[0]

print("Model loaded successfully.")
print("Input:", input_info.name, input_info.shape)
print("Output:", output_info.name, output_info.shape)


# ==========================================
# LOAD TEST DATASET
# ==========================================

image_paths = []
true_labels = []

for class_name, label in CLASS_FOLDERS.items():

    folder = TEST_DIR / class_name

    files = sorted(
        path for path in folder.iterdir()
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    )

    image_paths.extend(files)
    true_labels.extend([label] * len(files))

print("\nDataset loaded.")
print("Total images:", len(image_paths))
print("Not Tomato:", true_labels.count(0))
print("Tomato:", true_labels.count(1))

if not image_paths:
    raise RuntimeError("No test images found.")


# ==========================================
# IMAGE PREPROCESSING
# ==========================================

def preprocess_image(path):

    with Image.open(path) as original:

        image = original.convert("RGB")

        image = image.resize(
            (IMAGE_SIZE, IMAGE_SIZE)
        )

        return np.asarray(
            image,
            dtype=np.float32
        )


# ==========================================
# RUN MODEL
# ==========================================

predicted_labels = []
valid_true_labels = []
probabilities = []
failed_images = []

print("\nStarting evaluation...\n")

for start in range(0, len(image_paths), BATCH_SIZE):

    batch_paths = image_paths[
        start:start + BATCH_SIZE
    ]

    batch_images = []
    batch_labels = []

    for path in batch_paths:

        try:
            batch_images.append(
                preprocess_image(path)
            )

            batch_labels.append(
                CLASS_FOLDERS[
                    path.parent.name
                ]
            )

        except Exception as error:

            failed_images.append(
                (str(path), str(error))
            )

    if not batch_images:
        continue

    input_batch = np.stack(
        batch_images,
        axis=0
    ).astype(np.float32)

    outputs = session.run(
        [output_info.name],
        {input_info.name: input_batch}
    )

    batch_probabilities = np.asarray(
        outputs[0]
    ).reshape(-1)

    if len(batch_probabilities) != len(batch_images):
        raise RuntimeError("Unexpected model output size.")

    for probability, actual in zip(
        batch_probabilities,
        batch_labels
    ):

        probability = float(probability)

        if not np.isfinite(probability):
            raise RuntimeError("Invalid model probability.")

        if not 0 <= probability <= 1:
            raise RuntimeError(
                "Output is not a probability between 0 and 1."
            )

        prediction = (
            1 if probability >= THRESHOLD else 0
        )

        probabilities.append(probability)
        predicted_labels.append(prediction)
        valid_true_labels.append(actual)

    completed = min(
        start + len(batch_paths),
        len(image_paths)
    )

    print(
        f"Processed {completed}/{len(image_paths)} images"
    )


# ==========================================
# CALCULATE CONFUSION MATRIX
# ==========================================

if not predicted_labels:
    raise RuntimeError("No predictions generated.")

tp = sum(
    1 for actual, pred in zip(valid_true_labels, predicted_labels)
    if actual == 1 and pred == 1
)

tn = sum(
    1 for actual, pred in zip(valid_true_labels, predicted_labels)
    if actual == 0 and pred == 0
)

fp = sum(
    1 for actual, pred in zip(valid_true_labels, predicted_labels)
    if actual == 0 and pred == 1
)

fn = sum(
    1 for actual, pred in zip(valid_true_labels, predicted_labels)
    if actual == 1 and pred == 0
)

total = len(valid_true_labels)


# ==========================================
# CALCULATE METRICS
# ==========================================

accuracy = (tp + tn) / total if total else 0

precision = (
    tp / (tp + fp)
    if (tp + fp) else 0
)

recall = (
    tp / (tp + fn)
    if (tp + fn) else 0
)

f1 = (
    2 * precision * recall / (precision + recall)
    if (precision + recall) else 0
)


# ==========================================
# DISPLAY RESULTS
# ==========================================

results = f"""
====================================
TOMATO AI VALIDATOR RESULTS
====================================

Model: {MODEL_PATH.name}
Threshold: {THRESHOLD}

Total test images: {len(image_paths)}
Successfully evaluated: {total}
Failed images: {len(failed_images)}

Accuracy:  {accuracy * 100:.2f}%
Precision: {precision * 100:.2f}%
Recall:    {recall * 100:.2f}%
F1-score:  {f1 * 100:.2f}%

CONFUSION MATRIX

                 Predicted
              Not Tomato  Tomato

Actual Not Tomato   {tn:6d}   {fp:6d}
Actual Tomato       {fn:6d}   {tp:6d}

True Negatives: {tn}
False Positives: {fp}
False Negatives: {fn}
True Positives: {tp}

====================================
"""

print(results)


# ==========================================
# SAVE REPORT
# ==========================================

with open(
    REPORT_PATH,
    "w",
    encoding="utf-8"
) as file:

    file.write(results)

    if failed_images:

        file.write("\nFAILED IMAGES\n")

        for path, error in failed_images:

            file.write(
                f"{path}: {error}\n"
            )

print("Evaluation report saved:")
print(REPORT_PATH)

print("\nEvaluation completed.")
print("Existing ONNX model was not modified.")
