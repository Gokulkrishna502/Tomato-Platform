
import os
import sys
from pathlib import Path
from collections import Counter

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


# ==========================================
# CONFIGURATION
# ==========================================

DATASET_DIR = Path("validator_dataset")
MODEL_DIR = Path("validator_models")

IMAGE_SIZE = (160, 160)
BATCH_SIZE = 16
EPOCHS = 10
SEED = 42

CLASS_NAMES = ["Not_Tomato", "Tomato"]

BEST_MODEL_PATH = MODEL_DIR / "tomato_validator_best.keras"
FINAL_MODEL_PATH = MODEL_DIR / "tomato_validator.keras"

SMOKE_TEST = "--smoke-test" in sys.argv

MODEL_DIR.mkdir(exist_ok=True)

# Keep CPU usage controlled
tf.config.threading.set_intra_op_parallelism_threads(4)
tf.config.threading.set_inter_op_parallelism_threads(2)

keras.utils.set_random_seed(SEED)


# ==========================================
# VERIFY DATASET AND COUNT IMAGES
# ==========================================

print("\nChecking dataset...")

image_counts = {}

valid_extensions = {".jpg", ".jpeg", ".png", ".bmp"}

for split in ["train", "validation", "test"]:

    for class_name in CLASS_NAMES:

        folder = DATASET_DIR / split / class_name

        if not folder.exists():
            raise FileNotFoundError(
                f"Missing dataset folder: {folder}"
            )

        count = sum(
            1 for file in folder.iterdir()
            if file.is_file()
            and file.suffix.lower() in valid_extensions
        )

        image_counts[(split, class_name)] = count

        if count == 0:
            raise ValueError(f"No images found in {folder}")

        print(f"{split}/{class_name}: {count}")


# ==========================================
# CALCULATE CLASS WEIGHTS
# ==========================================

not_tomato_count = image_counts[("train", "Not_Tomato")]
tomato_count = image_counts[("train", "Tomato")]

total_images = not_tomato_count + tomato_count

class_weights = {
    0: total_images / (2.0 * not_tomato_count),
    1: total_images / (2.0 * tomato_count)
}

print("\nCalculated class weights:")
print(f"Not_Tomato: {class_weights[0]:.4f}")
print(f"Tomato: {class_weights[1]:.4f}")


# ==========================================
# LOAD DATASETS
# ==========================================

print("\nLoading datasets...")

train_ds = keras.utils.image_dataset_from_directory(
    DATASET_DIR / "train",
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    class_names=CLASS_NAMES,
    shuffle=True,
    seed=SEED
)

validation_ds = keras.utils.image_dataset_from_directory(
    DATASET_DIR / "validation",
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    class_names=CLASS_NAMES,
    shuffle=False
)

test_ds = keras.utils.image_dataset_from_directory(
    DATASET_DIR / "test",
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    class_names=CLASS_NAMES,
    shuffle=False
)

# Limit prefetching to reduce memory pressure
train_ds = train_ds.prefetch(1)
validation_ds = validation_ds.prefetch(1)
test_ds = test_ds.prefetch(1)


# ==========================================
# DATA AUGMENTATION
# ==========================================

data_augmentation = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.08),
    layers.RandomZoom(0.10),
    layers.RandomContrast(0.10)
])


# ==========================================
# BUILD MOBILENETV2
# ==========================================

print("\nBuilding MobileNetV2...")

base_model = keras.applications.MobileNetV2(
    input_shape=(160, 160, 3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False

inputs = keras.Input(shape=(160, 160, 3))

x = data_augmentation(inputs)

x = keras.applications.mobilenet_v2.preprocess_input(x)

x = base_model(x, training=False)

x = layers.GlobalAveragePooling2D()(x)

x = layers.Dropout(0.30)(x)

outputs = layers.Dense(
    1,
    activation="sigmoid"
)(x)

model = keras.Model(inputs, outputs)


# ==========================================
# COMPILE MODEL
# ==========================================

model.compile(
    optimizer=keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="binary_crossentropy",
    metrics=[
        "accuracy",
        keras.metrics.Precision(name="precision"),
        keras.metrics.Recall(name="recall"),
        keras.metrics.AUC(name="auc")
    ]
)

model.summary()


# ==========================================
# SMOKE TEST OR FULL TRAINING
# ==========================================

if SMOKE_TEST:

    print("\nSMOKE TEST MODE")
    print("Only two batches per dataset will be used.")

    train_data = train_ds.take(2)
    validation_data = validation_ds.take(2)
    test_data = test_ds.take(2)

    training_epochs = 1

    callbacks = []

else:

    print("\nFULL TRAINING MODE")

    train_data = train_ds
    validation_data = validation_ds
    test_data = test_ds

    training_epochs = EPOCHS

    callbacks = [
        keras.callbacks.ModelCheckpoint(
            filepath=str(BEST_MODEL_PATH),
            monitor="val_loss",
            save_best_only=True,
            verbose=1
        ),

        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True,
            verbose=1
        ),

        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            verbose=1
        )
    ]


# ==========================================
# TRAIN MODEL
# ==========================================

print("\nStarting training...")

history = model.fit(
    train_data,
    validation_data=validation_data,
    epochs=training_epochs,
    class_weight=class_weights,
    callbacks=callbacks,
    verbose=1
)


# ==========================================
# EVALUATION
# ==========================================

print("\nEvaluating model...")

if SMOKE_TEST:

    results = model.evaluate(
        test_data,
        return_dict=True,
        verbose=1
    )

else:

    if not BEST_MODEL_PATH.exists():
        raise FileNotFoundError(
            "Best model checkpoint was not created."
        )

    best_model = keras.models.load_model(BEST_MODEL_PATH)

    results = best_model.evaluate(
        test_data,
        return_dict=True,
        verbose=1
    )

    best_model.save(FINAL_MODEL_PATH)

    print("\nBest model saved:", BEST_MODEL_PATH)
    print("Final model saved:", FINAL_MODEL_PATH)


# ==========================================
# PRINT RESULTS
# ==========================================

print("\n========== RESULTS ==========")

for metric, value in results.items():
    print(f"{metric}: {value:.4f}")

if SMOKE_TEST:
    print("\nSmoke test completed.")
    print("No final model was exported.")

else:
    print("\nFull training completed.")
