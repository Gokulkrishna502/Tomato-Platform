import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from pathlib import Path

# ==========================================
# CONFIGURATION
# ==========================================

DATASET_DIR = Path("validator_dataset")

IMAGE_SIZE = (160, 160)
BATCH_SIZE = 16
EPOCHS = 10
SEED = 42

MODEL_DIR = Path("validator_models")
MODEL_DIR.mkdir(exist_ok=True)

BEST_MODEL_PATH = MODEL_DIR / "tomato_validator_best.keras"
FINAL_MODEL_PATH = MODEL_DIR / "tomato_validator.keras"

CLASS_NAMES = ["Not_Tomato", "Tomato"]

# Limit CPU threads to keep the computer responsive
tf.config.threading.set_intra_op_parallelism_threads(4)
tf.config.threading.set_inter_op_parallelism_threads(2)

# ==========================================
# CHECK DATASET
# ==========================================

for split in ["train", "validation", "test"]:
    for class_name in CLASS_NAMES:
        folder = DATASET_DIR / split / class_name

        if not folder.exists():
            raise FileNotFoundError(f"Missing folder: {folder}")

print("Dataset folders verified.")

# ==========================================
# LOAD DATASETS
# ==========================================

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

AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.prefetch(AUTOTUNE)
validation_ds = validation_ds.prefetch(AUTOTUNE)
test_ds = test_ds.prefetch(AUTOTUNE)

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
# BUILD MOBILENETV2 MODEL
# ==========================================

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
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss="binary_crossentropy",
    metrics=[
        "accuracy",
        keras.metrics.Precision(name="precision"),
        keras.metrics.Recall(name="recall")
    ]
)

model.summary()

# ==========================================
# CALLBACKS
# ==========================================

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

print("\nStarting validator training...")

history = model.fit(
    train_ds,
    validation_data=validation_ds,
    epochs=EPOCHS,
    callbacks=callbacks
)

# ==========================================
# SAVE FINAL MODEL
# ==========================================

model.save(FINAL_MODEL_PATH)

print("\nFinal model saved:", FINAL_MODEL_PATH)
print("Best model saved:", BEST_MODEL_PATH)

# ==========================================
# EVALUATE ON TEST DATA
# ==========================================

print("\nEvaluating on independent test dataset...")

best_model = keras.models.load_model(BEST_MODEL_PATH)

results = best_model.evaluate(
    test_ds,
    return_dict=True,
    verbose=1
)

print("\nTEST RESULTS")

for metric, value in results.items():
    print(f"{metric}: {value:.4f}")

print("\nTraining completed.")