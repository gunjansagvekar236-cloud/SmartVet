"""Augment and fine-tune FurVision with a dedicated invalid-image class."""
import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from model import FurVisionModel

TRAIN_DIR = "dataset/train"
VALID_DIR = "dataset/valid"
MODEL_DIR = "models"
BATCH_SIZE = 24
IMAGE_SIZE = (224, 224)
EXPECTED_CLASSES = ["Invalid", "Healthy", "Mange", "Ringworm", "Skin Tumor", "Ticks"]
MIN_INVALID_TRAIN = 100
MIN_INVALID_VALID = 30


def class_weights_from_generator(generator):
    counts = np.bincount(generator.classes, minlength=len(generator.class_indices))
    total = counts.sum()
    return {index: float(total / (len(counts) * count)) for index, count in enumerate(counts)}


def validation_macro_f1(model, generator):
    generator.reset()
    probabilities = model.predict(generator, verbose=0)
    predictions = np.argmax(probabilities, axis=1)
    score = f1_score(generator.classes, predictions, average="macro", zero_division=0)
    return float(score), predictions


class MacroF1Checkpoint(keras.callbacks.Callback):
    """Save the epoch that best balances performance across all categories."""

    def __init__(self, path, generator):
        super().__init__()
        self.path = path
        self.generator = generator
        self.best_score = -1.0

    def on_epoch_end(self, epoch, logs=None):
        score, _ = validation_macro_f1(self.model, self.generator)
        print(f" — val_macro_f1: {score:.4f}")
        if score > self.best_score:
            self.best_score = score
            self.model.save(self.path)
            print(f"Saved new best macro-F1 checkpoint: {self.path}")


def make_callbacks(path, validation_generator):
    return [
        MacroF1Checkpoint(path, validation_generator),
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.25, patience=2, min_lr=1e-7),
    ]


def expand_classifier(legacy_model, output_count):
    """Keep the learned MobileNetV2 and feature head; replace only the final class layer."""
    inputs = keras.Input(shape=(*IMAGE_SIZE, 3), name="image")
    base = legacy_model.layers[0]
    x = base(inputs, training=False)
    for layer in legacy_model.layers[1:-1]:
        if isinstance(layer, keras.layers.BatchNormalization):
            x = layer(x, training=False)
        else:
            x = layer(x)
    outputs = keras.layers.Dense(output_count, activation="softmax", name="class_output")(x)
    return keras.Model(inputs, outputs, name="furvision_six_class")


def train_furvision_model():
    if not os.path.isdir(TRAIN_DIR) or not os.path.isdir(VALID_DIR):
        raise FileNotFoundError("Expected dataset/train and dataset/valid folders.")

    # Keep this explicit: more augmentations of dog images cannot teach the model
    # that a hand or unrelated photo is invalid.
    invalid_train = os.path.join(TRAIN_DIR, "Invalid")
    invalid_valid = os.path.join(VALID_DIR, "Invalid")
    os.makedirs(invalid_train, exist_ok=True)
    os.makedirs(invalid_valid, exist_ok=True)
    image_extensions = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    train_negatives = sum(
        name.lower().endswith(image_extensions)
        for root, _, files in os.walk(invalid_train) for name in files
    )
    valid_negatives = sum(
        name.lower().endswith(image_extensions)
        for root, _, files in os.walk(invalid_valid) for name in files
    )
    if train_negatives < MIN_INVALID_TRAIN or valid_negatives < MIN_INVALID_VALID:
        raise ValueError(
            "More labeled invalid-image photos are needed before training. Add at least "
            f"{MIN_INVALID_TRAIN} varied photos to {invalid_train} and {MIN_INVALID_VALID} "
            f"different photos to {invalid_valid}. Include hands, human skin, faces, objects, "
            "other animals, and blurry/unrelated images. Keep validation photos separate."
        )

    os.makedirs(MODEL_DIR, exist_ok=True)
    # Augmentation happens in memory for training images only; validation remains untouched.
    train_generator = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=18,
        width_shift_range=0.12,
        height_shift_range=0.12,
        shear_range=0.10,
        zoom_range=0.15,
        brightness_range=(0.85, 1.15),
        horizontal_flip=True,
        fill_mode="nearest",
    ).flow_from_directory(
        TRAIN_DIR, target_size=IMAGE_SIZE, batch_size=BATCH_SIZE,
        classes=EXPECTED_CLASSES, class_mode="categorical", shuffle=True, seed=42,
    )
    valid_generator = ImageDataGenerator(rescale=1.0 / 255).flow_from_directory(
        VALID_DIR, target_size=IMAGE_SIZE, batch_size=BATCH_SIZE,
        classes=EXPECTED_CLASSES, class_mode="categorical", shuffle=False,
    )

    normalize = lambda value: value.lower().replace(" ", "_")
    actual = list(train_generator.class_indices)
    if [normalize(name) for name in actual] != [normalize(name) for name in EXPECTED_CLASSES]:
        raise ValueError(f"Expected classes {EXPECTED_CLASSES}, found {actual}.")
    if train_generator.class_indices != valid_generator.class_indices:
        raise ValueError("Train and validation folders must contain the same class names.")

    bundled_path = os.path.join(MODEL_DIR, "furvision_model.h5")
    predictor = FurVisionModel()
    if not os.path.exists(bundled_path) or not predictor.load_model(bundled_path):
        raise RuntimeError("Could not load models/furvision_model.h5; refusing to replace it.")
    if predictor.model.output_shape[-1] != 5:
        raise ValueError("Expected the bundled five-category model as the fine-tuning starting point.")

    model = expand_classifier(predictor.model, len(EXPECTED_CLASSES))
    weights = class_weights_from_generator(train_generator)
    print("Class order:", train_generator.class_indices)
    print("Balanced class weights:", weights)
    print("Training-time augmentation is enabled; validation photos are not augmented.")

    base = model.layers[1]
    base.trainable = False
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=2e-4),
                  loss="categorical_crossentropy", metrics=["accuracy"])
    stage1_path = os.path.join(MODEL_DIR, "furvision_stage1.keras")
    model.fit(train_generator, validation_data=valid_generator, epochs=4,
              steps_per_epoch=len(train_generator),
              class_weight=weights, callbacks=make_callbacks(stage1_path, valid_generator))
    stage1 = keras.models.load_model(stage1_path, compile=False)
    stage1_f1, _ = validation_macro_f1(stage1, valid_generator)

    base = model.layers[1]
    base.trainable = True
    for layer in base.layers[:-30]:
        layer.trainable = False
    for layer in base.layers[-30:]:
        layer.trainable = not isinstance(layer, keras.layers.BatchNormalization)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-5),
                  loss="categorical_crossentropy", metrics=["accuracy"])
    stage2_path = os.path.join(MODEL_DIR, "furvision_stage2.keras")
    model.fit(train_generator, validation_data=valid_generator, epochs=8,
              steps_per_epoch=len(train_generator),
              class_weight=weights, callbacks=make_callbacks(stage2_path, valid_generator))
    stage2 = keras.models.load_model(stage2_path, compile=False)
    stage2_f1, _ = validation_macro_f1(stage2, valid_generator)

    best_f1, best, best_name = max(
        [(stage1_f1, stage1, "frozen-backbone"), (stage2_f1, stage2, "fine-tuned-backbone")],
        key=lambda item: item[0],
    )
    improved_path = os.path.join(MODEL_DIR, "furvision_model_improved.keras")
    best.save(improved_path)
    _, predicted = validation_macro_f1(best, valid_generator)
    labels = list(valid_generator.class_indices)
    print("\nValidation classification report:")
    print(classification_report(valid_generator.classes, predicted, target_names=labels, digits=3, zero_division=0))
    print("Validation confusion matrix (true rows, predicted columns):")
    print(confusion_matrix(valid_generator.classes, predicted))
    print(f"Macro-F1 scores — frozen backbone: {stage1_f1:.3f}, fine-tuned backbone: {stage2_f1:.3f}")
    print(f"Selected {best_name} checkpoint (macro-F1 {best_f1:.3f}) at {improved_path}")
    print("Restart the app to load the six-category model.")


if __name__ == "__main__":
    train_furvision_model()
