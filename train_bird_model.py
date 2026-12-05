"""Create a leakage-aware split and fine-tune an independent bird disease image model."""
import argparse
import csv
import hashlib
import os
import random
import shutil
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix, f1_score

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_SOURCE = Path(r"C:\Users\gunja\OneDrive\Desktop\bird disease dataset")
SPLIT_DIR = PROJECT_DIR / "data" / "bird_disease_split"
MODEL_OUT = PROJECT_DIR / "models" / "bird_disease_model.keras"
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
CLASS_ORDER = ["Healthy", "Coccidiosis", "Newcastle disease", "Salmonellosis"]
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def collect_bird_images(source):
    source_classes = {
        "cocci": "Coccidiosis",
        "healthy": "Healthy",
        "ncd": "Newcastle disease",
        "salmo": "Salmonellosis",
    }
    grouped = {}
    for folder, label in source_classes.items():
        class_dir = source / folder
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Could not find bird class folder: {class_dir}")
        for path in class_dir.rglob("*"):
            if path.is_file() and path.suffix.lower() in EXTENSIONS:
                grouped.setdefault(digest(path), []).append((path, label))

    records = []
    conflicts = []
    for image_hash, matches in grouped.items():
        labels = {label for _, label in matches}
        if len(labels) > 1:
            conflicts.extend((image_hash, path, label) for path, label in matches)
            continue
        path, label = matches[0]
        records.append((path, label, image_hash))
    if conflicts:
        print(f"Excluded {len(conflicts)} files in cross-label duplicate groups:")
        for image_hash, path, label in conflicts:
            print(f"  {label}: {path.name} (SHA-256 {image_hash[:12]})")
    return records


def deterministic_split(records, rng, valid_fraction=0.15, test_fraction=0.15):
    records = list(records)
    rng.shuffle(records)
    if len(records) < 5:
        raise ValueError("Each bird class needs at least five distinct images to split safely.")
    n_test = max(1, round(len(records) * test_fraction))
    n_valid = max(1, round(len(records) * valid_fraction))
    test = records[:n_test]
    valid = records[n_test:n_test + n_valid]
    train = records[n_test + n_valid:]
    return {"train": train, "valid": valid, "test": test}


def copy_record(record, split, label, manifest_rows):
    path, image_hash = record
    target_dir = SPLIT_DIR / split / label
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / f"{image_hash[:12]}_{path.name}"
    shutil.copy2(path, target)
    manifest_rows.append([split, label, str(path), image_hash])


def make_splits(source, rebuild=False):
    if SPLIT_DIR.exists():
        if not rebuild:
            raise FileExistsError(
                f"{SPLIT_DIR} already exists. Use --rebuild-split to recreate this generated copy."
            )
        shutil.rmtree(SPLIT_DIR)
    SPLIT_DIR.mkdir(parents=True)
    rng = random.Random(42)
    manifest_rows = []

    bird_records = collect_bird_images(source)
    by_label = {}
    for path, label, image_hash in bird_records:
        by_label.setdefault(label, []).append((path, image_hash))

    for label in ["Healthy", "Coccidiosis", "Newcastle disease", "Salmonellosis"]:
        class_splits = deterministic_split(by_label.get(label, []), rng)
        print(f"{label}: {len(by_label[label])} unique photos")
        for split, records in class_splits.items():
            for record in records:
                copy_record(record, split, label, manifest_rows)

    manifest_path = SPLIT_DIR / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["split", "class", "source_path", "sha256"])
        writer.writerows(manifest_rows)
    print(f"Saved split manifest: {manifest_path}")


def macro_f1(model, generator):
    generator.reset()
    probabilities = model.predict(generator, verbose=0)
    predictions = np.argmax(probabilities, axis=1)
    return float(f1_score(generator.classes, predictions, average="macro", zero_division=0)), predictions


class MacroF1Checkpoint(keras.callbacks.Callback):
    def __init__(self, output_path, validation_generator):
        super().__init__()
        self.output_path = output_path
        self.validation_generator = validation_generator
        self.best = -1.0

    def on_epoch_end(self, epoch, logs=None):
        score, _ = macro_f1(self.model, self.validation_generator)
        print(f" — val_macro_f1: {score:.4f}")
        if score > self.best:
            self.best = score
            self.model.save(self.output_path)
            print(f"Saved best macro-F1 checkpoint: {self.output_path}")


def class_weights(generator):
    counts = np.bincount(generator.classes, minlength=len(CLASS_ORDER))
    if np.any(counts == 0):
        raise ValueError(f"Every class needs training images. Counts by output order: {counts.tolist()}")
    total = counts.sum()
    return {i: float(total / (len(counts) * count)) for i, count in enumerate(counts)}


def build_model():
    # Copy the backbone weights into a new bird model. The dog checkpoint is
    # read-only; its prediction head and saved weights are never changed.
    dog_model_path = PROJECT_DIR / "models" / "furvision_model_improved.keras"
    if not dog_model_path.exists():
        dog_model_path = PROJECT_DIR / "models" / "furvision_model.h5"
    if not dog_model_path.exists():
        raise FileNotFoundError("A local MobileNetV2 checkpoint is required; the dog model file was not found.")
    source_model = keras.models.load_model(dog_model_path, compile=False)
    source_base = next(
        (layer for layer in source_model.layers if isinstance(layer, keras.Model)
         and any(inner.name == "out_relu" for inner in layer.layers)),
        None,
    )
    if source_base is None:
        raise ValueError("Could not find the MobileNetV2 backbone in the local checkpoint.")
    base = tf.keras.applications.MobileNetV2(
        input_shape=(*IMAGE_SIZE, 3), include_top=False, weights=None,
    )
    base.set_weights(source_base.get_weights())
    inputs = keras.Input(shape=(*IMAGE_SIZE, 3), name="bird_lesion_image")
    features = base(inputs, training=False)
    x = keras.layers.GlobalAveragePooling2D(name="bird_pool")(features)
    x = keras.layers.Dropout(0.3, name="bird_dropout")(x)
    x = keras.layers.Dense(128, activation="relu", name="bird_dense")(x)
    x = keras.layers.BatchNormalization(name="bird_batch_norm")(x)
    x = keras.layers.Dropout(0.35, name="bird_head_dropout")(x)
    outputs = keras.layers.Dense(len(CLASS_ORDER), activation="softmax", name="bird_classes")(x)
    model = keras.Model(inputs, outputs, name="furvision_bird_mobilenetv2")
    base.trainable = False
    return model, base


def make_generators():
    train_gen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=14,
        width_shift_range=0.08,
        height_shift_range=0.08,
        zoom_range=0.12,
        brightness_range=(0.88, 1.12),
        horizontal_flip=True,
        fill_mode="nearest",
    ).flow_from_directory(
        str(SPLIT_DIR / "train"), target_size=IMAGE_SIZE, batch_size=BATCH_SIZE,
        classes=CLASS_ORDER, class_mode="categorical", shuffle=True, seed=42,
    )
    valid_gen = ImageDataGenerator(rescale=1.0 / 255).flow_from_directory(
        str(SPLIT_DIR / "valid"), target_size=IMAGE_SIZE, batch_size=BATCH_SIZE,
        classes=CLASS_ORDER, class_mode="categorical", shuffle=False,
    )
    test_gen = ImageDataGenerator(rescale=1.0 / 255).flow_from_directory(
        str(SPLIT_DIR / "test"), target_size=IMAGE_SIZE, batch_size=BATCH_SIZE,
        classes=CLASS_ORDER, class_mode="categorical", shuffle=False,
    )
    return train_gen, valid_gen, test_gen


def train(source, rebuild_split=False):
    if not source.is_dir():
        raise FileNotFoundError(f"Bird image folder not found: {source}")
    make_splits(source, rebuild=rebuild_split)
    train_gen, valid_gen, test_gen = make_generators()
    weights = class_weights(train_gen)
    # The copied backbone initializes this separate model; it is saved under a
    # bird-specific filename and the source dog model remains untouched.
    model, base = build_model()
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=2e-4),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    callbacks = [
        MacroF1Checkpoint(MODEL_OUT, valid_gen),
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.25, patience=1, min_lr=1e-7),
    ]
    print("Class order:", train_gen.class_indices)
    print("Balanced class weights:", weights)
    model.fit(
        train_gen, validation_data=valid_gen, epochs=3,
        steps_per_epoch=len(train_gen), class_weight=weights, callbacks=callbacks,
    )

    # Fine-tune only the last MobileNetV2 blocks with a small learning rate.
    base.trainable = True
    for layer in base.layers[:-20]:
        layer.trainable = False
    for layer in base.layers[-20:]:
        layer.trainable = not isinstance(layer, keras.layers.BatchNormalization)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=5e-6),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.fit(
        train_gen, validation_data=valid_gen, epochs=1,
        steps_per_epoch=len(train_gen), class_weight=weights, callbacks=callbacks,
    )

    best_model = keras.models.load_model(MODEL_OUT, compile=False)
    _, predictions = macro_f1(best_model, test_gen)
    print("\nHeld-out test classification report:")
    print(classification_report(
        test_gen.classes, predictions, target_names=CLASS_ORDER, digits=3, zero_division=0,
    ))
    print("Held-out test confusion matrix (true rows, predicted columns):")
    print(confusion_matrix(test_gen.classes, predictions))
    print(f"Saved bird model: {MODEL_OUT}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE,
                        help="Folder containing cocci, healthy, ncd, and salmo subfolders")
    parser.add_argument("--rebuild-split", action="store_true",
                        help="Replace the generated bird split under data/bird_disease_split")
    args = parser.parse_args()
    train(args.source, rebuild_split=args.rebuild_split)
