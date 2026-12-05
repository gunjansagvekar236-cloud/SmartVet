"""Train and evaluate an isolated five-class baseline from the new cat dataset.

This script never replaces the active SmartVet cat model. Labels mirror the
five source folders and require veterinary/data-source review before app use.
"""
import argparse
import csv
import hashlib
import json
import random
import re
import shutil
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps, UnidentifiedImageError
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from tensorflow import keras
from tensorflow.keras.preprocessing.image import ImageDataGenerator


PROJECT_DIR = Path(__file__).resolve().parent
SOURCE_DIR = Path(r"C:\Users\gunja\OneDrive\Desktop\cat skin diseases image dataset")
RUN_NAME = "baseline"
SPLIT_DIR = PROJECT_DIR / "data" / f"cat_five_class_{RUN_NAME}_split"
MODEL_OUT = PROJECT_DIR / "models" / f"cat_skin_five_class_{RUN_NAME}_candidate.keras"
REPORT_OUT = PROJECT_DIR / "models" / f"cat_skin_five_class_{RUN_NAME}_evaluation.txt"
LABELS_OUT = PROJECT_DIR / "models" / f"cat_skin_five_class_{RUN_NAME}_labels.json"
DOG_MODEL_CANDIDATES = [
    PROJECT_DIR / "models" / "furvision_model_improved.keras",
    PROJECT_DIR / "models" / "furvision_model.h5",
]
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 8
CLASS_FOLDERS = {
    "Healthy": "healthy cat",
    "Dermatitis": "dermatitis",
    "Flea allergy": "flea_allergy",
    "Ringworm": "ringworm",
    "Scabies": "scabies",
}
CLASS_ORDER = list(CLASS_FOLDERS)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp", ".avif"}


def configure_run_name(run_name):
    """Give each training run its own split, model, label map, and report."""
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", run_name):
        raise ValueError("Run name may contain only letters, numbers, underscores, and hyphens.")
    global RUN_NAME, SPLIT_DIR, MODEL_OUT, REPORT_OUT, LABELS_OUT
    RUN_NAME = run_name
    SPLIT_DIR = PROJECT_DIR / "data" / f"cat_five_class_{RUN_NAME}_split"
    MODEL_OUT = PROJECT_DIR / "models" / f"cat_skin_five_class_{RUN_NAME}_candidate.keras"
    REPORT_OUT = PROJECT_DIR / "models" / f"cat_skin_five_class_{RUN_NAME}_evaluation.txt"
    LABELS_OUT = PROJECT_DIR / "models" / f"cat_skin_five_class_{RUN_NAME}_labels.json"


def visual_digest(path):
    """Hash decoded, EXIF-corrected pixels to catch exact duplicate photos."""
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        size = image.size
        digest = hashlib.sha256()
        digest.update(f"{size[0]}x{size[1]}:".encode("ascii"))
        digest.update(image.tobytes())
    return digest.hexdigest(), size


def collect_records():
    grouped = {}
    unreadable = []
    missing = []
    for label, folder_name in CLASS_FOLDERS.items():
        class_dir = SOURCE_DIR / folder_name
        if not class_dir.is_dir():
            missing.append(str(class_dir))
            continue
        for path in sorted(class_dir.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            try:
                image_hash, size = visual_digest(path)
            except (UnidentifiedImageError, OSError, ValueError) as exc:
                unreadable.append((path, str(exc)))
                continue
            grouped.setdefault(image_hash, []).append((path, label, image_hash, size))

    if missing:
        raise FileNotFoundError("Missing class folder(s):\n" + "\n".join(missing))

    records = []
    duplicate_groups = 0
    cross_label_conflicts = []
    for entries in grouped.values():
        labels = {entry[1] for entry in entries}
        if len(entries) > 1:
            duplicate_groups += 1
        if len(labels) > 1:
            cross_label_conflicts.append(entries)
            continue
        records.append(entries[0])

    if cross_label_conflicts:
        print(f"Excluded {sum(map(len, cross_label_conflicts))} images in cross-label duplicate groups.")
    if unreadable:
        print(f"Skipped {len(unreadable)} unreadable image(s).")
        for path, message in unreadable[:10]:
            print(f"  {path.name}: {message}")
    print(f"Exact duplicate groups removed: {duplicate_groups}")
    return records


def split_records(records, seed=42, valid_fraction=0.15, test_fraction=0.15):
    rng = random.Random(seed)
    by_class = {label: [] for label in CLASS_ORDER}
    for record in records:
        by_class[record[1]].append(record)
    split = {"train": [], "valid": [], "test": []}
    for label in CLASS_ORDER:
        class_records = by_class[label]
        if len(class_records) < 10:
            raise ValueError(f"Class {label} has only {len(class_records)} unique images; at least 10 are needed.")
        rng.shuffle(class_records)
        n_test = max(1, round(len(class_records) * test_fraction))
        n_valid = max(1, round(len(class_records) * valid_fraction))
        split["test"].extend(class_records[:n_test])
        split["valid"].extend(class_records[n_test:n_test + n_valid])
        split["train"].extend(class_records[n_test + n_valid:])
        print(f"{label}: {len(class_records)} unique | train {len(class_records) - n_test - n_valid} | valid {n_valid} | test {n_test}")
    return split


def stage_split(split, rebuild=False):
    if SPLIT_DIR.exists():
        if not rebuild:
            raise FileExistsError(f"{SPLIT_DIR} already exists; use --rebuild-split to replace this generated split.")
        resolved = SPLIT_DIR.resolve()
        expected = (PROJECT_DIR / "data" / f"cat_five_class_{RUN_NAME}_split").resolve()
        if resolved != expected or PROJECT_DIR not in resolved.parents:
            raise RuntimeError("Refusing to remove a path outside the intended generated split directory.")
        shutil.rmtree(SPLIT_DIR)

    rows = []
    for split_name, records in split.items():
        for path, label, image_hash, original_size in records:
            target_dir = SPLIT_DIR / split_name / label
            target_dir.mkdir(parents=True, exist_ok=True)
            target_path = target_dir / f"{image_hash[:16]}.jpg"
            with Image.open(path) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
                image.save(target_path, format="JPEG", quality=95, optimize=True)
            rows.append([split_name, label, str(path), image_hash, original_size[0], original_size[1]])

    manifest = SPLIT_DIR / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["split", "class", "source_path", "pixel_sha256", "source_width", "source_height"])
        writer.writerows(rows)
    print(f"Staged split and manifest under {SPLIT_DIR}")


def make_generators():
    train_gen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=12,
        width_shift_range=0.06,
        height_shift_range=0.06,
        zoom_range=0.10,
        brightness_range=(0.90, 1.10),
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


def balanced_weights(generator):
    counts = np.bincount(generator.classes, minlength=len(CLASS_ORDER))
    if np.any(counts == 0):
        raise ValueError(f"A class has no training images: {counts.tolist()}")
    total = counts.sum()
    return {index: float(total / (len(counts) * count)) for index, count in enumerate(counts)}


def build_candidate_model():
    dog_checkpoint = next((path for path in DOG_MODEL_CANDIDATES if path.exists()), None)
    if dog_checkpoint is None:
        raise FileNotFoundError("Could not find the local dog model checkpoint for MobileNetV2 transfer learning.")
    source_model = keras.models.load_model(dog_checkpoint, compile=False)
    source_base = next(
        (layer for layer in source_model.layers if isinstance(layer, keras.Model)
         and any(inner.name == "out_relu" for inner in layer.layers)),
        None,
    )
    if source_base is None:
        raise ValueError("The local model does not contain the expected MobileNetV2 backbone.")
    base = tf.keras.applications.MobileNetV2(
        input_shape=(*IMAGE_SIZE, 3), include_top=False, weights=None,
    )
    base.set_weights(source_base.get_weights())
    inputs = keras.Input(shape=(*IMAGE_SIZE, 3), name="cat_baseline_image")
    features = base(inputs, training=False)
    x = keras.layers.GlobalAveragePooling2D(name="cat_pool")(features)
    x = keras.layers.Dropout(0.30, name="cat_dropout")(x)
    x = keras.layers.Dense(128, activation="relu", name="cat_dense")(x)
    x = keras.layers.BatchNormalization(name="cat_batch_norm")(x)
    x = keras.layers.Dropout(0.35, name="cat_head_dropout")(x)
    outputs = keras.layers.Dense(len(CLASS_ORDER), activation="softmax", name="cat_classes")(x)
    model = keras.Model(inputs, outputs, name="smartvet_cat_five_class_candidate")
    base.trainable = False
    return model, base, dog_checkpoint


class BestMacroF1Checkpoint(keras.callbacks.Callback):
    def __init__(self, validation_generator):
        super().__init__()
        self.validation_generator = validation_generator
        self.best = -1.0

    def on_epoch_end(self, epoch, logs=None):
        self.validation_generator.reset()
        probabilities = self.model.predict(self.validation_generator, verbose=0)
        predictions = np.argmax(probabilities, axis=1)
        score = float(f1_score(
            self.validation_generator.classes, predictions,
            average="macro", zero_division=0,
        ))
        print(f"Validation macro-F1: {score:.4f}")
        if score > self.best:
            self.best = score
            self.model.save(MODEL_OUT)
            print(f"Saved best candidate checkpoint: {MODEL_OUT.name}")


def evaluate_candidate(model, test_gen, validation_macro_f1, source_checkpoint, record_counts):
    test_gen.reset()
    probabilities = model.predict(test_gen, verbose=0)
    predictions = np.argmax(probabilities, axis=1)
    y_true = test_gen.classes
    accuracy = float(np.mean(predictions == y_true))
    macro_f1 = float(f1_score(y_true, predictions, average="macro", zero_division=0))
    report = classification_report(
        y_true, predictions, labels=list(range(len(CLASS_ORDER))),
        target_names=CLASS_ORDER, digits=3, zero_division=0,
    )
    matrix = confusion_matrix(y_true, predictions, labels=list(range(len(CLASS_ORDER))))
    report_text = (
        "SmartVet isolated cat-model baseline\n"
        "====================================\n"
        f"Classes: {', '.join(CLASS_ORDER)}\n"
        f"Source checkpoint for backbone: {source_checkpoint.name}\n"
        f"Validation macro-F1 (checkpoint selection): {validation_macro_f1:.4f}\n"
        f"Held-out test images: {len(y_true)}\n"
        f"Held-out test accuracy: {accuracy:.4f} ({accuracy * 100:.1f}%)\n"
        f"Held-out test macro-F1: {macro_f1:.4f}\n"
        f"Unique class counts before split: {json.dumps(record_counts, sort_keys=True)}\n\n"
        "Per-class metrics\n"
        f"{report}\n"
        "Confusion matrix (true rows, predicted columns)\n"
        f"{matrix.tolist()}\n\n"
        "LIMITATIONS: A single random image-level split is a preliminary estimate. The images have no animal/source IDs, so near-duplicate or same-source leakage may remain. Healthy images are mostly full-cat photos while many disease images are close crops; accuracy may reflect framing/background and overstate performance on real skin scans. Labels are treated as provided by the dataset owner; independent veterinary review of model behavior and safety guidance is still pending. Do not treat this screening result as a diagnosis.\n"
    )
    REPORT_OUT.write_text(report_text, encoding="utf-8")
    LABELS_OUT.write_text(json.dumps({"class_order": CLASS_ORDER}, indent=2), encoding="utf-8")
    print(report_text)


def train(rebuild_split=False, frozen_epochs=8, fine_tune_epochs=3):
    if not SOURCE_DIR.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {SOURCE_DIR}")
    if MODEL_OUT.exists():
        raise FileExistsError(f"Candidate model already exists; preserving it: {MODEL_OUT}")
    records = collect_records()
    counts = {label: sum(1 for record in records if record[1] == label) for label in CLASS_ORDER}
    split = split_records(records)
    stage_split(split, rebuild=rebuild_split)
    train_gen, valid_gen, test_gen = make_generators()
    weights = balanced_weights(train_gen)
    model, base, source_checkpoint = build_candidate_model()
    print("Class order:", train_gen.class_indices)
    print("Balanced class weights:", weights)
    print("TensorFlow devices:", tf.config.list_physical_devices())

    checkpoint = BestMacroF1Checkpoint(valid_gen)
    callbacks = [
        checkpoint,
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.25, patience=1, min_lr=1e-7),
    ]
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=2e-4), loss="categorical_crossentropy", metrics=["accuracy"])
    model.fit(
        train_gen, validation_data=valid_gen, epochs=frozen_epochs,
        steps_per_epoch=len(train_gen), class_weight=weights, callbacks=callbacks,
    )

    base.trainable = True
    for layer in base.layers[:-20]:
        layer.trainable = False
    for layer in base.layers[-20:]:
        layer.trainable = not isinstance(layer, keras.layers.BatchNormalization)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=5e-6), loss="categorical_crossentropy", metrics=["accuracy"])
    model.fit(
        train_gen, validation_data=valid_gen, epochs=fine_tune_epochs,
        steps_per_epoch=len(train_gen), class_weight=weights, callbacks=callbacks,
    )

    best_model = keras.models.load_model(MODEL_OUT, compile=False)
    evaluate_candidate(best_model, test_gen, checkpoint.best, source_checkpoint, counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", default="expanded", help="Unique tag for this candidate and its split/report files.")
    parser.add_argument("--rebuild-split", action="store_true", help="Recreate only the dedicated generated split directory.")
    parser.add_argument("--frozen-epochs", type=int, default=8)
    parser.add_argument("--fine-tune-epochs", type=int, default=3)
    arguments = parser.parse_args()
    configure_run_name(arguments.run_name)
    train(arguments.rebuild_split, arguments.frozen_epochs, arguments.fine_tune_epochs)
